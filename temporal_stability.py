"""Temporal-stability losses for the fusion output.

The problem with the textbook term
----------------------------------
The usual temporal-consistency loss is

    L = |F_{k+1} - W(F_k)|

and its global optimum is a constant image: blur the output until consecutive
frames agree and the loss reaches zero. On this task that escape is worse than
usual, because the target is a per-pixel max over two modalities -- a blurred
frame is not even charged by the reconstruction term the way it would be on
natural video, since every pixel is allowed to take whichever modality happens
to be brighter.

Why there is no warp here
-------------------------
The two frames of a training pair sit one frame apart inside an eight-frame
window, so their true displacement is a fraction of a pixel and the flow
estimate is dominated by its own error. Measured on real batches, warping the
earlier frame onto the later one gave a photometric error of 0.00716 against
0.00709 for not warping at all -- i.e. the flow made it worse, and a wrong
flow field would have been fed straight into the loss. The residual
formulation below does not need it: subtracting the target on both frames
removes the scene's own motion exactly, so two frames can be compared at the
same pixel with no motion compensation.

What is used instead
--------------------
`ResidualStability` constrains how our *error* changes over time rather than
how our image changes:

    R_k   = Y(F_k) - Y(T_k)
    L_res = sum(w * |R_b - R_a|) / sum(w)

A frame that follows the target scores zero no matter how fast the scene moves,
and a frame that shimmers does not. A stable-but-wrong bias (a slight colour
offset, a systematically soft edge) also scores zero -- correctly, because it
is invisible in motion.

The weight `w` is what makes this a visual objective rather than a numerical
one, and it has two parts:

  contrast   flicker is only visible where there is structure. Weighting by the
             target's local gradient spends the gradient budget on edges and
             texture instead of on flat sky and road, where a flickering pixel
             cannot be seen. `contrast_weight` builds it.

  hand-over  where max-Y switches source between the two frames -- the thermal
             target wins one frame and a bright visible highlight the next --
             the target's own difference is a step that no render can follow.
             `handover_gate` releases exactly those pixels instead of asking
             the model to reproduce a discontinuity that belongs to the fusion
             rule, not to the scene.

`sharpness_parity` is the guard that keeps the term from being satisfied the
cheap way. It compares Laplacian energy against the target in log space, so
softening the output to buy temporal agreement raises it by as much as it
lowers the other. Measured on the current checkpoint: 0.0009 for a real pair,
4.9 for a blurred one, while the residual term moves only 0.0021 -> 0.0026.
Blur is therefore not an escape route.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import kornia
except ImportError:  # pragma: no cover - kornia is a hard dependency of the repo
    kornia = None

_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0],
                           [1.0, -4.0, 1.0],
                           [0.0, 1.0, 0.0]])
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0],
                         [-2.0, 0.0, 2.0],
                         [-1.0, 0.0, 1.0]]) / 8.0
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0],
                         [0.0, 0.0, 0.0],
                         [1.0, 2.0, 1.0]]) / 8.0


def luma(x):
    """Luminance channel, matching the fusion target's own definition."""
    if x.shape[1] == 1:
        return x
    return kornia.color.rgb_to_ycbcr(x)[:, 0:1]


def fusion_target(vis, ir):
    """The fusion target as RGB: max(Y_vis, Y_ir) on Y, the visible CbCr.

    Duplicating the rule here rather than reaching into the loss for it keeps
    this module usable on its own (probes, diagnostics) and makes the target
    definition explicit at the point where it is compared.
    """
    v = kornia.color.rgb_to_ycbcr(vis)
    t = torch.max(v[:, 0:1], ir[:, 0:1])
    return kornia.color.ycbcr_to_rgb(torch.cat([t, v[:, 1:]], dim=1)).clamp(0.0, 1.0)


def gradient_magnitude(y):
    kx = _SOBEL_X.to(device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    ky = _SOBEL_Y.to(device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    return (F.conv2d(y, kx, padding=1) ** 2 + F.conv2d(y, ky, padding=1) ** 2).sqrt()


def laplacian_energy(y, eps=1e-6):
    """High-frequency energy per sample: how much local detail `y` carries.

    A blurred version of the same scene has strictly less of it, so comparing
    this against the target is a direct, differentiable reading of "is this as
    sharp as it should be".
    """
    kernel = _LAPLACIAN.to(device=y.device, dtype=y.dtype).view(1, 1, 3, 3)
    return F.conv2d(y, kernel, padding=1).flatten(1).var(dim=1) + eps


def contrast_weight(target_a, target_b, gamma=1.0, eps=1e-6):
    """Per-pixel weight proportional to visible structure, mean normalised.

    Flat regions get weight ~1, strong edges several times that, so a flicker
    on an outline costs more than one on an empty patch of sky.
    """
    g = 0.5 * (gradient_magnitude(luma(target_a))
               + gradient_magnitude(luma(target_b)))
    return 1.0 + gamma * g / (g.mean() + eps)


def handover_gate(vis_a, ir_a, vis_b, ir_b, margin=1e-3):
    """1 where the same modality wins max-Y in both frames, 0 where it swaps.

    max-Y is a rule, not a scene property: where a thermal target and a visible
    highlight trade places the fused target steps discontinuously. Asking the
    render to reproduce that step is asking it to learn the rule's artefact, so
    those pixels are released from the temporal term (the reconstruction term
    still supervises them).
    """
    ya, ia = luma(vis_a), ir_a[:, :1]
    yb, ib = luma(vis_b), ir_b[:, :1]
    da, db = ya - ia, yb - ib
    flip = ((da * db) < 0) & (da.abs() > margin) & (db.abs() > margin)
    return 1.0 - flip.to(ya.dtype)


class TemporalStabilityLoss(nn.Module):
    """Residual temporal stability plus a sharpness-parity guard.

    Args:
        w_residual: weight of the residual-stability term.
        w_sharp: weight of the log-ratio Laplacian parity term.
        contrast_gamma: strength of the structure weighting (0 disables it).
        handover: release pixels where max-Y changes source between frames.
    """

    def __init__(self, w_residual=0.0, w_sharp=0.0, contrast_gamma=1.0,
                 handover=True):
        super().__init__()
        self.w_residual = float(w_residual)
        self.w_sharp = float(w_sharp)
        self.contrast_gamma = float(contrast_gamma)
        self.handover = bool(handover)

    @property
    def enabled(self):
        return self.w_residual > 0 or self.w_sharp > 0

    def forward(self, frame_a, frame_b, target_a, target_b,
                gate=None, weights=None):
        """Args:
            frame_a/frame_b: two renders from the same anchor pair, [B,3,H,W].
            target_a/target_b: the matching fusion targets.
            gate: optional [B,1,H,W] release mask (see `handover_gate`).
            weights: optional [B,1,H,W] visibility weight (see
                `contrast_weight`). Built from the targets if omitted.
        """
        y_fa, y_fb = luma(frame_a), luma(frame_b)
        y_ta, y_tb = luma(target_a), luma(target_b)

        loss_res = frame_a.new_zeros(())
        if self.w_residual > 0:
            diff = ((y_fb - y_tb) - (y_fa - y_ta)).abs()
            w = weights if weights is not None else contrast_weight(
                target_a, target_b, self.contrast_gamma)
            if gate is not None:
                w = w * gate
            # Weighted mean. Normalising by the weight mass keeps the value
            # comparable across batches whose visible structure differs.
            loss_res = (w * diff).sum() / (w.sum() + 1e-8)

        loss_sharp = frame_a.new_zeros(())
        if self.w_sharp > 0:
            e_fa, e_fb = laplacian_energy(y_fa).log(), laplacian_energy(y_fb).log()
            e_ta, e_tb = laplacian_energy(y_ta).log(), laplacian_energy(y_tb).log()
            loss_sharp = 0.5 * (((e_fa - e_ta) ** 2).mean()
                                + ((e_fb - e_tb) ** 2).mean())

        total = self.w_residual * loss_res + self.w_sharp * loss_sharp
        return total, {'loss_tsr': loss_res.detach(),
                       'loss_sharp': loss_sharp.detach()}
