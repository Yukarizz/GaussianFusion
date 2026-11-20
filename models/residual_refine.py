"""Sub-pixel refinement: predict the flow between the output and its target.

Why this exists.  Measured on 30 clips, the residual between the fused output and
max(Yvis, Yir) is not a constant offset: shifting the whole frame by the best
sub-pixel (dx, dy) recovers 0.011 dB, while warping by a per-pixel flow recovers
0.651 dB -- a factor of 60.  So the error is spatially varying, and it is
sub-pixel everywhere (median 0.09 px by Farneback, 0.52 px by RIFE).

The supervision is the flow RIFE estimates between the output and the ground
truth, which is available at training time and not at inference.  No SpyNet: the
earlier privileged-flow target was the difference between two estimators, not an
error, and chasing it cost a week.

At inference the head sees only the output and the two warped anchors, so the
question it answers is "where does this frame sit relative to the two references
that produced it", which is answerable without a GT.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(inplace=True))


class ResidualFlowRefiner(nn.Module):
    """Predict a smooth sub-pixel displacement from the output to its target."""

    def __init__(self, hidden=32, max_shift=1.0, use_conf=True):
        super().__init__()
        self.max_shift = float(max_shift)
        self.use_conf = bool(use_conf)
        cin = 12 if self.use_conf else 11
        # 3 channels for the output, 3 + 3 for the two warped anchors, and two
        # absolute differences: the differences are what tell the head where the
        # output disagrees with a reference, which is the only evidence it has.
        self.net = nn.Sequential(
            _conv(cin, hidden),
            _conv(hidden, hidden),
            _conv(hidden, hidden, stride=2),
            _conv(hidden, hidden),
            nn.Conv2d(hidden, 2, 3, 1, 1))
        # Small but nonzero: a zero last layer would leave every earlier layer
        # with zero gradient (the gate-deadlock we hit twice already), while the
        # step-0 displacement stays around 0.001 px.
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, out, w0, wn, conf=None):
        parts = [out, w0, wn,
                 (out - w0).abs().mean(1, keepdim=True),
                 (out - wn).abs().mean(1, keepdim=True)]
        if self.use_conf:
            # -1 where the cycle cannot be closed (occlusion, one band blind):
            # the head is told where its own evidence is unreliable instead of
            # having to infer that from the images.
            parts.append(conf if conf is not None else torch.zeros_like(parts[-1]))
        x = torch.cat(parts, 1)
        d = self.net(x)
        d = F.interpolate(d, size=out.shape[-2:], mode='bilinear',
                          align_corners=False)
        # tanh bound: the measured residual never exceeds ~1 px, and an
        # unbounded field would let the head wreck the frame early in training
        return torch.tanh(d) * self.max_shift
