"""Forward-backward consistency of the motion field, measured per modality.

Why this exists.  Everything in the pipeline that corrects geometry is driven by
a photometric residual: BFEC and the tau-generators have no target, the residual
head is taught by RIFE(output, GT).  The failure they all share is that a
displacement which is wrong in COMMON MODE is nearly invisible to a photometric
loss -- measured, 1 px common costs 0.19 dB while 1 px differential costs 2.38,
a 12.8x gap -- so a post-hoc displacement field has no reference telling it
where it is standing.

The cycle is the one measurement of displacement that needs no target: push a
pixel from frame 0 to frame N with flow_01, push it back with flow_10, and see
whether it returns where it started.

    e(p) = | f01(p) + f10(p + f01(p)) |

e is small wherever the two ends agree about the motion, and grows in occlusion,
in regions only one band can see, and wherever the frozen network simply failed.
It is therefore a per-pixel vote on whether the warped geometry can be trusted --
exactly the reference the residual head does not otherwise have.

Cross-modal part.  The cycle is measured SEPARATELY for the visible pair and the
infrared pair, because they genuinely disagree: smoke drifts in the visible band
while the heat source behind it stays put, and a defocused visible pair produces
a large spurious displacement the infrared does not have.  The two reliabilities
are then normalised into a partition of unity,

    route = w_vis / (w_vis + w_ir),     w_vis + w_ir owning every pixel,

which is a quantity that only exists when two modalities are observed at the
SAME instant.  A single-modality interpolator has one cycle error and nothing to
route between; a static image-fusion method has no motion at all.

No learnable parameters, so switching this on cannot move step 0.
"""
import torch
import torch.nn as nn

from warp_utils import flow_warp


def fb_error(f01, f10):
    """Cycle error of a bidirectional flow pair, in pixels.  [B, 1, H, W]."""
    if f01 is None or f10 is None:
        return None
    back = flow_warp(f10, f01)
    return (f01 + back).norm(dim=1, keepdim=True)


def reliability(err, sigma=1.0, floor=0.05):
    """Map a cycle error to (0, 1]; sigma sets where the trust starts to fall."""
    return torch.exp(-err / max(float(sigma), 1e-6)).clamp(min=float(floor), max=1.0)


class ForwardBackwardCheck(nn.Module):
    """Per-modality cycle error, cross-modal reliability routing.

    Returns a dict of tensors and floats.  Tensors are at the resolution of the
    flows they were given (input resolution, before the feature-rescale step).
    """

    def __init__(self, sigma=1.0, floor=0.05, px=1.0):
        super().__init__()
        self.sigma = float(sigma)
        self.floor = float(floor)
        self.px = float(px)

    def forward(self, f01, f10, i01=None, i10=None):
        out = {}
        ev = fb_error(f01, f10)
        if ev is None:
            raise ValueError('fb check needs a visible flow pair')
        wv = reliability(ev, self.sigma, self.floor)
        out['err_vis'] = ev
        out['w_vis'] = wv
        out['occl_vis'] = (ev > self.px).float()
        # the reverse direction has its own cycle error; the two agree in the
        # interior but not at the border, where only one of them is defined
        erv = fb_error(f10, f01)
        out['err_rev_vis'] = erv
        out['w_rev_vis'] = reliability(erv, self.sigma, self.floor)

        ei = fb_error(i01, i10)
        if ei is not None:
            wi = reliability(ei, self.sigma, self.floor)
            route = wv / (wv + wi).clamp(min=1e-6)
            # Where both bands cycle badly, conf is low and the residual target
            # at that pixel is not a displacement error -- it is an occlusion.
            conf = torch.maximum(wv, wi)
            out['err_ir'] = ei
            out['w_ir'] = wi
            out['occl_ir'] = (ei > self.px).float()
            out['route'] = route
            out['conf'] = conf
        else:
            out['route'] = torch.ones_like(wv)
            out['conf'] = wv
        return out
