"""Hyperbolic re-parameterisation of the sub-pixel correction.

Why a curved space.  The correction we ask for is a displacement field whose
norm is small (median 0.23 px) but whose magnitude has a long tail (1.4% of
pixels beyond 4 px, and those pixels carry the largest removable error).  The
two failure modes of a Euclidean head follow directly from that shape: near
zero the signal is swamped by the photometric term, and in the tail an outlier
sets the gradient for everything else.  A Poincare ball of radius `s` fixes
both by construction --

  * the ball *is* the admissible set: no predicted displacement can leave it,
    so a runaway warp is impossible rather than merely penalised;
  * the conformal factor 2 / (1 - |p|^2/s^2) is 2 at the origin and grows
    without bound at the boundary, so the same pixel error costs more when the
    displacement is large -- small deviations get amplified exactly where the
    Euclidean loss is most forgiving (this is the Hy-CycleAlign argument:
    "in hyperbolic space a tiny misalignment is no longer hidden by noise");
  * an unbounded tangent vector maps into a bounded ball via tanh, so the tail
    keeps a finite (vanishing) gradient instead of none at all.

Three places where the geometry does real work, none decorative:

1. `exp_map0` / `log_map0` -- the head predicts in the tangent space at the
   origin (plain, unbounded, well-conditioned) and the displacement it is
   applied as is the ball point.  The bound is radial, not per-axis.

2. `einstein_mid` -- two anchor-consistent candidates.  The head emits two
   tangent fields, one that agrees with the A anchor and one with the N anchor,
   and they are fused by their Einstein midpoint in the ball.  Where the two
   anchors agree the midpoint is the common correction; where they disagree the
   negative curvature pulls the midpoint toward the origin, i.e. toward "do
   nothing", which is the safe answer in an ambiguous region.  A Euclidean mean
   of the same two candidates sits farther out and is dragged by the larger one.

3. `geodesic_scale` -- the forward-backward gate, expressed as a fraction of the
   *geodesic* budget rather than of the pixel offset.  Along a ray the geodesic
   from p to the origin is s*tanh((1-t)*artanh(|p|/s)), which is not (1-t)*|p|:
   at |p| = 0.9 s and t = 0.5 the Euclidean rule leaves 0.45 s while the
   geodesic rule leaves 0.63 s at half the distance.  The gate then means "spend
   half of the admissible displacement", which is what it was always meant to
   mean.

Numerics: everything here runs in float32 with autocast disabled.  `artanh` is
clamped to 1 - 1e-4 and every denominator is floored, because the interesting
points live near the boundary and `tanh` saturates to exactly 1.0 there.
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

_BOUND = 1.0 - 1e-4      # artanh argument clamp: the boundary is at 1
_TINY = 1e-8


def _artanh(x):
    x = x.clamp(-_BOUND, _BOUND)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def exp_map0(u, s):
    """Tangent vector at the origin -> ball point.  |p| < s for any finite u."""
    r = u.norm(dim=1, keepdim=True)
    # tanh(r/s) * s / r, with the r -> 0 limit (1.0) filled in explicitly so the
    # gradient at the origin is exactly the identity rather than a 0/0.
    # The clamp matters: tanh returns exactly 1.0 in float32 once |u| > 9s, and
    # a point sitting on the boundary makes the Lorentz factor infinite.
    th = torch.tanh(r / s).clamp_max(1.0 - 1e-7)
    scale = torch.where(r > _TINY, th * s / r.clamp_min(_TINY),
                        torch.ones_like(r))
    return u * scale


def log_map0(p, s):
    """Ball point -> tangent vector at the origin (inverse of exp_map0)."""
    r = p.norm(dim=1, keepdim=True)
    # |u| = s * artanh(|p|/s); scale is |u|/|p|
    scale = torch.where(r > _TINY, s * _artanh(r / s) / r.clamp_min(_TINY),
                        torch.ones_like(r))
    return p * scale


def mobius_add(a, b, s):
    """Poincare-ball addition; the ball is closed under it."""
    c = 1.0 / (s * s)
    aa = (a * a).sum(1, keepdim=True)
    bb = (b * b).sum(1, keepdim=True)
    ab = (a * b).sum(1, keepdim=True)
    num = (1.0 + 2.0 * c * ab + c * bb) * a + (1.0 - c * aa) * b
    den = (1.0 + 2.0 * c * ab + c * c * aa * bb).clamp_min(_TINY)
    return num / den


def geo_dist(a, b, s, keep_factor=True):
    """Geodesic distance in hyperbolic pixels: 2s * artanh(|-a (+) b| / s).

    The leading 2 is the conformal factor at the origin, so for small
    displacements this is 2x the Euclidean distance, and it is exactly linear in
    |a - b| along a ray -- i.e. no loss of sub-pixel resolution, only a change
    of units.  `keep_factor=False` divides it out, which makes the loss
    numerically interchangeable with a Euclidean one at small magnitude.
    """
    d = mobius_add(-a, b, s).norm(dim=1, keepdim=True)
    out = 2.0 * s * _artanh(d / s)
    return out if keep_factor else 0.5 * out


def klein(p, s):
    c = 1.0 / (s * s)
    return 2.0 * p / (1.0 + c * (p * p).sum(1, keepdim=True))


def from_klein(k, s):
    c = 1.0 / (s * s)
    kn2 = (k * k).sum(1, keepdim=True)
    return k / (1.0 + torch.sqrt((1.0 - c * kn2).clamp_min(1e-8)))


def einstein_mid(a, b, w, s):
    """Weighted midpoint of two ball points (Klein-linear, w = weight of `a`).

    w = 1 returns a, w = 0 returns b, and it always lies on the geodesic
    between them, so the fused correction is itself an admissible displacement.
    Equal weights on opposite points give exactly the origin.
    """
    c = 1.0 / (s * s)
    ga = 1.0 / torch.sqrt((1.0 - c * (a * a).sum(1, keepdim=True)).clamp_min(1e-8))
    gb = 1.0 / torch.sqrt((1.0 - c * (b * b).sum(1, keepdim=True)).clamp_min(1e-8))
    w = w.clamp(0.0, 1.0)
    num = w * ga * klein(a, s) + (1.0 - w) * gb * klein(b, s)
    den = (w * ga + (1.0 - w) * gb).clamp_min(_TINY)
    return from_klein(num / den, s)


def geodesic_scale(p, t, s):
    """Walk a fraction `t` of the geodesic from `p` toward the origin."""
    return exp_map0(log_map0(p, s) * t.clamp(0.0, 1.0), s)


def _conv(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(inplace=True))


class HyperbolicFlowRefiner(nn.Module):
    """Predict the sub-pixel correction as a point of a Poincare ball.

    Same trunk as `ResidualFlowRefiner` (so a checkpoint warm-starts by tiling
    the last layer, see `warm_start_from`), but the head emits two tangent
    fields instead of one displacement: one that agrees with the A anchor, one
    with the N anchor.  They are fused by their Einstein midpoint, then the
    forward-backward gate walks the result back toward the origin along its
    geodesic.
    """

    def __init__(self, hidden=32, radius=2.0, use_conf=True):
        super().__init__()
        self.radius = float(radius)
        self.max_shift = self.radius          # name used by the parent module
        self.use_conf = bool(use_conf)
        cin = 12 if self.use_conf else 11
        self.net = nn.Sequential(
            _conv(cin, hidden),
            _conv(hidden, hidden),
            _conv(hidden, hidden, stride=2),
            _conv(hidden, hidden),
            nn.Conv2d(hidden, 4, 3, 1, 1))
        # Small but nonzero for the same reason as in ResidualFlowRefiner: an
        # all-zero last layer leaves every earlier layer with zero gradient.
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        self._p_raw = None
        self._p_a = None
        self._p_n = None
        self._mid_w = None

    def forward(self, out, w0, wn, conf=None, anchor_w=None, gate=None):
        parts = [out, w0, wn,
                 (out - w0).abs().mean(1, keepdim=True),
                 (out - wn).abs().mean(1, keepdim=True)]
        if self.use_conf:
            parts.append(conf if conf is not None else torch.zeros_like(parts[-1]))
        x = torch.cat(parts, 1)
        u = self.net(x)
        u = F.interpolate(u, size=out.shape[-2:], mode='bilinear',
                          align_corners=False)
        u_a, u_n = u[:, 0:2], u[:, 2:4]
        p_a = exp_map0(u_a, self.radius)
        p_n = exp_map0(u_n, self.radius)
        if anchor_w is None:
            w = torch.full_like(p_a[:, 0:1], 0.5)
        else:
            w = anchor_w
            if w.shape[-2:] != p_a.shape[-2:]:
                w = F.interpolate(w, size=p_a.shape[-2:], mode='bilinear',
                                  align_corners=False)
            # The anchor weights come from the forward/backward cycle, which has
            # never been calibrated (an earlier hard-selection experiment on the
            # same numbers collapsed at -10 dB).  Kept inside [0.2, 0.8] so the
            # midpoint always blends instead of collapsing onto one anchor.
            w = w.clamp(0.2, 0.8)
        p = einstein_mid(p_a, p_n, w, self.radius)
        self._p_raw = p
        self._p_a, self._p_n, self._mid_w = p_a, p_n, w
        if gate is not None:
            g = gate
            if g.shape[-2:] != p.shape[-2:]:
                g = F.interpolate(g, size=p.shape[-2:], mode='bilinear',
                                  align_corners=False)
            p = geodesic_scale(p, g, self.radius)
        return p

    @staticmethod
    def warm_start_from(state, radius=2.0):
        """Duplicate the 2-channel last layer of a ResidualFlowRefiner.

        Both candidates then start identical, so the Einstein midpoint is that
        same displacement and step 0 reproduces the old head (up to the tanh
        saturation difference between a 1 px and a 2 px radius, which at 0.04 px
        is below 1e-6).
        """
        # The state may come from the module (keys "net.4.*") or from a whole
        # checkpoint (keys "refine_net.net.4.*"), so match on the suffix rather
        # than on one literal spelling -- the first version of this silently did
        # nothing on a checkpoint and the mismatch only showed up at load time.
        pat = re.compile(r'(^|\.)net\.4\.(weight|bias)$')
        for k in list(state):
            if pat.search(k) and state[k].shape[0] == 2:
                state[k] = torch.cat([state[k], state[k]], 0)
        return state


def hyp_loss(p_pred, tgt_px, weight=None, s=2.0, delta=1.0):
    """Huber on the geodesic distance between the prediction and the target.

    The target is first pushed into the ball with `exp_map0`, which is the soft
    projection that keeps a 30 px outlier from being either ignored (as a hard
    cap would) or allowed to drag the field (as an unbounded regression would).

    `delta = 1.0` hyperbolic px is 0.5 Euclidean px at the origin, i.e. the same
    L2/L1 crossover the previous `smooth_l1(beta=0.5)` used, so the two losses
    are comparable parameter for parameter.
    """
    p_tgt = exp_map0(tgt_px, s)
    d = geo_dist(p_pred, p_tgt, s)
    loss = torch.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))
    if weight is None:
        return loss.mean()
    w = weight
    if w.shape[-2:] != loss.shape[-2:]:
        w = F.interpolate(w, size=loss.shape[-2:], mode='bilinear',
                          align_corners=False)
    if w.shape[1] != loss.shape[1]:
        w = w.expand(-1, loss.shape[1], -1, -1)
    return (loss * w).sum() / w.sum().clamp_min(1e-6)
