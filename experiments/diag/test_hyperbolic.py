"""Unit tests for models/hyperbolic_refine.py -- geometry first, module second."""
import math
import sys

sys.path.insert(0, '.')
import torch
import torch.nn.functional as torchF

from models.hyperbolic_refine import (HyperbolicFlowRefiner, einstein_mid,
                                      exp_map0, from_klein, geo_dist,
                                      geodesic_scale, hyp_loss, klein,
                                      log_map0, mobius_add)

torch.manual_seed(0)
S = 2.0
ok = []


def check(name, cond, extra=''):
    ok.append(bool(cond))
    print('%-52s %s  %s' % (name, 'ok' if cond else 'FAIL', extra))


def vec(x, y):
    return torch.tensor(x, dtype=torch.float32).reshape(1, 1, 1, -1).repeat(
        1, 2, 1, 1) * torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1) + \
        torch.tensor(y, dtype=torch.float32).reshape(1, 1, 1, -1).repeat(
            1, 2, 1, 1) * torch.tensor([0.0, 1.0]).reshape(1, 2, 1, 1)


# ---------------------------------------------------------------- 1. exp/log
# usable range: a tangent length up to 3s (6 px) must survive the roundtrip.
u = torch.randn(4, 2, 8, 8)
u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6) * 3.0 * S * torch.rand(4, 1, 8, 8)
p = exp_map0(u, S)
back = log_map0(p, S)
check('exp/log roundtrip over the usable range', (back - u).abs().max() < 2e-3,
      'max err %.2e at |u|<=3s' % float((back - u).abs().max()))
check('ball stays strictly inside the radius', float(p.norm(dim=1).max()) < S,
      'max |p| = %.8f < %.1f' % (float(p.norm(dim=1).max()), S))

huge = torch.full((1, 2, 4, 4), 1e3, dtype=torch.float32)
ph = exp_map0(huge, S)
check('|u|=1e3 still inside, and finite',
      bool(ph.norm(dim=1).max() < S) and bool(torch.isfinite(ph).all()),
      '|p| = %.8f' % float(ph.norm(dim=1).max()))
check('|u|=1e3 loses the magnitude (tanh saturated) but not the direction',
      float((ph / ph.norm(dim=1, keepdim=True).clamp_min(1e-9)
             - huge / huge.norm(dim=1, keepdim=True)).abs().max()) < 1e-5)

tiny = torch.full((1, 2, 4, 4), 1e-6, dtype=torch.float32)
pt = exp_map0(tiny, S)
check('origin gradient is the identity', (pt - tiny).abs().max() < 1e-12,
      '|p-u| = %.2e' % float((pt - tiny).abs().max()))

# ------------------------------------------------------- 2. distance behaviour
a = vec([0.0], [0.0])
b = vec([0.3], [0.0])
check('d(0, 0.3px) = 2s*artanh(0.3/s) = 0.6003',
      abs(float(geo_dist(a, b, S)) - 2 * S * math.atanh(0.3 / S)) < 1e-5,
      '%.6f' % float(geo_dist(a, b, S)))
check('distance is symmetric',
      abs(float(geo_dist(a, b, S) - geo_dist(b, a, S))) < 1e-6)
check('d(a, a) = 0', float(geo_dist(b, b, S)) < 1e-6)

# along a ray the distance is exactly the tangent-space distance (no resolution
# loss): compare with the Euclidean difference of the two tangent vectors
u1 = torch.tensor([[[[1.2]], [[0.0]]]])
u2 = torch.tensor([[[[1.9]], [[0.0]]]])
d_rad = float(geo_dist(exp_map0(u1, S), exp_map0(u2, S), S))
# The Poincare metric carries a factor 2 (ds^2 = 4|dp|^2/(1-c|p|^2)^2), so along a
# ray the distance is exactly 2x the tangent distance: units change, resolution
# does not.  This is what makes the loss comparable to a Euclidean one.
check('radial: geodesic == 2 x tangent distance',
      abs(d_rad - 2.0 * float((u2 - u1).norm())) < 1e-4,
      'geo %.5f vs 2x tangent %.5f' % (d_rad, 2.0 * float((u2 - u1).norm())))

# off-ray it must be strictly longer than the tangent distance: curvature
# amplifies a purely directional disagreement
v1 = torch.tensor([[[[1.5]], [[0.0]]]])
v2 = torch.tensor([[[[0.0]], [[1.5]]]])
d_ang = float(geo_dist(exp_map0(v1, S), exp_map0(v2, S), S))
check('off-ray: curvature amplifies direction error',
      d_ang > 1.5 * float((v1 - v2).norm()),
      'geo %.3f vs tangent %.3f (x%.2f)' % (d_ang, float((v1 - v2).norm()),
                                            d_ang / float((v1 - v2).norm())))

# ---------------------------------------------------- 3. conformal amplification
def local_gain(r):
    """Ratio of geodesic to Euclidean distance for a small radial step at r."""
    a0 = vec([r], [0.0])
    a1 = vec([r + 1e-3], [0.0])
    return float(geo_dist(a0, a1, S)) / 1e-3


g0, g_half, g_edge = local_gain(0.02), local_gain(1.0), local_gain(1.98)
check('gain grows toward the boundary', g0 < g_half < g_edge,
      'r=0.02: %.2f  r=1.0: %.2f  r=1.98: %.2f' % (g0, g_half, g_edge))
check('gain at the origin is 2 (the conformal factor)', abs(g0 - 2.0) < 0.01,
      '%.3f' % g0)

# ------------------------------------------------------------- 4. mobius/klein
pm = exp_map0(torch.randn(1, 2, 4, 4) * 0.8 * S, S)
kk = klein(pm, S)
pp = from_klein(kk, S)
check('klein roundtrip', (pp - pm).abs().max() < 1e-5,
      'max err %.2e' % float((pp - pm).abs().max()))
zero = torch.zeros_like(pm)
check('a (+) 0 = a', (mobius_add(pm, zero, S) - pm).abs().max() < 1e-5)
check('a (+) (-a) = 0', float(mobius_add(pm, -pm, S).norm(dim=1).max()) < 1e-5,
      'residual %.2e' % float(mobius_add(pm, -pm, S).norm(dim=1).max()))
summed = mobius_add(pm, pm * 0.9, S)
check('mobius addition is bounded', float(summed.norm(dim=1).max()) < S,
      '|a(+)b| max %.4f' % float(summed.norm(dim=1).max()))

# ------------------------------------------------------- 5. einstein midpoint
pa = vec([1.0], [0.0])
pb = vec([-1.0], [0.0])
w = torch.full_like(pa[:, 0:1], 0.5)
m = einstein_mid(pa, pb, w, S)
check('midpoint of opposite points is the origin', float(m.norm()) < 1e-5,
      '|m| = %.2e' % float(m.norm()))
check('w=1 returns a', (einstein_mid(pa, pb, torch.ones_like(w), S) - pa).abs().max() < 1e-5)
check('w=0 returns b', (einstein_mid(pa, pb, torch.zeros_like(w), S) - pb).abs().max() < 1e-5)

m_same = einstein_mid(pa, pa, w, S)
check('midpoint of identical points is that point',
      (m_same - pa).abs().max() < 1e-5)

# lies on the geodesic: d(a,m) + d(m,b) == d(a,b)
for aa, bb in ((vec([1.0], [0.2]), vec([-0.3], [1.4])),
               (vec([0.5], [0.0]), vec([1.8], [0.1]))):
    mm = einstein_mid(aa, bb, torch.full_like(aa[:, 0:1], 0.3), S)
    lhs = float(geo_dist(aa, mm, S) + geo_dist(mm, bb, S))
    rhs = float(geo_dist(aa, bb, S))
    check('midpoint lies on the geodesic', abs(lhs - rhs) < 1e-3,
          '%.5f vs %.5f' % (lhs, rhs))

# conservative fusion: against two candidates of unequal size, the hyperbolic
# midpoint sits closer to the origin than the Euclidean average
big = vec([1.6], [0.0])
small = vec([0.2], [0.0])
mh = einstein_mid(big, small, torch.full_like(big[:, 0:1], 0.5), S)
me = 0.5 * (big + small)
check('midpoint is pulled toward the origin (conservative)',
      float(mh.norm()) < float(me.norm()),
      'hyper %.3f < euclid %.3f' % (float(mh.norm()), float(me.norm())))

# opposite-but-unequal: the Euclidean mean drags toward the big one
big2 = vec([1.9], [0.0])
small2 = vec([-0.3], [0.0])
mh2 = einstein_mid(big2, small2, torch.full_like(big2[:, 0:1], 0.5), S)
me2 = 0.5 * (big2 + small2)
check('disagreement collapses further than a mean',
      float(mh2.norm()) < float(me2.norm()),
      'hyper %.3f < euclid %.3f' % (float(mh2.norm()), float(me2.norm())))

# ------------------------------------------------------------ 6. gate as distance
q = vec([1.5], [0.0])
half = geodesic_scale(q, torch.tensor([[[[0.5]]]]), S)
check('gate 0.5 halves the geodesic distance, not the offset',
      abs(float(geo_dist(half, zero[:, :, :1, :1] if False else torch.zeros_like(half), S))
          - 0.5 * float(geo_dist(q, torch.zeros_like(q), S))) < 1e-4,
      'd = %.4f vs half of %.4f' % (
          float(geo_dist(half, torch.zeros_like(half), S)),
          float(geo_dist(q, torch.zeros_like(q), S))))
check('gate 0 -> origin, gate 1 -> identity',
      float(geodesic_scale(q, torch.zeros(1, 1, 1, 1), S).norm()) < 1e-6
      and float((geodesic_scale(q, torch.ones(1, 1, 1, 1), S) - q).abs().max()) < 1e-6)
print('  gate at |p|=0.9s, t=0.5: geo %.3f px vs euclid %.3f px' % (
    float(geodesic_scale(vec([1.8], [0.0]), torch.tensor([[[[0.5]]]]), S).norm()),
    0.5 * 1.8))

# --------------------------------------------------------------- 7. gradients
u = torch.randn(2, 2, 6, 6, requires_grad=True)
for scale in (1e-3, 1.0, 50.0):
    loss = geo_dist(exp_map0(u * scale, S), torch.zeros_like(u), S).sum()
    loss.backward()
    g = u.grad
    check('gradient finite at |u|~%g' % scale,
          torch.isfinite(g).all() and float(g.abs().max()) > 0,
          '|grad| max %.3e' % float(g.abs().max()))
    u.grad = None

# ---------------------------------------------------------------- 8. the module
mod = HyperbolicFlowRefiner(hidden=8, radius=S, use_conf=True).eval()
out = torch.rand(1, 3, 32, 32)
w0 = torch.rand(1, 3, 32, 32)
wn = torch.rand(1, 3, 32, 32)
conf = torch.rand(1, 1, 32, 32)
with torch.no_grad():
    d = mod(out, w0, wn, conf)
    check('module output shape', d.shape == (1, 2, 32, 32), str(tuple(d.shape)))
    check('module output inside the ball', float(d.norm(dim=1).max()) < S,
          'max |d| %.5f px' % float(d.norm(dim=1).max()))
    check('step-0 displacement is ~1e-3 px',
          1e-5 < float(d.abs().mean()) < 0.05,
          'mean %.2e px' % float(d.abs().mean()))
    dg = mod(out, w0, wn, conf,
             anchor_w=torch.rand(1, 1, 32, 32),
             gate=torch.rand(1, 1, 32, 32))
    check('gated output inside the ball', float(dg.norm(dim=1).max()) < S)
    check('two candidates are not identical',
          float((mod._p_a - mod._p_n).abs().max()) > 0)
    check('anchor weight clamps to [0.2, 0.8]',
          float(mod._mid_w.min()) >= 0.2 - 1e-6 and float(mod._mid_w.max()) <= 0.8 + 1e-6,
          '[%.3f, %.3f]' % (float(mod._mid_w.min()), float(mod._mid_w.max())))

# warm start from the previous head: duplicating the last layer must reproduce
# the old displacement exactly (same trunk, same input)
sys.path.insert(0, './models')
from models.residual_refine import ResidualFlowRefiner
old = ResidualFlowRefiner(hidden=8, max_shift=1.0, use_conf=True).eval()
state = old.state_dict()
new_state = HyperbolicFlowRefiner.warm_start_from(
    {k: v.clone() for k, v in state.items()}, radius=S)
hyp = HyperbolicFlowRefiner(hidden=8, radius=S, use_conf=True).eval()
missing = hyp.load_state_dict(new_state, strict=False)
check('warm start loads with no shape errors',
      not any('size' in str(m) for m in missing.missing_keys),
      'missing %s' % (missing.missing_keys,))
with torch.no_grad():
    d_old = old(out, w0, wn, conf)
    d_new = hyp(out, w0, wn, conf)
scale_old = float(d_old.norm(dim=1).max())
scale_new = float(d_new.norm(dim=1).max())
check('step 0 matches the old head (same field, new radius)',
      float((d_new - d_old).abs().max()) < 0.02 * max(scale_old, 1e-6),
      '|diff| %.3e vs |old| %.3e' % (float((d_new - d_old).abs().max()), scale_old))

# ------------------------------------------------------------------ 9. the loss
p_pred = exp_map0(torch.zeros(1, 2, 4, 4), S)
tgt0 = torch.zeros(1, 2, 4, 4)
check('loss is 0 at the target', float(hyp_loss(p_pred, tgt0, s=S)) < 1e-8)
tgt_small = vec([0.2], [0.0])
l_small = float(hyp_loss(p_pred, tgt_small, s=S))
# projection then distance cancels exactly: 2s*artanh(tanh(|t|/s)) = 2|t|, so the
# loss is 0.5*(2*0.2)^2 -- four times a Euclidean 0.5*d^2, which is why delta=1.0
# hyperbolic px is the same crossover as the old smooth_l1 beta=0.5.
check('loss at 0.2 px is in the L2 regime, 0.5*(2|t|)^2',
      abs(l_small - 0.5 * (2 * 0.2) ** 2) < 1e-6, '%.6f' % l_small)
tgt_big = vec([40.0], [0.0])
l_big = float(hyp_loss(p_pred, tgt_big, s=S))
check('a 40 px outlier stays finite and bounded',
      math.isfinite(l_big) and l_big < 1e2,
      'loss %.3f at 40 px (saturates)' % l_big)
# gradient w.r.t. the tangent vector must vanish in the tail, not blow up
u_t = torch.zeros(1, 2, 4, 4, requires_grad=True)
for mag, name in ((0.2, '0.2px'), (2.0, '2px'), (40.0, '40px')):
    pp = exp_map0(u_t, S)
    hyp_loss(pp, vec([mag], [0.0]), s=S).backward()
    print('  |d loss / d u| at target %-6s = %.3e' % (name, float(u_t.grad.abs().max())))
    u_t.grad = None

print('\n%d / %d checks passed' % (sum(ok), len(ok)))
sys.exit(0 if all(ok) else 1)
