"""Wire check for the hyperbolic refiner: geometry, gating, gradients, and the
fallback path for checkpoints that predate it.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/diag/check_hyp_wire.py
"""
import glob
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from models.hyperbolic_refine import geo_dist, hyp_loss

to_t = T.ToTensor()
D = 'data/M3SVD/test'
dev = 'cuda'
CKPT = 'save/run_tri_fbcons/best_hyp.pth'
CFG = 'configs/train/train-m3svd-tri-hyp.yaml'


def pair(scene, a0, gap=8):
    def tp(mod, i):
        sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
        return to_t(Image.open(os.path.join(D, sub, scene, '%06d.png' % i))
                    .convert('RGB')).unsqueeze(0).to(dev)
    return (tp('vis', a0), tp('vis', a0 + gap),
            tp('ir', a0), tp('ir', a0 + gap))


print('=== 1. builds, and the fallback path still builds ===')
m = load_model(CKPT, CFG, dev).eval()
assert getattr(m, 'hyperbolic_refine', False), 'flag not set'
assert m.refine_net.__class__.__name__ == 'HyperbolicFlowRefiner'
print('  hyperbolic refiner: %s  radius %.1f px' %
      (m.refine_net.__class__.__name__, m.refine_net.radius))
print('  parameters %.4f M' %
      (sum(p.numel() for p in m.refine_net.parameters()) / 1e6))

old = load_model('save/run_tri_fbcons/best.pth',
                 'configs/train/train-m3svd-tri-fbcons.yaml', dev).eval()
assert old.refine_net.__class__.__name__ == 'ResidualFlowRefiner'
print('  old checkpoint still loads as: %s' % old.refine_net.__class__.__name__)

print('=== 2. one real pair through both ===')
scene = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[0]
v0, v1, i0, i1 = pair(scene, 1)
tau = torch.tensor([0.5], device=dev)
S = m.refine_net.radius
with torch.inference_mode():
    o_new = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
    raw, pred, gate, aw = (m._res_raw, m._res_pred, m._fb_gate,
                           m.refine_net._mid_w)
    gap = (m.refine_net._p_a - m.refine_net._p_n).norm(dim=1)
    st = dict(m._temporal_stats)
    o_old = old(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
    d_old = old._res_pred.clone()
    del old
    torch.cuda.empty_cache()

assert raw is not None and pred is not None and gate is not None
print('  |raw| mean %.4f px   max %.4f   (radius %.1f)'
      % (float(raw.norm(dim=1).mean()), float(raw.norm(dim=1).max()), S))
assert float(raw.norm(dim=1).max()) < S, 'ball escaped'
print('  |applied| mean %.4f px  max %.4f'
      % (float(pred.norm(dim=1).mean()), float(pred.norm(dim=1).max())))
assert float(pred.norm(dim=1).max()) < S
print('  |old head| mean %.4f px' % float(d_old.norm(dim=1).mean()))
print('  gate mean %.3f   anchor weight mean %.3f  [%.2f, %.2f]'
      % (float(gate.mean()), float(aw.mean()), float(aw.min()), float(aw.max())))
print('  |candidate A - candidate N| mean %.4f px (0 at step 0 by construction)'
      % float(gap.mean()))
print('  temporal stats:', {k: round(v, 4) for k, v in st.items()
                             if k.startswith('hyp')})

print('=== 3. the gate is a fraction of the geodesic budget ===')
d_raw = float(geo_dist(torch.zeros_like(raw), raw, S).mean())
d_app = float(geo_dist(torch.zeros_like(pred), pred, S).mean())
ratio = d_app / max(d_raw, 1e-9)
print('  mean d(0,raw) %.4f -> d(0,applied) %.4f   ratio %.4f  (gate mean %.3f)'
      % (d_raw, d_app, ratio, float(gate.mean())))
assert ratio <= float(gate.mean()) + 0.05, 'gate did not shrink the budget'
assert torch.isfinite(pred).all() and torch.isfinite(o_new).all()

print('=== 4. gradients reach the new head ===')
m.zero_grad(set_to_none=True)
v0, v1, i0, i1 = pair(scene, 1)
out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
loss = m._res_raw.abs().sum() + out.float().abs().sum() * 1e-3
loss.backward()
grads = {n: p.grad for n, p in m.refine_net.named_parameters()}
assert all(g is not None for g in grads.values()), 'a parameter got no gradient'
finite = all(torch.isfinite(g).all() for g in grads.values())
gnorm = float(sum(float(g.norm()) for g in grads.values()))
print('  %d tensors, all finite: %s, total |grad| %.3e' % (len(grads), finite, gnorm))
assert finite and gnorm > 0, 'no gradient or NaN'
m.zero_grad(set_to_none=True)
del out, loss
torch.cuda.empty_cache()

print('=== 5. the loss is finite and behaves at both ends ===')
with torch.inference_mode():
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
    praw = m._res_raw.detach().clone()
print('  |raw| median %.3f px' % float(praw.norm(dim=1).median()))
tgt = torch.zeros_like(praw)
tgt[:, 0] = 0.3          # synthetic 0.3 px target: loss must be 0.5*(2*0.3)^2
l0 = float(hyp_loss(torch.zeros_like(praw), tgt, None, s=S, delta=1.0))
print('  loss at |t|=0.3 px = %.6f  (expect %.6f)' % (l0, 0.5 * 0.6 ** 2))
assert abs(l0 - 0.5 * 0.36) < 1e-4
tgt_big = torch.zeros_like(praw)
tgt_big[:, 0] = 40.0
lb = float(hyp_loss(torch.zeros_like(praw), tgt_big, None, s=S, delta=1.0))
print('  loss at |t|=40 px = %.3f  (saturates, finite: %s)'
      % (lb, bool(np.isfinite(lb))))
assert np.isfinite(lb) and lb < 1e3

print('=== 6. the applied field is not far from the old head ===')
print('  new |d| mean %.4f vs old %.4f px'
      % (float(pred.norm(dim=1).mean()), float(d_old.norm(dim=1).mean())))
assert float(pred.norm(dim=1).mean()) < 0.5, 'new head moves far more than the old one'
print('  output differs from the old head by %.4f (mean |dY|)'
      % float((o_new.float() - o_old.float()).abs().mean()))

print('\nALL OK')
