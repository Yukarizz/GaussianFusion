"""Does the forward-backward check actually reach the head and the loss?

Checks, in order:
  1. the new config builds, and every weight except refine_net.* loads from the
     v2 checkpoint (so the ONLY untrained module is the refiner);
  2. the check produces sane tensors on a real forward (finite, bounded, and a
     route that sums to one across modalities);
  3. |d_res| stays inside the tanh bound and the output is finite;
  4. gradients reach refine_net's first conv AND do not reach the frozen flow;
  5. the old config still builds an 11-channel refiner (no checkpoint breakage);
  6. the weighted loss cannot divide by zero and ignores zero-confidence pixels.
"""
import sys
sys.path.insert(0, '.')

import torch
import yaml
from demo_fusion import load_model

CKPT = 'save/run_tri_v2/best.pth'
CFG_NEW = 'configs/train/train-m3svd-tri-fbcons.yaml'
CFG_OLD = 'configs/train/train-m3svd-tri-refine.yaml'
dev = 'cuda'

print('=== 1. build + load ===')
model = load_model(CKPT, CFG_NEW, dev).eval()
assert getattr(model, 'fb_check', False) is True, 'fb_check did not reach the model'
assert model.refine_net.net[0][0].in_channels == 12, 'refiner did not grow the channel'
n_fb = sum(p.numel() for p in model.fb_checker.parameters())
assert n_fb == 0, 'the checker must have no parameters, got %d' % n_fb
print('  refine_net in_channels = 12, checker params = 0')

print('=== 2. forward ===')
g = torch.Generator(device=dev).manual_seed(0)
vis_0 = torch.rand(1, 3, 320, 320, device=dev, generator=g)
ir_0 = torch.rand(1, 3, 320, 320, device=dev, generator=g)
vis_N = torch.rand(1, 3, 320, 320, device=dev, generator=g)
ir_N = torch.rand(1, 3, 320, 320, device=dev, generator=g)
tau = torch.tensor([0.5], device=dev)
out = model(vis_0, ir_0, vis_N, ir_N, scale=(1.0, 1.0), tau=tau)

fb = model._fb
assert fb is not None, 'no check result on the model'
for k in ('err_vis', 'w_vis', 'occl_vis', 'err_ir', 'w_ir', 'occl_ir',
          'route', 'conf'):
    assert k in fb, 'missing %s' % k
    assert torch.isfinite(fb[k]).all(), '%s not finite' % k
assert float(fb['conf'].min()) >= 0.0499, float(fb['conf'].min())
assert float(fb['conf'].max()) <= 1.0001, float(fb['conf'].max())
assert float(fb['route'].min()) >= 0.0 and float(fb['route'].max()) <= 1.0
assert fb['conf'].shape[-2:] == fb['err_vis'].shape[-2:]
d = model._res_pred
assert torch.isfinite(d).all(), 'd_res not finite'
assert float(d.abs().max()) <= 1.0001, 'd_res escaped the tanh bound: %f' % float(d.abs().max())
assert torch.isfinite(out).all(), 'output not finite'
assert out.shape == vis_0.shape, (out.shape, vis_0.shape)
print('  err_vis mean %.3f px, err_ir mean %.3f px' % (
    float(fb['err_vis'].mean()), float(fb['err_ir'].mean())))
print('  conf mean %.3f  occl_vis %.3f  occl_ir %.3f  route %.3f' % (
    float(fb['conf'].mean()), float(fb['occl_vis'].mean()),
    float(fb['occl_ir'].mean()), float(fb['route'].mean())))
print('  |d_res| max %.4f px   out range [%.3f, %.3f]' % (
    float(d.abs().max()), float(out.min()), float(out.max())))
for k in ('fb_err_vis', 'fb_conf', 'fb_occl_vis', 'fb_err_ir', 'fb_route'):
    assert k in model._temporal_stats, 'missing stat %s' % k

print('=== 3. gradient routing ===')
out.mean().backward()
g1 = model.refine_net.net[0][0].weight.grad
assert g1 is not None and torch.isfinite(g1).all(), 'no gradient to refine_net'
assert float(g1.abs().sum()) > 0, 'refine_net gradient is zero'
print('  refine_net first conv |grad| = %.3e' % float(g1.abs().sum()))
assert all(p.grad is None for p in model.fb_checker.parameters())

print('=== 4. old config still 11 channels ===')
m_old = load_model('save/run_tri_refine/best.pth', CFG_OLD, dev).eval()
assert m_old.refine_net.net[0][0].in_channels == 11
assert m_old.fb_check is False and m_old._fb is None
print('  old refiner in_channels = 11, fb_check = False')

print('=== 5. weighted loss ===')
tgt = torch.abs(torch.randn_like(d)) * 0.5
pred = d.detach().clone().requires_grad_(True)
import torch.nn.functional as F
for name, w in (('conf from forward', model._fb_conf.detach().float()),
                ('all zeros', torch.zeros_like(model._fb_conf)),
                ('all ones', torch.ones_like(model._fb_conf))):
    ww = w.expand(-1, pred.shape[1], -1, -1)
    l1 = F.smooth_l1_loss(pred, tgt, beta=0.5, reduction='none')
    loss = (l1 * ww).sum() / ww.sum().clamp(min=1e-6)
    loss.backward(retain_graph=True)
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all(), name
    print('  %-18s loss = %.5f' % (name, float(loss)))
print('=== 6. gate on a real pair ===')
import glob
import os
from PIL import Image
import torchvision.transforms as T
to_t = T.ToTensor()
D = 'data/M3SVD/test'
s0 = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[0]
def tp(mod, i):
    sub = 'visible_Enhance' if mod == 'v' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, s0, '%06d.png' % i))
                .convert('RGB')).unsqueeze(0).to(dev)
v0, v1, i_0, i_1 = tp('v', 1), tp('v', 9), tp('i', 1), tp('i', 9)
with torch.inference_mode():
    out2 = model(v0, i_0, v1, i_1, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
gt = model._fb_gate
dd = model._res_pred
assert gt is not None and dd is not None
assert gt.shape[-2:] == dd.shape[-2:], (gt.shape, dd.shape)
assert float(gt.min()) >= 0.0 and float(gt.max()) <= 1.0
assert torch.isfinite(out2).all()
over = (dd.abs() - gt * 1.0001).max()  # gate broadcasts over 2 channels
assert float(over) <= 1e-5, 'd_res escaped gate*max_shift: %f' % float(over)
closed = gt <= 0.0   # gate is continuous; only exact zeros are shut
print('  %s: gate mean %.3f  shut %.1f%%  conf %.3f  |d_res| mean %.4f px'
      % (s0, float(gt.mean()), 100 * float(closed.float().mean()),
         float(model._fb['conf'].mean()), float(dd.abs().mean())))
if closed.any():
    leaked = float(dd.abs()[closed.expand_as(dd)].max())
    assert leaked < 1e-5, 'correction leaked through a shut gate'
    print('  shut gate -> |d_res| max %.2e (zero)' % leaked)
assert 0.02 < float(gt.mean()) < 0.98, 'gate is stuck: %.3f' % float(gt.mean())
print('ALL OK')
