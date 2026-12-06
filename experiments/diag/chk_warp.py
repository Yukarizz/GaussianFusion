"""Capture the exact pair the model fuses, and compare it with the pair I build."""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
s, t, gap = '1230_1154', 334, 8
a0, a1 = t - gap // 2, t + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
tt = torch.full((1, 1, 1, 1), 0.5, device='cuda')
y0, x0, h, w = 292, 125, 62, 178

cap = {}
orig = m._maxy_fuse
def hook(v, i):
    cap.setdefault('pair', (v.detach().clone(), i.detach().clone()))
    return orig(v, i)
m._maxy_fuse = hook
m.tri_module = False

with torch.inference_mode():
    f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    g01, g10 = m.rife(i0, i1, torch.full((1,), 0.5, device='cuda'))
    myw = 0.5 * (y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                 + y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()))
    myi = 0.5 * (y_np(flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                 + y_np(flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()))
    m.arm_flow_selfsup()
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)

v, i = cap['pair']
print('captured pair shape', tuple(v.shape), ' my shape', myw.shape)
mv = y_np(v[0].permute(1, 2, 0).float().cpu().numpy())
mi = y_np(i[0].permute(1, 2, 0).float().cpu().numpy())

def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

def lap(c):
    return 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]

for nm, A, B in (('visible branch', mv, myw), ('infrared branch', mi, myi)):
    a, b = A[y0:y0 + h, x0:x0 + w], B[y0:y0 + h, x0:x0 + w]
    print('%-16s ncc %.4f  mean|diff| %.4f  lap mine %.5f model %.5f'
          % (nm, ncc(a, b), np.abs(a - b).mean(), lap(b).var(), lap(a).var()))
    # best integer shift
    best, bs = (0, 0), -2
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            bb = b[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            aa = a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            c = ncc(aa, bb)
            if c > bs:
                bs, best = c, (dy, dx)
    print('%-16s best shift vs mine %s ncc %.4f' % ('', best, bs))
    dd = a - b
    print('%-16s diff: p5 %.3f p50 %.3f p95 %.3f' % ('', *np.quantile(dd, [.05, .5, .95])))
