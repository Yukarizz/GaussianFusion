"""Control: with warp_residual off and BFF-T off, does base collapse to plain max-Y?"""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy import ndimage as ndi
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

with torch.inference_mode():
    f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    g01, g10 = m.rife(i0, i1, torch.full((1,), 0.5, device='cuda'))
    w0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    w1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    j0 = y_np(flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    j1 = y_np(flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    mx = np.maximum(0.5 * (w0 + w1), 0.5 * (j0 + j1))[y0:y0 + h, x0:x0 + w]

    out = {}
    for tag, wr, tri in (('warpres on, tri on', True, True),
                         ('warpres on, tri off', True, False),
                         ('warpres OFF, tri off', False, False)):
        m.warp_residual, m.tri_module = wr, tri
        m.arm_flow_selfsup()
        m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
        out[tag] = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

def lap(c):
    return 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]

print('%-22s %10s %10s %10s' % ('variant', 'ncc vs mx', 'mean|diff|', 'lap-var'))
print('-' * 56)
print('%-22s %10s %10s %10.5f' % ('plain maxY (mine)', '-', '-', lap(mx).var()))
for k, v in out.items():
    c = y_np(v)[y0:y0 + h, x0:x0 + w]
    print('%-22s %10.4f %10.4f %10.5f' % (k, ncc(c, mx), np.abs(c - mx).mean(), lap(c).var()))

# how much does the learned residual disagree between the two endpoints?
print('\nflow_res stats:', {k: round(float(v), 4)
                            for k, v in getattr(m, '_flow_res_stats', {}).items()})
