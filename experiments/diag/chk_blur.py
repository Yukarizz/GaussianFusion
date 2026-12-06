"""Is the model's visible warp just a blurred version of the one I build?"""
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
v0, v1 = ld('vis', a0), ld('vis', a1)
i0, i1 = ld('ir', a0), ld('ir', a1)
tt = torch.full((1, 1, 1, 1), 0.5, device='cuda')
y0, x0, h, w = 292, 125, 62, 178
cap = {}
orig = m._maxy_fuse
m._maxy_fuse = lambda v, i: (cap.setdefault('p', (v.detach().clone(), i.detach().clone())), orig(v, i))[1]
m.tri_module = False
with torch.inference_mode():
    f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    m.arm_flow_selfsup()
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
mod = y_np(cap['p'][0][0].permute(1, 2, 0).float().cpu().numpy())

def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

def lap(c):
    return 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]

print('target (model warp) lap %.5f' % lap(mod[y0:y0 + h, x0:x0 + w]).var())
for sg in (0.0, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6):
    a = y_np(v0[0].permute(1, 2, 0).cpu().numpy())
    b = y_np(v1[0].permute(1, 2, 0).cpu().numpy())
    if sg > 0:
        a, b = ndi.gaussian_filter(a, sg), ndi.gaussian_filter(b, sg)
    A = torch.from_numpy(a).cuda().float()[None].repeat(3, 1, 1)[None]
    B = torch.from_numpy(b).cuda().float()[None].repeat(3, 1, 1)[None]
    with torch.inference_mode():
        w0 = flow_warp(A, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        w1 = flow_warp(B, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    mine = y_np(0.5 * (w0 + w1))
    c = mine[y0:y0 + h, x0:x0 + w]
    print('sigma %.1f  ncc %.4f  lap %.5f  mean|diff| %.4f'
          % (sg, ncc(c, mod[y0:y0 + h, x0:x0 + w]), lap(c).var(),
             np.abs(c - mod[y0:y0 + h, x0:x0 + w]).mean()))
