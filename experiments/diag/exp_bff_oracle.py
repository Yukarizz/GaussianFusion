"""How much headroom is there in "candidates come from elsewhere"?

BFF-T currently composites candidates taken FROM THE SAME PIXEL, so its reachable
set is the convex hull of (base, c_vis, c_ir) -- measured repeatedly, that set has
nothing better than hard max, hence alpha -> 0.

This measures the alternative the fix proposes: give each layer a learnable
displacement, so a layer's colour comes from where that surface actually is.
Oracle: per pixel, pick the best among base, c_ir, and c_vis shifted by a small
set of displacements.  The gap to the model is the headroom of that design.
"""
import glob, os, sys
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
SC = ['0115_1829', '0111_1753', '0117_1620', '0111_1716', '1230_1154']
SHIFTS = [(0, 0), (4, 0), (-4, 0), (0, 4), (0, -4), (8, 0), (-8, 0)]


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - 160:h // 2 + 160, w // 2 - 160:w // 2 + 160].to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


m = load_model('save/run_tri_v2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
print('%-10s %8s %8s %8s %8s' % ('scene', 'model', 'maxY', 'oraSame', 'oraShift'))
rows = []
for s in SC:
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0 = n // 2 - 4
    v0, i0, v1, i1 = ld(s, 'vis', a0), ld(s, 'ir', a0), ld(s, 'vis', a0 + 8), ld(s, 'ir', a0 + 8)
    gt = torch.max(luma(ld(s, 'vis', a0 + 4)), luma(ld(s, 'ir', a0 + 4)))
    tt = torch.tensor([0.5], device=dev)
    with torch.inference_mode():
        out = luma(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
        fv = m.rife(v0, v1, tt)[0]
        fi = m.rife(i0, i1, tt)[0]
        base = 0.5 * (flow_warp(v0, -0.5 * fv) + flow_warp(v1, -0.5 * fv))
        cir = 0.5 * (flow_warp(i0, -0.5 * fi) + flow_warp(i1, -0.5 * fi))
        lb, li = luma(base), luma(cir)
        mx = torch.maximum(lb, li)
        cands = [lb, li]
        for dx, dy in SHIFTS[1:]:
            sh = torch.zeros_like(fv)
            sh[:, 0] = dx
            sh[:, 1] = dy
            cands.append(luma(0.5 * (flow_warp(v0, -0.5 * fv + sh) +
                                    flow_warp(v1, -0.5 * fv + sh))))
        # oracle = per pixel, pick the candidate closest to the truth.  Same
        # pipeline for both sets, only the candidate set differs, so the gap is
        # attributable to "where the candidate comes from".
        def ora(cs):
            st = torch.cat(cs, dim=1)
            e = (st - gt).abs()
            return torch.gather(st, 1, e.argmin(dim=1, keepdim=True))
        o_same = ora([lb, li])
        o_shift = ora(cands)
    rows.append((psnr(out, gt), psnr(mx, gt), psnr(o_same, gt), psnr(o_shift, gt)))
    print('%-10s %8.3f %8.3f %8.3f %8.3f' % (s, rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3]))
a = np.array(rows).mean(axis=0)
print('\nmean   model %.3f   maxY(warp) %.3f   oracle same-pixel %.3f   oracle shifted %.3f'
      % (a[0], a[1], a[2], a[3]))
print('headroom from shifted candidates: %+.3f dB' % (a[3] - a[2]))
