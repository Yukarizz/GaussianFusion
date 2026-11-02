"""Are the two cameras co-registered at all?

`gray_shift` saturated at the edge of its search range on every window, which
means the IR/visible offset is at least 6 px.  That matters twice: (a) the
visible flow cannot be applied to infrared if the sensors disagree on where a
pixel is, and (b) the fusion max(Y_vis, Y_ir) compares pixels that are not the
same point in the world, so it picks the wrong source along every edge.

Estimates the offset from the *anchor pair* only (frame L of both modalities,
same timestamp), so it uses no ground-truth midpoint and is a legitimate
calibration.  Cross-modal matching is done on gradient magnitude with
normalised cross-correlation, since raw luminance differs between modalities.
"""
import sys
from pathlib import Path

import json

import kornia
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G, R = 8, 24


def gradmag(x, s=2):
    """Blurred gradient magnitude: comparable across modalities."""
    g = kornia.color.rgb_to_grayscale(x)
    g = F.avg_pool2d(g, s)
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, ky, padding=1)
    m = (gx * gx + gy * gy).sqrt()
    m = m - m.mean()
    return m / (m.std() + 1e-6)


def best_shift(v, i, r=R):
    mv, mi = gradmag(v), gradmag(i)
    mv = mv[..., r:-r, r:-r]
    best = (-9.0, 0, 0, 0.0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            mi_s = mi[..., r + dy:mi.shape[2] - r + dy, r + dx:mi.shape[3] - r + dx]
            v = float((mv * mi_s).mean())
            if dy == 0 and dx == 0:
                zero = v
            if v > best[0]:
                best = (v, dy, dx, 0.0)
    return best[1], best[2], best[0], zero


ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(r['clip'], r['L']) for r in ref['per']]

print('%-11s %-4s %6s %6s %8s %8s' % ('clip', 'L', 'dy', 'dx', 'ncc@best', 'ncc@0'))
print('-' * 48)
res = []
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, ia = ld(vf[L]), ld(IRDIR / clip / vf[L].name)
    b, ib = ld(vf[L + G]), ld(IRDIR / clip / vf[L + G].name)
    for tag, v, i in (('L', a, ia), ('L+8', b, ib)):
        with torch.inference_mode():
            dy, dx, ncc, n0 = best_shift(v, i)
        res.append((dy, dx, ncc, n0))
        print('%-11s %-4s %6d %6d %8.3f %8.3f' % (clip, tag, dy, dx, ncc, n0), flush=True)

n = len(res)
print()
print('median offset  dy %+.1f  dx %+.1f'
      % (sorted(r[0] for r in res)[n // 2], sorted(r[1] for r in res)[n // 2]))
print('mean shift     dy %+.2f  dx %+.2f'
      % (sum(r[0] for r in res) / n, sum(r[1] for r in res) / n))
print('mean |shift|   %.2f px' % (sum((r[0] ** 2 + r[1] ** 2) ** 0.5 for r in res) / n))
print('NCC at best %.3f  vs at zero %.3f' % (sum(r[2] for r in res) / n, sum(r[3] for r in res) / n))
