"""Fuse first, interpolate once: is per-modality flow even necessary?

Current pipeline interpolates each modality separately and fuses at t=tau.
The alternative is to fuse the two endpoints into T_0 / T_1 first (max-Y rule),
then run a single interpolation on that pair. One flow, one warp, no modality
disagreement to reconcile -- but also no way to give infrared its own motion,
which is exactly what fixed the ghost.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '.')
import kornia
import torch
from PIL import Image
from torchvision import transforms

from models.rife_flow import RifeFlow

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G, TAU = 8, 0.5


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


luma = lambda x: kornia.color.rgb_to_grayscale(x)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    e = luma(out) - luma(T)
    d = luma(blend) - luma(T)
    thr = torch.quantile(d.abs().flatten(), 1.0 - frac)
    m = d.abs() >= thr
    return float((e[m] * d[m]).sum() / ((d[m] ** 2).sum() + 1e-12))


ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(x['clip'], x['L']) for x in ref['per']]
tau = torch.tensor([TAU], device=dev)
rf = RifeFlow('/home/zeyang/vfi/rife49.onnx', scale=0.5).to(dev).eval()

KEYS = ['blend', 'fuse_first', 'per_modality']
acc = {k: [] for k in KEYS}
print('%-11s %4s | %s' % ('clip', 'L', ' '.join('%12s' % k for k in KEYS)))
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        Ta, Tb = ftgt(a, ia), ftgt(b, ib)
        bl = 0.5 * (Ta + Tb)
        _, _, ff = rf(Ta, Tb, tau, return_image=True)
        _, _, mv = rf(a, b, tau, return_image=True)
        _, _, mi = rf(ia, ib, tau, return_image=True)
        pm = ftgt(mv, mi)
        outs = {'blend': bl, 'fuse_first': ff.clamp(0, 1), 'per_modality': pm}
    line = ''
    for k in KEYS:
        p, gh = psnr(outs[k], T), ghost_coef(outs[k], T, bl)
        acc[k].append((p, gh))
        line += ' %7.2f/%4.2f' % (p, gh)
    print('%-11s %4d |%s' % (clip, L, line))

print('-' * 60)
for k in KEYS:
    print('MEAN %-13s %7.2f/%4.2f' % (
        k, sum(p for p, _ in acc[k]) / len(acc[k]), sum(g for _, g in acc[k]) / len(acc[k])))
bus = [i for i, (c_, L) in enumerate(wins) if c_ == '1230_1154' and L == 368][0]
print('BUS  ' + ' '.join('%s %.2f/%.2f' % (k, *acc[k][bus]) for k in KEYS))
