"""Sweep occlusions-mask steepness at inference on the moving-SUV clip.

occ_gamma controls how hard the forward-backward consistency mask switches
between the two warped endpoints. A soft mask averages both -> a translucent
double. This checks whether a steeper mask recovers a solid single object.

Usage: python sweep_occ_gamma.py --model save/run_h_v2/best.pth
"""
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

import kornia
import models


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def fusion_target(v, i):
    vy = kornia.color.rgb_to_ycbcr(v)
    iy = kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], 1)).clamp(0, 1)


VIDEO = '0112_1732'
START = 172
N = 4
NS = 6

cfg = yaml.safe_load(open('configs/train/train-m3svd-fusion.yaml'))
to_t = transforms.ToTensor()
vd = Path('data/M3SVD/test/visible_Enhance') / VIDEO
idr = Path('data/M3SVD/test/infrared_Enhance') / VIDEO
fs = sorted(vd.glob('*.png'))

batch = []
for k in range(NS):
    b = START + k * N
    f0, f1, fg = fs[b], fs[b + N], fs[b + N // 2]
    batch.append((
        to_t(Image.open(f0).convert('RGB'))[None].cuda(),
        to_t(Image.open(idr / f0.name).convert('RGB'))[None].cuda(),
        to_t(Image.open(f1).convert('RGB'))[None].cuda(),
        to_t(Image.open(idr / f1.name).convert('RGB'))[None].cuda(),
        to_t(Image.open(fg).convert('RGB'))[None].cuda(),
    ))

print(f'{"occ_gamma":>10} | {"->target":>9} | {"->GT":>7} | {"grad ratio":>10}')
print('-' * 44)
for g in (4.0, 8.0, 16.0, 32.0):
    c = copy.deepcopy(cfg)
    c['model']['args']['occ_gamma'] = g
    m = models.make(c['model']).cuda()
    ck = torch.load('save/run_h_v2/best.pth', map_location='cpu')
    sd = ck['model'] if 'model' in ck else ck
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    a, b, gr = [], [], []
    with torch.no_grad():
        for v0, i0, v1, i1, gt in batch:
            o = m(v0, i0, v1, i1, scale=(1.0, 1.0),
                  tau=torch.tensor([0.5]).cuda()).clamp(0, 1)
            a.append(psnr(o, fusion_target(gt, (0.5 * i0 + 0.5 * i1).clamp(0, 1))))
            b.append(psnr(o, gt))
            gy = y = lambda x: ((x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
                                + (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()) / 2
            gr.append((gy(o) / gy(gt)).item())
    print(f'{g:>10.0f} | {np.mean(a):>9.3f} | {np.mean(b):>7.3f} | {np.mean(gr):>10.3f}')
