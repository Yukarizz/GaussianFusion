"""Does the Gaussian offset cap cause the ghosting on fast-moving objects?

`multiscale_offset_max` bounds how far a Gaussian can move from its grid slot
(16 ps px = 32 output px at scale 1). The SUV in 0112_1732 travels ~28 px over
the 4-frame anchor gap, i.e. right at the cap. When offsets saturate, the
Gaussians pile up at the boundary instead of following the object, which renders
as a translucent smear.

This rebuilds the model at several caps (weights unchanged) and scores the same
clip against the visible GT and against the fusion target.

Usage: python diag_offset_cap.py --model save/run_h_v2/best.pth
"""
import argparse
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


def fusion_target(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], 1)).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--video', default='0112_1732')
    ap.add_argument('--start', type=int, default=172)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    cfg = yaml.safe_load(open(args.config))
    to_t = transforms.ToTensor()

    vdir = Path(args.data_root) / 'visible_Enhance' / args.video
    idir = Path(args.data_root) / 'infrared_Enhance' / args.video
    files = sorted(vdir.glob('*.png'))
    N = args.interval

    batch = []
    for i in range(args.n):
        b = args.start + i * N
        f0, f1, fg = files[b], files[b + N], files[b + N // 2]
        v0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(dev)
        v1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(dev)
        i0 = to_t(Image.open(idir / f0.name).convert('RGB')).unsqueeze(0).to(dev)
        i1 = to_t(Image.open(idir / f1.name).convert('RGB')).unsqueeze(0).to(dev)
        gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(dev)
        batch.append((v0, i0, v1, i1, gt))

    print(f'{args.video}  tau=0.5, interval={N}, n={args.n}')
    print(f'{"offset_max":>11} | {"PSNR->GT":>9} | {"PSNR->target":>12}')
    print('-' * 39)
    for cap in (8.0, 16.0, 24.0, 32.0, 48.0):
        c = copy.deepcopy(cfg)
        c['model']['args']['multiscale_offset_max'] = cap
        model = models.make(c['model']).to(dev)
        ck = torch.load(args.model, map_location='cpu')
        sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        model.eval()
        g, t = [], []
        with torch.no_grad():
            for v0, i0, v1, i1, gt in batch:
                o = model(v0, i0, v1, i1, scale=(1.0, 1.0),
                          tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
                g.append(psnr(o, gt))
                t.append(psnr(o, fusion_target(gt, (0.5 * i0 + 0.5 * i1).clamp(0, 1))))
        print(f'{cap:>11.0f} | {np.mean(g):>9.3f} | {np.mean(t):>12.3f}')


if __name__ == '__main__':
    main()
