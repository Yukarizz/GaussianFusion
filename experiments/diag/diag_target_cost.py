"""How much does the fusion target itself cost in visual fidelity?

The model is supervised on  Y = max(Y_vis, Y_ir),  CbCr = vis.  That target is
*not* the real intermediate frame, so a model that reproduces it perfectly is
already capped in PSNR-vs-GT.  This script measures that cap and how it moves
when the IR brightness injection is attenuated:

    Y_alpha = Y_vis + alpha * relu(Y_ir - Y_vis)      alpha in [0, 1]
    Y_gate  = Y_vis + alpha * relu(Y_ir - Y_vis) * (1 - Y_vis)   # only in dark areas

alpha=1 is the current target (max), alpha=0 is the plain visible frame.

Usage:
  python diag_target_cost.py --n_per_video 3
"""
import argparse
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
from PIL import Image
from torchvision import transforms

import kornia


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--n_per_video', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    np.random.seed(args.seed)

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    videos = sorted(d.name for d in vis_root.iterdir()
                    if d.is_dir() and (ir_root / d.name).is_dir())
    to_t = transforms.ToTensor()

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

    def to_rgb(y, cbcr):
        return kornia.color.ycbcr_to_rgb(torch.cat([y, cbcr], 1)).clamp(0, 1)

    stats = {f'alpha={a}': [] for a in alphas}
    stats['dark_gated'] = []
    per_video = {v: {f'alpha={a}': [] for a in alphas} for v in videos}
    per_video_vis_mean = {}

    for video in videos:
        vfiles = sorted((vis_root / video).glob('*.png'))
        inames = {p.name for p in (ir_root / video).glob('*.png')}
        if len(vfiles) < 4:
            continue
        for _ in range(args.n_per_video):
            i = int(np.random.randint(0, len(vfiles) - 1))
            f = vfiles[i]
            if f.name not in inames:
                continue
            vis = to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev)
            ir = to_t(Image.open(ir_root / video / f.name).convert('RGB')).unsqueeze(0).to(dev)
            vy = kornia.color.rgb_to_ycbcr(vis)
            iy = kornia.color.rgb_to_ycbcr(ir)
            Yv, C = vy[:, 0:1], vy[:, 1:]
            Yi = iy[:, 0:1]
            delta = torch.relu(Yi - Yv)

            for a in alphas:
                tgt = to_rgb((Yv + a * delta).clamp(0, 1), C)
                p = psnr(tgt, vis)
                stats[f'alpha={a}'].append(p)
                per_video[video][f'alpha={a}'].append(p)
                if a == 1.0:
                    per_video_vis_mean[video] = None

            gated = to_rgb((Yv + delta * (1 - Yv)).clamp(0, 1), C)
            stats['dark_gated'].append(psnr(gated, vis))

    print('PSNR of each target definition vs the true visible frame')
    print('(lower = the target itself deviates more from what the eye should see)')
    print(f'{"target":<12} | {"PSNR->vis":>10} | {"IR added (mean)":>16}')
    print('-' * 46)
    for k, v in stats.items():
        print(f'{k:<12} | {np.mean(v):>10.3f} |')

    print('\nper-video alpha=1 (current target) deviation:')
    rows = []
    for v, d in per_video.items():
        if d['alpha=1.0']:
            rows.append((np.mean(d['alpha=1.0']), v))
    for p, v in sorted(rows)[:6]:
        print(f'  worst  {v:<12} {p:>7.3f}')
    for p, v in sorted(rows)[-4:]:
        print(f'  best   {v:<12} {p:>7.3f}')


if __name__ == '__main__':
    main()
