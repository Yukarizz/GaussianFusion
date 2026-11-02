"""How grainy is the output, and does the grain move between frames?

The consecutive-frame diff showed fine speckle over the whole frame, not just on
moving edges.  Two numbers describe it:

  hf noise    std(frame - blur(frame, sigma=1))  -> per-pixel high-frequency grain
  grain flick mean over time of |hf_t - hf_{t-1}| -> the grain that the eye sees
              as flicker (static grain does not flicker, changing grain does)

Reported for the model, the alpha blend and the GT frames.

Usage: python diag_grain.py --model save/run_h_v2/best.pth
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
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

import models


def load_model(path, cfg_path, dev):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    ck = torch.load(path, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def blur(x, sigma=1.0):
    r = int(3 * sigma)
    ax = torch.arange(-r, r + 1, device=x.device).float()
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), padding=(r, 0), groups=3)
    return F.conv2d(x, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), padding=(0, r), groups=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--videos', default='0114_1551,0114_1609')
    ap.add_argument('--start', type=int, default=520)
    ap.add_argument('--nframes', type=int, default=13)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    model = load_model(args.model, args.config, dev)
    to_t = transforms.ToTensor()

    for video in args.videos.split(','):
        vdir = Path(args.data_root) / 'visible_Enhance' / video
        idir = Path(args.data_root) / 'infrared_Enhance' / video
        files = sorted(vdir.glob('*.png'))[args.start: args.start + args.nframes]
        vis = [to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        ir = [to_t(Image.open(idir / f.name).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        n = len(files)

        poss = [i + s / 2 for i in range(n - 1) for s in range(2)] + [float(n - 1)]
        outs, blends = [], []
        with torch.inference_mode():
            for p in poss:
                iv = min(args.interval, n - 1)
                left = max(0, min(int(round(p - iv / 2.0)), n - 1 - iv))
                right = left + iv
                tau = max(0.0, min(1.0, (p - left) / iv))
                o = model(vis[left], ir[left], vis[right], ir[right],
                          scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev)).clamp(0, 1)
                outs.append(o)
                blends.append((1 - tau) * vis[left] + tau * vis[right])

        def hf(x):
            return (x - blur(x)).std().item()

        def grain_flick(seq):
            h = [(s - blur(s)) for s in seq]
            return float(np.mean([(h[i] - h[i - 1]).abs().mean().item()
                                  for i in range(1, len(h))]))

        print(f'\n=== {video} ===')
        print(f'{"series":<8} {"hf noise":>9} {"grain flicker":>14}')
        print('-' * 35)
        for nm, seq in (('GT', [v for v in vis]), ('blend', blends), ('model', outs)):
            print(f'{nm:<8} {np.mean([hf(s) for s in seq]):>9.4f} {grain_flick(seq):>14.5f}')

        # effect of a 3-tap temporal filter on the model sequence
        sm = []
        for i in range(len(outs)):
            lo = max(0, i - 1)
            hi = min(len(outs) - 1, i + 1)
            sm.append((outs[lo] + outs[i] + outs[hi]) / 3.0)
        print(f'{"model+3tap":<8} {np.mean([hf(s) for s in sm]):>9.4f} {grain_flick(sm):>14.5f}')
        bs3 = [(blends[max(0, i - 1)] + blends[i] +
                blends[min(len(blends) - 1, i + 1)]) / 3.0
               for i in range(len(blends))]
        print(f"{'blend+3tap':<8} {np.mean([hf(s) for s in bs3]):>9.4f} "
              f"{grain_flick(bs3):>14.5f}")


if __name__ == '__main__':
    main()
