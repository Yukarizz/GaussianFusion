"""What kind of flicker is it? Frame-level statistics across a fused sequence.

Global mean |f_t - f_{t-1}| came out normal (0.94x natural motion), so the
flicker is not the whole frame jumping.  This looks at per-frame statistics that
the eye is very sensitive to but that average out in a global difference:

  mean Y      brightness pumping (white thermal blobs appearing/disappearing)
  grad energy edge strength -> "texture boiling"
  lap var     fine focus -> "shimmering"

For each series we report the coefficient of variation (std/mean) and the
temporal curvature, both relative to the same statistics on the GT sequence.

Usage: python diag_flicker_type.py --model save/run_h_v2/best.pth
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

import kornia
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


def stats(x):
    """x: [1,3,H,W] tensor on cuda -> (meanY, grad, lap)"""
    y = kornia.color.rgb_to_ycbcr(x)[:, 0:1]
    g = ((y[:, :, :, 1:] - y[:, :, :, :-1]).abs().mean()
         + (y[:, :, 1:, :] - y[:, :, :-1, :]).abs().mean()) / 2
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(1, 1, 1, 1)
    lv = F.conv2d(y, k).var()
    return float(y.mean()), float(g), float(lv)


def describe(name, series):
    a = np.array(series)
    cv = a.std() / (a.mean() + 1e-8)
    curv = np.mean(np.abs(a[1:-1] - 0.5 * (a[:-2] + a[2:]))) / (a.mean() + 1e-8)
    print(f'  {name:<14} mean={a.mean():.4f}  cv={cv * 100:5.2f}%  curvature={curv * 100:5.2f}%')
    return cv, curv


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
        outs = []
        with torch.inference_mode():
            for p in poss:
                iv = min(args.interval, n - 1)
                left = max(0, min(int(round(p - iv / 2.0)), n - 1 - iv))
                right = left + iv
                tau = max(0.0, min(1.0, (p - left) / iv))
                o = model(vis[left], ir[left], vis[right], ir[right],
                          scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev)).clamp(0, 1)
                outs.append(o)

        print(f'\n=== {video}  frames {args.start}..{args.start + n - 1}  '
              f'({len(outs)} fused frames) ===')
        print('  fused sequence:')
        mY, gr, lv = zip(*[stats(o) for o in outs])
        describe('mean Y', mY)
        describe('grad energy', gr)
        describe('lap var', lv)
        print('  GT sequence (integer frames):')
        g = [stats(v) for v in vis]
        describe('mean Y', [x[0] for x in g])
        describe('grad energy', [x[1] for x in g])
        describe('lap var', [x[2] for x in g])

        print('  per-frame grad energy (fused):')
        a = np.array(gr)
        print('   ', ' '.join(f'{v:.4f}' for v in a))


if __name__ == '__main__':
    main()
