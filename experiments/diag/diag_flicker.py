"""Decompose temporal flicker into (a) demo anchor switching and (b) model jitter.

demo_fusion.py slides the anchor pair every few output frames:

    pos 2.50 -> anchors (0,4) tau=0.625
    pos 3.00 -> anchors (1,5) tau=0.500     <- entirely different input frames
    pos 3.50 -> anchors (2,6) tau=0.375

So consecutive GIF frames are conditioned on different input pairs, which pops
even for a perfect model.  This script separates that from genuine model
inconsistency by also running a *fixed anchor pair* with a tau sweep.

Flicker metric
--------------
For a sequence f_0..f_T:
    d1      mean |f_t - f_{t-1}|            (frame-to-frame change)
    flick   mean |f_t - (f_{t-1}+f_{t+1})/2|  (curvature; natural motion is
            nearly linear at constant velocity, so a smooth sequence has low
            curvature regardless of how fast things move)

To normalise against motion, ratio = d1 / expected, where expected is what a
perfect linear interpolation would produce for that temporal step.

Usage: python diag_flicker.py --model save/run_h_v2/best.pth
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
from torchvision.utils import save_image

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


def d1(seq):
    """mean absolute frame-to-frame difference"""
    return float(np.mean([(seq[i] - seq[i - 1]).abs().mean().item()
                          for i in range(1, len(seq))]))


def flick(seq):
    """mean curvature: how far each frame deviates from its neighbours' average"""
    vals = [(seq[i] - 0.5 * (seq[i - 1] + seq[i + 1])).abs().mean().item()
            for i in range(1, len(seq) - 1)]
    return float(np.mean(vals))


def demo_schedule(n, interval, factor):
    """Replica of demo_fusion.select_anchor_indices_at_time + positions."""
    pos = []
    for i in range(n - 1):
        for s in range(factor):
            pos.append(i + s / factor)
    pos.append(float(n - 1))
    out = []
    for p in pos:
        iv = min(max(1, interval), n - 1)
        left = int(round(p - iv / 2.0))
        left = max(0, min(left, n - 1 - iv))
        right = left + iv
        tau = max(0.0, min(1.0, (p - left) / iv))
        out.append((p, left, right, tau))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--video', default='0114_1551')
    ap.add_argument('--start', type=int, default=520)
    ap.add_argument('--nframes', type=int, default=13)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default='save/flicker.png')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    model = load_model(args.model, args.config, dev)
    to_t = transforms.ToTensor()

    vdir = Path(args.data_root) / 'visible_Enhance' / args.video
    idir = Path(args.data_root) / 'infrared_Enhance' / args.video
    files = sorted(vdir.glob('*.png'))[args.start: args.start + args.nframes]
    idx0 = args.start
    vis = [to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev) for f in files]
    ir = [to_t(Image.open(idir / f.name).convert('RGB')).unsqueeze(0).to(dev) for f in files]
    n = len(files)
    print(f'video={args.video} frames {idx0}..{idx0 + n - 1}  ({n} source frames)')

    # ---------------------------------------------------------------- A: demo schedule
    sched = demo_schedule(n, args.interval, 2)
    outs, metas = [], []
    with torch.inference_mode():
        for p, l, r, tau in sched:
            o = model(vis[l], ir[l], vis[r], ir[r], scale=(1.0, 1.0),
                      tau=torch.tensor([tau], device=dev)).clamp(0, 1)
            outs.append(o[0].cpu())
            metas.append((p, l, r, tau))
    dA, fA = d1(outs), flick(outs)
    # a perfect linear interpolation of the same schedule: expected step size
    expA = np.mean([(0.5 * (vis[m[2]] - vis[m[1]])).abs().mean().item() for m in metas])

    # ---------------------------------------------------------------- B: fixed anchors
    L, R = 0, n - 1
    taus = [i / 10 for i in range(0, 11)]
    outsB = []
    with torch.inference_mode():
        for t in taus:
            o = model(vis[L], ir[L], vis[R], ir[R], scale=(1.0, 1.0),
                      tau=torch.tensor([t], device=dev)).clamp(0, 1)
            outsB.append(o[0].cpu())
    dB, fB = d1(outsB), flick(outsB)
    expB = (vis[R] - vis[L]).abs().mean().item() / 10.0

    # ---------------------------------------------------------------- C: quality per frame
    psnrs = []
    for (p, l, r, tau), o in zip(metas, outs):
        gi = int(round(p))
        if 0 <= gi < n:
            t = vis[gi][0].cpu()
            psnrs.append((p, (-10 * torch.log10(((o - t) ** 2).mean() + 1e-8)).item()))
    gt_int = [v[0].cpu() for v in vis]

    print(f'\nGT sequence (integer frames)        d1={d1(gt_int):.5f}  flick={flick(gt_int):.5f}')

    print('\n--- A. demo sliding anchors (interval=%d, interp x2) ---' % args.interval)
    print(f'  consecutive diff  d1    = {dA:.5f}')
    print(f'  expected if perfect     = {expA:.5f}   ratio = {dA / expA:.2f}x')
    print(f'  curvature flicker       = {fA:.5f}')
    print('  anchor pairs used:',
          ' '.join(f'({m[1]},{m[2]})' for m in metas))

    print('\n--- B. fixed anchor pair (%d..%d), tau 0.0..1.0 ---' % (L, R))
    print(f'  consecutive diff  d1    = {dB:.5f}')
    print(f'  expected if perfect     = {expB:.5f}   ratio = {dB / expB:.2f}x')
    print(f'  curvature flicker       = {fB:.5f}')

    print('\n--- C. per-frame PSNR vs GT (schedule A) ---')
    for p, v in psnrs:
        bar = '#' * int(max(0, v - 10))
        print(f'  pos {p:5.2f}  psnr {v:6.2f}  {bar}')
    vals = [v for _, v in psnrs]
    print(f'  mean {np.mean(vals):.2f}  min {np.min(vals):.2f}  '
          f'max {np.max(vals):.2f}  spread {np.max(vals) - np.min(vals):.2f}')

    if args.out:
        save_image(torch.stack(outs), args.out.replace('.png', '_A.png'), nrow=1)
        save_image(torch.stack(outsB), args.out.replace('.png', '_B.png'), nrow=1)
        print(f'\nsaved {args.out.replace(".png", "_A.png")} (demo schedule) '
              f'and _B.png (fixed anchors)')


if __name__ == '__main__':
    main()
