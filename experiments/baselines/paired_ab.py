"""Paired A/B of two checkpoints on the eval_tau protocol.

The aggregate table answers "is the mean different"; this answers "on how many
of the 90 pairs did it win, and is the difference larger than the spread".
Same protocol as eval_tau: gap 8, tau 0.5, GT = max(Yvis, Yir), motion region =
top quartile of |tau * f01|, and the mask comes from the frozen RIFE flow, so
both models are scored on identical pixels.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import metrics, y_np, arr, path, D, maxy, maxy_y

to_t = T.ToTensor()


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='save/run_tri_refine/best.pth')
    ap.add_argument('--acfg', default='configs/train/train-m3svd-tri-refine.yaml')
    ap.add_argument('--b', default='save/run_tri_fbcons/best.pth')
    ap.add_argument('--bcfg', default='configs/train/train-m3svd-tri-fbcons.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--csv', default='')
    args = ap.parse_args()

    dev = 'cuda'
    ma = load_model(args.a, args.acfg, dev).eval()
    mb = load_model(args.b, args.bcfg, dev).eval()
    ma.arm_flow_selfsup()
    mb.arm_flow_selfsup()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows = []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            with torch.inference_mode():
                pa = np_img(ma(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
                pb = np_img(mb(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
                # identical scoring region for both: the frozen RIFE flow
                f01, _ = mb.rife(v0, v1, torch.full((1,), tau, device=dev))
                mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            msk = mag >= float(np.quantile(mag, 0.75))
            ra = metrics(y_np(pa), g, msk)
            rb = metrics(y_np(pb), g, msk)
            rows.append(dict(scene=s, a0=a0, mag=float(mag.mean()),
                             d_psnr=rb['psnr'] - ra['psnr'],
                             d_mot=rb['psnr_m'] - ra['psnr_m'],
                             d_ssim=rb['ssim'] - ra['ssim'],
                             d_lap=rb['lap'] - ra['lap'],
                             a_psnr=ra['psnr'], b_psnr=rb['psnr']))
            print('  %-14s a0=%3d  %6.3f -> %6.3f  %+6.3f  mot %+6.3f'
                  % (s, a0, ra['psnr'], rb['psnr'], rows[-1]['d_psnr'],
                     rows[-1]['d_mot']))

    d = np.array([r['d_psnr'] for r in rows])
    dm = np.array([r['d_mot'] for r in rows])
    ds = np.array([r['d_ssim'] for r in rows])
    dl = np.array([r['d_lap'] for r in rows])
    n = len(d)
    print('\n=== %d pairs, B - A ===' % n)
    for name, x, unit in (('PSNR', d, 'dB'), ('motion PSNR', dm, 'dB'),
                          ('SSIM', ds, ''), ('lapvar', dl, '')):
        t = x.mean() / (x.std(ddof=1) / np.sqrt(n)) if n > 1 and x.std() > 0 else 0.0
        print('  %-12s mean %+.4f %s  median %+.4f  wins %d/%d  t=%+.2f'
              % (name, x.mean(), unit, np.median(x), int((x > 0).sum()), n, t))
    mag = np.array([r['mag'] for r in rows])
    print('\n  by motion magnitude (mean |tau*f01| px):')
    for lo, hi in ((0, 2), (2, 6), (6, 1e9)):
        m = (mag >= lo) & (mag < hi)
        if m.sum():
            print('    %5.1f-%5.1f  n=%3d  dPSNR %+.4f  dMot %+.4f'
                  % (lo, min(hi, 99), int(m.sum()), d[m].mean(), dm[m].mean()))
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('\n  wrote %s' % args.csv)


if __name__ == '__main__':
    main()
