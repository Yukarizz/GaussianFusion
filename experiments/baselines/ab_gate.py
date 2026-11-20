"""Isolate the gate: same checkpoint, three states, 90 pairs.

Comparing two checkpoints mixes retraining with the gate. This runs ONE
checkpoint with the gate forced open and with it active, on the same pairs:

  base    output entering the refine stage
  open    head displacement applied everywhere
  gated   head displacement faded out where the cycle is clean

`gated - open` is the gate's own effect; `open - base` is what the head does.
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
from eval_tau import metrics, y_np, arr, path, D, maxy_y

to_t = T.ToTensor()


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_fbcons/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-fbcons.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--csv', default='')
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.config, dev).eval()
    m.arm_flow_selfsup()
    lo, hi = m.fb_gate_lo, m.fb_gate_hi
    rows = []
    for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            tau = (tm - a0) / float(a1 - a0)

            def tp(mod, i):
                return to_t(Image.open(path(s, mod, i)).convert('RGB'))\
                    .unsqueeze(0).to(dev)
            v0, v1, i0, i1 = tp('vis', a0), tp('vis', a1), tp('ir', a0), tp('ir', a1)
            with torch.inference_mode():
                og = np_img(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
                ob = np_img(m._pre_refine.float().clamp(0, 1))
                f01, _ = m.rife(v0, v1, torch.full((1,), tau, device=dev))
                mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
                m.fb_gate_lo, m.fb_gate_hi = 1.01, 1.02
                oo = np_img(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
                m.fb_gate_lo, m.fb_gate_hi = lo, hi
            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            msk = mag >= float(np.quantile(mag, 0.75))
            rb, ro, rg = (metrics(y_np(x), g, msk) for x in (ob, oo, og))
            rows.append(dict(scene=s, a0=a0, mag=float(mag.mean()),
                             d_open=ro['psnr'] - rb['psnr'],
                             d_gated=rg['psnr'] - rb['psnr'],
                             d_gate=rg['psnr'] - ro['psnr'],
                             m_open=ro['psnr_m'] - rb['psnr_m'],
                             m_gated=rg['psnr_m'] - rb['psnr_m'],
                             m_gate=rg['psnr_m'] - ro['psnr_m']))

    def stat(name, x):
        x = np.asarray(x)
        t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std() > 0 else 0.0
        print('  %-22s mean %+.4f  median %+.4f  wins %d/%d  t=%+.2f'
              % (name, x.mean(), np.median(x), int((x > 0).sum()), len(x), t))

    n = len(rows)
    print('\n=== %d pairs, one checkpoint (%s) ===' % (n, args.ckpt))
    stat('open  - base (PSNR)', [r['d_open'] for r in rows])
    stat('gated - base (PSNR)', [r['d_gated'] for r in rows])
    stat('GATE  (gated-open)', [r['d_gate'] for r in rows])
    stat('open  - base (mot)', [r['m_open'] for r in rows])
    stat('gated - base (mot)', [r['m_gated'] for r in rows])
    stat('GATE  (mot)', [r['m_gate'] for r in rows])
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('\nwrote %s' % args.csv)


if __name__ == '__main__':
    main()
