"""Is the doubling in the input pair, or does the fusion rule create it?

Two measurements on one crop of painted characters:

1. w0 vs wn -- the two visible anchors warped to tau.  Their sub-pixel offset is
   the amplitude of the ghost that the average 0.5*(w0+wn) carries.
2. shifted correlation against the target: r(d) = corr(panel, GT shifted by d).
   A clean single copy peaks at one d and decays; a ghost keeps a secondary
   maximum one stroke-width away, because two copies sit in the same panel.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_stroke.py
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np
from models.gaussian_fusion import flow_warp
from baselines_m3svd import build

to_t = T.ToTensor()


def lsq_fit(y, g):
    a = np.stack([y.ravel(), np.ones(y.size)], 1)
    sol, *_ = np.linalg.lstsq(a, g.ravel().astype(np.float64), rcond=None)
    return np.clip(y * sol[0] + sol[1], 0, 1)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--t', type=int, default=334)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--box', default='245,120,135,180')
    args = ap.parse_args()

    dev = 'cuda'
    y0, x0, h, w = (int(v) for v in args.box.split(','))
    a0, a1 = args.t - args.gap // 2, args.t + args.gap // 2
    tau = 0.5

    m = load_model(args.ckpt, args.cfg, dev).eval()
    ld = lambda mod, i: to_t(Image.open(dpath(args.scene, mod, i))
                             .convert('RGB')).unsqueeze(0).to(dev)
    v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
    tt = torch.full((1, 1, 1, 1), tau, device=dev)

    with torch.inference_mode():
        f01, f10 = m.rife(v0, v1, torch.full((1,), tau, device=dev))
        g01, g10 = m.rife(i0, i1, torch.full((1,), tau, device=dev))
        w0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        w1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        j0 = flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j1 = flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        m.arm_flow_selfsup()
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        wrb = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    g = np.maximum(y_np(arr(dpath(args.scene, 'vis', args.t))),
                   y_np(arr(dpath(args.scene, 'ir', args.t))))
    wv = 0.5 * (w0 + w1)
    wi = y_np(0.5 * (j0 + j1))
    mx = np.maximum(wv, wi)
    ours = y_np(out[0].permute(1, 2, 0).float().cpu().numpy())
    base = y_np(wrb)

    # ---- 1. sub-pixel offset between the two warped visible anchors
    A = w0[y0:y0 + h, x0:x0 + w]
    B = w1[y0:y0 + h, x0:x0 + w]
    best, bs = (0, 0), -2
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            b = B[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            a = A[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            c = ncc(a, b)
            if c > bs:
                bs, best = c, (dy, dx)
    # parabola refinement along each axis at the winning shift
    dy0, dx0 = best

    def sub(axis):
        d = dy0 if axis == 0 else dx0
        vals = []
        for k in (-1, 0, 1):
            dd = d + k
            if axis == 0:
                b = B[max(0, dd):h + min(0, dd), :]
                a = A[max(0, -dd):h - max(0, dd), :]
            else:
                b = B[:, max(0, dd):w + min(0, dd)]
                a = A[:, max(0, -dd):w - max(0, dd)]
            vals.append(ncc(a, b))
        num = vals[0] - vals[2]
        den = vals[0] - 2 * vals[1] + vals[2]
        return d + (0.5 * num / den if abs(den) > 1e-9 else 0.0)

    print('w0 vs wn inside the crop: integer shift %s, sub-pixel (dy,dx) = (%.2f, %.2f) px'
          % (best, sub(0), sub(1)))
    print('  -> 0.5*(w0+wn) carries two copies separated by that much\n')

    # ---- 2. shifted correlation against the target
    pan = {'wv = mean of warps': wv, "max'Y'": mx, 'baseline': base,
           'CDDFuse+lsq': lsq_fit(np.clip(build('cddfuse', dev)(wv, wi), 0, 1), g),
           'EMMA+lsq': lsq_fit(np.clip(build('emma', dev)(wv, wi), 0, 1), g),
           'ours': ours}

    # rows where the target actually has strokes, so the test is about text
    gb = g[y0:y0 + h, x0:x0 + w]
    rowvar = np.abs(np.diff(gb, axis=1)).sum(1)
    band = np.argsort(rowvar)[-int(0.45 * h):]
    print('rows used: %d of %d (the stroke band)' % (len(band), h))
    print('\n%-20s %s' % ('panel', '  '.join('%+d' % d for d in range(-4, 5))))
    for k, v in pan.items():
        c = v[y0:y0 + h, x0:x0 + w]
        rs = []
        for d in range(-4, 5):
            if d >= 0:
                a, b = c[band, d:], gb[band, :w - d]
            else:
                a, b = c[band, :w + d], gb[band, -d:]
            rs.append(ncc(a, b))
        print('%-20s %s' % (k, '  '.join('%+.2f' % r for r in rs)))
    print('\n(d = pixels the panel is shifted against the target; a second local '
          'maximum beside the main one is a ghost copy)')


if __name__ == '__main__':
    main()
