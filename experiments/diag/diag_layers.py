#!/usr/bin/env python
"""Are the two modalities' OCCLUSIONS the same set?

If visible and infrared lose information in the same places, then fusion is
just an averaging problem and a weight map is the right answer.  If they lose
it in DIFFERENT places -- visible through glass reflection, infrared through
smoke -- then a per-pixel weight is the wrong object entirely: the correct
operation is per-LAYER, and the layer that wins a pixel is decided by which
one actually carries that pixel, not by a learned 0..1 coefficient.

This script partitions every pixel into four sets using local gradient energy
in each modality, thresholded per-frame (the two sensors have different
absolute contrast, so only within-modality quantiles are portable):

    both      both carry structure      -> any rule works
    vis only  vis sharp, ir flat        -> glass-like: the ir is looking at
                                           a different layer, or nothing
    ir only   ir sharp, vis flat        -> smoke/glare-like: the medium hides
                                           the vis object, ir sees through
    neither   both flat                 -> disocclusion, must be synthesised

Then it measures how much of the interpolation error actually lives in the
"ir only" set.  If that number is small, layering buys nothing.
"""
import os
import sys
import argparse
import csv

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, HERE)
from demo_fusion import load_model            # noqa: E402
from models.gaussian_fusion import flow_warp  # noqa: E402

D = os.path.join(HERE, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def np_img(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def genergy(y, win=9):
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2])
    gy[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    return uniform_filter(np.hypot(gx, gy), win)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--q', type=float, default=0.6,
                    help='within-modality quantile that counts as "carries structure"')
    ap.add_argument('--viz', default='', help='scene to dump a quadrant map for')
    ap.add_argument('--out', default='results_viz/layers/layers.csv')
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, args.config, dev).eval()

    root = os.path.join(D, 'visible_Enhance')
    scenes = args.scenes or sorted(os.listdir(root))

    rows = []
    for s in scenes:
        d = os.path.join(root, s)
        if not os.path.isdir(d):
            continue
        n = len(os.listdir(d))
        starts = [int(n * (i + 0.5) / (args.pairs + 1)) for i in range(args.pairs)]
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            tau = 0.5
            with torch.inference_mode():
                model.arm_flow_selfsup()
                model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                                  model._flow_cache[2])
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                w0 = np_img(flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype))))
                wn = np_img(flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype))))

            # gradient energy of the two WARPED anchors in the tau frame
            yv = 0.5 * (y_np(w0) + y_np(wn))
            yi = 0.5 * (y_np(arr(path(s, 'ir', a0))) + y_np(arr(path(s, 'ir', a1))))
            gv, gi = genergy(yv), genergy(yi)
            tv, ti = np.quantile(gv, args.q), np.quantile(gi, args.q)
            V, I = gv >= tv, gi >= ti

            sets = dict(both=float((V & I).mean()),
                        vis=float((V & ~I).mean()),
                        ir=float((~V & I).mean()),
                        neither=float((~V & ~I).mean()))

            # where does the vis interpolation actually fail?
            ref = y_np(arr(path(s, 'vis', tm)))
            err = np.abs(yv - ref)
            emean = max(err.mean(), 1e-9)
            share = dict(e_both=float(err[V & I].mean() / emean),
                         e_vis=float(err[V & ~I].mean() / emean),
                         e_ir=float(err[~V & I].mean() / emean),
                         e_nei=float(err[~V & ~I].mean() / emean),
                         err=float(err.mean()))

            rows.append(dict(scene=s, a0=a0, **sets, **share))
            print('%-10s %4d  both %.2f vis %.2f ir %.2f neither %.2f  | '
                  'err x: both %.2f vis %.2f ir %.2f none %.2f'
                  % (s, a0, sets['both'], sets['vis'], sets['ir'],
                     sets['neither'], share['e_both'], share['e_vis'],
                     share['e_ir'], share['e_nei']), file=sys.stderr)

            if s == args.viz:
                os.makedirs('results_viz/layers/viz', exist_ok=True)
                np.savez_compressed(
                    'results_viz/layers/viz/%s_%04d.npz' % (s, a0),
                    yv=yv, yi=yi, gv=gv, gi=gi, quad=(
                        V.astype(np.int8) * 2 + I.astype(np.int8)),
                    err=err, ref=ref)
            torch.cuda.empty_cache()

    if not rows:
        print('no pairs', file=sys.stderr)
        return
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    g = lambda k: 100 * np.mean([r[k] for r in rows])
    print('\n=== %d pairs, quantile %.2f' % (len(rows), args.q), file=sys.stderr)
    print('area %%      both %.1f   vis-only %.1f   ir-only %.1f   neither %.1f'
          % (g('both'), g('vis'), g('ir'), g('neither')), file=sys.stderr)
    print('error x     both %.2f   vis-only %.2f   ir-only %.2f   neither %.2f'
          % (np.mean([r['e_both'] for r in rows]),
             np.mean([r['e_vis'] for r in rows]),
             np.mean([r['e_ir'] for r in rows]),
             np.mean([r['e_nei'] for r in rows])), file=sys.stderr)
    tot = np.mean([r['e_both'] * r['both'] + r['e_vis'] * r['vis'] +
                   r['e_ir'] * r['ir'] + r['e_nei'] * r['neither']
                   for r in rows])
    ir_err = np.mean([r['e_ir'] * r['ir'] for r in rows])
    print('ir-only carries %.1f%% of the interpolation error'
          % (100 * ir_err / max(tot, 1e-9)), file=sys.stderr)


if __name__ == "__main__":
    main()
