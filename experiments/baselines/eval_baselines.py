"""Put the published methods on the same rows as our model, under two protocols.

The question a reviewer asks is "why not RIFE + CDDFuse".  Answering it needs
two input conditions, because the methods and we do not consume the same
information:

  P1  real middle frame   (vis_tm, ir_tm) -> fused.  They get the frame that
      exists.  We cannot enter this group: at tau=0.5 we have no real middle
      frame, and our output there would be a generated one compared against a
      target built from a real one.  P1 is therefore an UPPER BOUND column --
      what the method reaches when the temporal problem is handed to it for
      free -- and its job is to size the gap we are paying for sub-frame
      synthesis.

  P2  anchors only        (vis_0, vis_1, ir_0, ir_1) -> fused.  Identical input
      to ours.  The baselines get RIFE for the visible side and the warped-and-
      averaged infrared pair for the infrared side, which is exactly the
      "interpolate then fuse" pipeline being questioned.  This is the only
      group where the comparison is fair, and it is the one to quote.

Everything is measured on luma against GT = max(Y_vis, Y_ir) at the true middle
frame, with the motion region taken as the top quartile of |flow|, i.e. the
eval_tau protocol unchanged.  That matters: a number produced here is only
comparable to 30.659 because it is computed by the same functions.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch

import eval_tau as E
from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, metrics,
                      D, GF)
from baselines_m3svd import build
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def lsq_fit(y, g):
    """Least-squares a,b for g ~ a*y + b, then clip.  Per image, using the GT --
    an oracle calibration, i.e. an upper bound on what post-processing can do
    for a method.  Reported separately, never folded into the official number."""
    yv = y.ravel().astype(np.float64)
    gv = g.ravel().astype(np.float64)
    A = np.stack([yv, np.ones_like(yv)], 1)
    (a, b), *_ = np.linalg.lstsq(A, gv, rcond=None)
    return np.clip(a * y + b, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--methods', default='cddfuse,emma')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/baselines/rows.csv')
    ap.add_argument('--lsq', action='store_true',
                    help='also score each baseline after an oracle linear '
                         'recalibration to the GT (upper bound on post-processing)')
    ap.add_argument('--skip-ours', action='store_true',
                    help='baselines only; ours is already 30.659 from eval_tau')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()
    bl = {n: build(n, dev) for n in
          [s for s in args.methods.split(',') if s]}

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows = []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted({min(1 + int(round(k * room / max(args.pairs, 1))),
                             n - args.gap - 1) for k in range(args.pairs)})
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            with torch.inference_mode():
                model.arm_flow_selfsup()
                pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                t1 = torch.full((1,), tau, device=dev)
                f01, f10, mk, im = model.rife(v0, v1, t1, return_mask=True,
                                              return_image=True)
                if01, if10, imk, iim = model.rife(i0, i1, t1, return_mask=True,
                                                  return_image=True)
                ia0 = np_img(flow_warp(i0, -tt * if01))
                ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
                mag = (tt * f01).norm(dim=1)[0].cpu().numpy()

            vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
            g = maxy_y(vis_gt, ir_gt)
            msk = mag >= float(np.quantile(mag, 0.75))

            # --- the two input conditions -------------------------------------
            cond = {
                # P1: the real middle frame, both modalities
                'P1': (y_np(vis_gt), y_np(ir_gt)),
                # P2: anchors only -- RIFE visible, warped-averaged infrared.
                # This is the row the earlier tables use, and it is what our own
                # model does to the infrared pair internally.
                'P2': (y_np(np_img(im)), y_np(0.5 * (ia0 + ia1))),
                # P2b: both sides get RIFE's full synthesis, each with its own
                # blend mask.  Stricter than P2 for them, and the answer to
                # "is your margin just a weaker infrared input".
                'P2b': (y_np(np_img(im)), y_np(np_img(iim))),
            }

            ref = {}
            ref['maxY(avg)'] = maxy(0.5 * (np_img(flow_warp(v0, -tt * f01)) +
                                           np_img(flow_warp(v1, -((1 - tt) * f10)))),
                                    0.5 * (ia0 + ia1))
            ref['maxY(rife)'] = maxy(np_img(im), 0.5 * (ia0 + ia1))
            if not args.skip_ours:
                ref['ours'] = np_img(pred)

            for k, img in ref.items():
                r = metrics(y_np(img), g, msk)
                rows.append(dict(scene=s, a0=a0, method=k, protocol='-', **r))

            for name, fn in bl.items():
                for proto, (vy, iy) in cond.items():
                    try:
                        y = fn(vy, iy)
                    except Exception as exc:                     # noqa: BLE001
                        print('  !! %s %s %s: %s' % (name, proto, s, exc))
                        continue
                    r = metrics(y, g, msk)
                    rows.append(dict(scene=s, a0=a0, method=name,
                                     protocol=proto, **r))
                    if args.lsq:
                        r = metrics(lsq_fit(y, g), g, msk)
                        rows.append(dict(scene=s, a0=a0, method=name + '+lsq',
                                         protocol=proto, **r))
        print('%-10s done' % s)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    keys = list(rows[0].keys())
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('\nsaved %s (%d rows)' % (args.out, len(rows)))

    # ---- summary -----------------------------------------------------------
    order = []
    for r in rows:
        k = (r['method'], r['protocol'])
        if k not in order:
            order.append(k)
    print('%-18s %8s %8s %9s %8s %6s' % ('method', 'PSNR', 'SSIM',
                                         'PSNR_mot', 'lap', 'n'))
    ref_avg = np.mean([r['psnr'] for r in rows if r['method'] == 'average']) \
        if any(r['method'] == 'average' for r in rows) else None
    for k in order:
        v = [r for r in rows if (r['method'], r['protocol']) == k]
        p = np.mean([x['psnr'] for x in v])
        print('%-18s %8.3f %8.4f %9.3f %8.5f %6d' % (
            '%s%s' % (k[0], '' if k[1] == '-' else ' [%s]' % k[1]),
            p, np.mean([x['ssim'] for x in v]),
            np.mean([x['psnr_m'] for x in v]),
            np.mean([x['lap'] for x in v]), len(v)))


if __name__ == '__main__':
    main()
