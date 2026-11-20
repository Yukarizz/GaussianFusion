"""Is the residual stream wrong, or just too small?

Take the trained residual, scale it by k, apply it to the anchor warp, and look
at what happens to the fused luma.  Three outcomes, three different fixes:

  k>1 helps        the direction is right and the magnitude is capped --
                   the parameterisation is the bottleneck
  flat in k        the residual carries no usable direction at all --
                   another saturating head will not help, the flow has to come
                   from somewhere else
  k>1 hurts        it is fitting noise, and the cap is protecting us

Reported on the motion region (top quartile of |flow|) because that is where the
displacement is large enough to matter: the median |tau*f01| over the whole
frame is 0.35 px, the p95 is 7.45 px, and the two populations need opposite
treatment.
"""
import argparse
import glob
import os

import numpy as np
import torch

from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr, D)
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--clips', type=int, default=12)
    ap.add_argument('--ks', default='0,0.5,1,2,4,8')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()
    ks = [float(x) for x in args.ks.split(',')]

    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    acc = {k: [] for k in ks}
    acc_m = {k: [] for k in ks}
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        a0 = max(1, (n - args.gap) // 2)
        a1, tm = a0 + args.gap, a0 + args.gap // 2
        tau = (tm - a0) / float(a1 - a0)
        v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
        i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
        with torch.inference_mode():
            model.arm_flow_selfsup()
            model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                              model._flow_cache[2])
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            if01, if10 = model.rife(i0, i1, torch.full((1,), tau, device=dev))
            wi = np_img(flow_warp(i0, -tt * if01))
            mag = (tt * f01).norm(dim=1)[0].cpu().numpy()
            res0 = fres[:, 0:2].to(v0.dtype)
            warps = {}
            for k in ks:
                warps[k] = maxy(np_img(flow_warp(v0, -(tt * f01 + k * res0))), wi)

        vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
        g = maxy_y(vis_gt, ir_gt)
        msk = mag >= float(np.quantile(mag, 0.75))
        big = mag >= float(np.quantile(mag, 0.95))
        for k in ks:
            y = y_np(warps[k])
            acc[k].append(psnr(y, g))
            acc_m[k].append(psnr(y[msk], g[msk]))
            acc.setdefault('big', []).append(0) if k == ks[0] else None

    print('\n%d clips, gap=%d, tau=0.5, fused luma vs GT=maxY' % (len(scenes), args.gap))
    print('%6s %10s %12s' % ('k', 'full', 'motion region'))
    for k in ks:
        print('%6.1f %10.3f %12.3f' % (k, np.mean(acc[k]), np.mean(acc_m[k])))
    print('\nfull-frame best k: %.1f (%+.3f dB vs k=1)'
          % (max(ks, key=lambda k: np.mean(acc[k])),
             max(np.mean(acc[k]) for k in ks) - np.mean(acc[1.0])))
    print('motion   best k: %.1f (%+.3f dB vs k=1)'
          % (max(ks, key=lambda k: np.mean(acc_m[k])),
             max(np.mean(acc_m[k]) for k in ks) - np.mean(acc_m[1.0])))


if __name__ == '__main__':
    main()
