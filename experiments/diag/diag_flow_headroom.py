"""How much of the flow error can the residual head actually remove?

The claim under test: the residual stream is too weak, so whatever the anchor
flow gets wrong stays wrong.  Two numbers decide it.

  what it delivers   |flow_res| as it comes out of the trained head, in pixels,
                     next to |tau * f01| so the ratio is visible
  what is needed     shift the warped anchor by a small grid of offsets and keep
                     the best; the winning offset is a lower bound on the
                     displacement the flow got wrong, and its gain is an upper
                     bound on what any flow correction could win here

If needed >> delivered, the parameterisation is the problem, not the training.
If needed is small too, then the flow is nearly right and the error is
somewhere else -- which would contradict the premise and is worth knowing.

Global translation is a crude probe: real flow error is spatially varying, so
the offsets found here understate it.  That direction makes the conclusion
conservative, not flattering.
"""
import argparse
import glob
import os

import numpy as np
import torch

from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr,
                      metrics, D, GF)
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--clips', type=int, default=10)
    ap.add_argument('--radius', type=int, default=8)
    ap.add_argument('--step', type=int, default=2)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()

    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    rows = []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted({min(1 + int(round(k * room / args.pairs)), n - args.gap - 1)
                         for k in range(args.pairs)})
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            with torch.inference_mode():
                model.arm_flow_selfsup()
                model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                f01, f10, fres = model._flow_cache[0], model._flow_cache[1], model._flow_cache[2]
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                res0 = fres[:, 0:2].to(v0.dtype)
                # the infrared has to be in the comparison: the GT is
                # max(Yvis, Yir), so judging a visible-only warp against it
                # measures "no infrared", not "wrong displacement"
                if01, if10 = model.rife(i0, i1, torch.full((1,), tau, device=dev))
                wi = np_img(flow_warp(i0, -tt * if01))
                w0 = maxy(np_img(flow_warp(v0, -(tt * f01 + res0))), wi)
                w0_nr = maxy(np_img(flow_warp(v0, -(tt * f01))), wi)

            vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
            g = maxy_y(vis_gt, ir_gt)
            mag = (tt * f01).norm(dim=1)[0].cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))

            # delivered: residual magnitude vs the warp it is correcting
            r = res0.norm(dim=1)[0].cpu().numpy()
            d = (tt * f01).norm(dim=1)[0].cpu().numpy()

            # needed: best global offset on top of the corrected warp
            y0 = y_np(w0)
            base = psnr(y0, g)
            best = (base, 0, 0)
            for dy in range(-args.radius, args.radius + 1, args.step):
                for dx in range(-args.radius, args.radius + 1, args.step):
                    ysh = np.roll(np.roll(y0, dy, axis=0), dx, axis=1)
                    if dy > 0:
                        ysh[-dy:] = y0[-dy:]
                    if dy < 0:
                        ysh[:-dy] = y0[:-dy]
                    if dx > 0:
                        ysh[:, -dx:] = y0[:, -dx:]
                    if dx < 0:
                        ysh[:, :-dx] = y0[:, :-dx]
                    p = psnr(ysh, g)
                    if p > best[0]:
                        best = (p, dy, dx)
            # same probe before the residual is applied, for the gain attribution
            y0nr = y_np(w0_nr)
            base_nr = psnr(y0nr, g)

            rows.append(dict(scene=s, a0=a0,
                             res_med=float(np.median(r)),
                             res_p95=float(np.quantile(r, 0.95)),
                             res_max=float(r.max()),
                             disp_med=float(np.median(d)),
                             psnr_nores=base_nr,
                             psnr_res=base,
                             psnr_oracle=best[0],
                             off_mag=float(np.hypot(best[1], best[2])),
                             off_dy=best[1], off_dx=best[2]))

    import csv
    out = 'results_viz/baselines/flow_headroom.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def m(k):
        return np.mean([r[k] for r in rows])

    print('\n%d pairs from %d clips, gap=%d, tau=0.5' % (len(rows), len(scenes), args.gap))
    print('--- what the residual head delivers (pixels) ---')
    print('  |flow_res|   median %.3f   p95 %.3f   max %.3f' % (
        m('res_med'), m('res_p95'), m('res_max')))
    print('  |tau*f01|    median %.3f  (the warp it is asked to correct)' % m('disp_med'))
    print('--- what the warp still gets wrong ---')
    print('  PSNR without residual  %.3f' % m('psnr_nores'))
    print('  PSNR with residual     %.3f   (residual buys %+0.3f)' % (
        m('psnr_res'), m('psnr_res') - m('psnr_nores')))
    print('  PSNR best global shift %.3f   (another %+0.3f available)' % (
        m('psnr_oracle'), m('psnr_oracle') - m('psnr_res')))
    print('  winning shift: median |off| %.2f px, mean |dy| %.2f, mean |dx| %.2f' % (
        m('off_mag'), np.mean([abs(r['off_dy']) for r in rows]),
        np.mean([abs(r['off_dx']) for r in rows])))
    print('\nsaved', out)


if __name__ == '__main__':
    main()
