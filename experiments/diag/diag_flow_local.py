"""Where the flow is wrong, block by block.

A global shift of the warped frame buys nothing (measured: +0.000 dB), which
rules out a systematic offset but says nothing about errors that vary across the
image.  So each block of the warped frame is matched back into the ground-truth
frame within a small window; the winning offset is how far that block still has
to move, i.e. how wrong the flow was there.

Reported next to |flow_res|, the correction the trained residual head actually
produces.  If the blocks need more than the head delivers, the head is the
bottleneck; if they need about the same, it is not.

Blocks whose best match is barely better than not moving are dropped -- those
are occlusions and new content, where no displacement is right and a warped
block matches nothing.
"""
import argparse
import glob
import os

import numpy as np
import torch

from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr,
                      D)
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

try:
    import cv2
except ImportError:
    cv2 = None


def block_offsets(warped, gt, block=64, stride=32, rad=4, min_gain=0.15):
    H, W = gt.shape
    src = np.ascontiguousarray(warped.astype(np.float32))
    ref = np.ascontiguousarray(gt.astype(np.float32))
    out = []
    for y in range(0, H - block + 1, stride):
        for x in range(0, W - block + 1, stride):
            tpl = src[y:y + block, x:x + block]
            y0, y1 = max(0, y - rad), min(H, y + block + rad)
            x0, x1 = max(0, x - rad), min(W, x + block + rad)
            roi = ref[y0:y1, x0:x1]
            if roi.shape[0] < block or roi.shape[1] < block:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_SQDIFF)
            mn, _, mnloc, _ = cv2.minMaxLoc(res)
            zero = float(((tpl - ref[y:y + block, x:x + block]) ** 2).mean())
            best = mn / (block * block)
            if zero - best < min_gain * max(zero, 1e-9):
                continue                     # occlusion / nothing matches
            dy = y0 + mnloc[1] - y
            dx = x0 + mnloc[0] - x
            out.append((dy, dx, zero, best))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--clips', type=int, default=30)
    args = ap.parse_args()
    assert cv2 is not None, 'opencv is required'

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()

    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    allres = []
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
            f01, f10, fres = model._flow_cache[0], model._flow_cache[1], model._flow_cache[2]
            res0 = fres[:, 0:2].to(v0.dtype)
            disp = (tt * f01)[0].cpu().numpy()
            resm = res0[0].cpu().numpy()
            warped = np_img(flow_warp(v0, -(tt * f01 + res0)))

        vis_gt = arr(path(s, 'vis', tm))
        offs = block_offsets(y_np(warped), y_np(vis_gt))
        if not offs:
            continue
        mags = np.array([np.hypot(o[0], o[1]) for o in offs])
        dmag = np.hypot(disp[0], disp[1])
        rmag = np.hypot(resm[0], resm[1])
        allres.append(dict(scene=s, n_blocks=len(offs),
                           off_med=float(np.median(mags)),
                           off_p90=float(np.quantile(mags, 0.90)),
                           off_frac_gt1=float((mags >= 1).mean()),
                           off_frac_gt2=float((mags >= 2).mean()),
                           disp_med=float(np.median(dmag)),
                           res_med=float(np.median(rmag)),
                           res_p90=float(np.quantile(rmag, 0.90))))

    import csv
    out = 'results_viz/baselines/flow_local.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allres[0].keys()))
        w.writeheader()
        w.writerows(allres)

    def m(k):
        return np.mean([r[k] for r in allres])

    print('\n%d clips, block 64, search radius 4 px, tau=0.5' % len(allres))
    print('--- how far a block still has to move (flow error, px) ---')
    print('  median %.2f   p90 %.2f' % (m('off_med'), m('off_p90')))
    print('  fraction of blocks needing >=1 px: %.1f%%' % (100 * m('off_frac_gt1')))
    print('  fraction of blocks needing >=2 px: %.1f%%' % (100 * m('off_frac_gt2')))
    print('--- what the flows themselves provide (px) ---')
    print('  |tau*f01|      median %.2f' % m('disp_med'))
    print('  |flow_res|     median %.2f   p90 %.2f' % (m('res_med'), m('res_p90')))
    print('\nsaved', out)


if __name__ == '__main__':
    main()
