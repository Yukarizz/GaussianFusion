"""How much of the baseline gap is calibration rather than structure?

CDDFuse and EMMA min-max stretch their output before returning it, and the
stretch is fitted to the image, not to the target.  If that alone explains most
of their deficit, then "our method beats CDDFuse by 2 dB" is a statement about
post-processing and must not be written.

Three versions of the same network output, against the same GT:

  raw        no post-processing at all
  official   whatever their test script does (min-max stretch, or clip for DCEvo)
  lsq        y -> clip(a*y + b), with a,b fitted per image to the GT (oracle --
             this is an upper bound: nobody could tune it better)

The distance official -> lsq is what calibration costs them.  What survives lsq
is what their structure actually cannot do.
"""
import argparse
import glob
import os

import numpy as np
import torch

import eval_tau as E
from eval_tau import path, arr, tensor, y_np, np_img, maxy_y, psnr, lapvar, D
from baselines_m3svd import build
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def lsq_fit(y, g):
    """least-squares a,b for g ~ a*y + b, then clip. Per image, oracle."""
    yv = y.ravel().astype(np.float64)
    gv = g.ravel().astype(np.float64)
    A = np.stack([yv, np.ones_like(yv)], 1)
    coef, *_ = np.linalg.lstsq(A, gv, rcond=None)
    a, b = coef
    return np.clip(a * y + b, 0.0, 1.0), a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--clips', type=int, default=10)
    ap.add_argument('--protocol', default='P1')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model('save/run_tri_v2/best.pth',
                       'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
    model.arm_flow_selfsup()

    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    outs = {}
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        a0 = max(1, (n - args.gap) // 2)
        a1, tm = a0 + args.gap, a0 + args.gap // 2
        tau = (tm - a0) / float(a1 - a0)
        v0 = tensor(path(s, 'vis', a0), dev)
        i0 = tensor(path(s, 'ir', a0), dev)
        v1 = tensor(path(s, 'vis', a1), dev)
        i1 = tensor(path(s, 'ir', a1), dev)
        with torch.inference_mode():
            model.arm_flow_selfsup()
            pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            t1 = torch.full((1,), tau, device=dev)
            f01, f10, mk, im = model.rife(v0, v1, t1, return_mask=True,
                                          return_image=True)
            if01, if10 = model.rife(i0, i1, t1)
            ia0 = np_img(flow_warp(i0, -tt * if01))
            ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))

        vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
        g = maxy_y(vis_gt, ir_gt)
        if args.protocol == 'P1':
            vy, iy = y_np(vis_gt), y_np(ir_gt)
        else:
            vy, iy = y_np(np_img(im)), y_np(0.5 * (ia0 + ia1))

        res = {'ours': np_img(pred),
               'maxY(avg)': 0.5 * (np_img(flow_warp(v0, -tt * f01)) +
                                   np_img(flow_warp(v1, -((1 - tt) * f10))))}
        for name in [m for m in args.methods.split(',') if m]:
            try:
                raw = build(name, dev, stretch=False)(vy, iy)
                off = build(name, dev, stretch=True)(vy, iy)
                lsq, a, b = lsq_fit(off, g)
                outs.setdefault(name, []).append(
                    (psnr(off, g), psnr(raw, g), psnr(lsq, g), a, b))
                res[name] = off
            except Exception as exc:                             # noqa: BLE001
                print('  !! %s %s: %s' % (name, s, exc))
        for k, img in res.items():
            outs.setdefault(k, [])
            if k in ('ours', 'maxY(avg)'):
                outs[k].append((psnr(y_np(img), g),) * 3 + (1.0, 0.0))

    print('\nprotocol %s, %d clips, GT = maxY at the true middle frame'
          % (args.protocol, len(scenes)))
    print('%-16s %8s %8s %8s %7s %8s' % ('', 'official', 'raw', 'lsq', 'a', 'b'))
    for k, v in outs.items():
        arr_ = np.array(v)
        print('%-16s %8.3f %8.3f %8.3f %7.3f %8.3f' % (
            k, arr_[:, 0].mean(), arr_[:, 1].mean(), arr_[:, 2].mean(),
            arr_[:, 3].mean(), arr_[:, 4].mean()))
    print('\nofficial - lsq = what calibration costs them;'
          '\nlsq - ours    = what their structure cannot reach.')


if __name__ == '__main__':
    main()
