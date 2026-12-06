"""P4 only, for Table 1: the pair our own baseline fuses.

    vis@t = 0.5*(warp(V0, -tau*f01) + warp(V1, -(1-tau)*f10))
    ir@t  = 0.5*(warp(I0, -tau*g01) + warp(I1, -(1-tau)*g10))

Each modality is carried to tau by its own frozen flow and averaged, exactly as
`_warp_base` does, so a single-image fusor is left with nothing to differ on but
its fusion rule.  Both the official output and the oracle-recalibrated one are
recorded, plus our model on the same pair, so the paired statistics can be
recomputed without another pass.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/probe_p4.py \
        --out results_viz/baselines/p4.csv
"""
import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from baselines_m3svd import build
from demo_fusion import load_model
from eval_tau import arr, maxy_y, metrics, path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()
D = 'data/M3SVD/test/visible_Enhance'


def lsq_fit(y, g):
    shp = np.shape(g)
    yv = np.asarray(y, np.float64).reshape(-1)
    gv = np.asarray(g, np.float64).reshape(-1)
    A = np.stack([yv, np.ones_like(yv)], 1)
    coef, *_ = np.linalg.lstsq(A, gv, rcond=None)
    return (A @ coef).reshape(shp)


def to3(y, dev):
    t = torch.from_numpy(np.ascontiguousarray(y))[None, None].float().to(dev)
    return t.repeat(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--out', default='results_viz/baselines/p5.csv')
    ap.add_argument('--order', default='model', choices=['rebuilt', 'model'])
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()
    bl = {n: build(n, dev) for n in args.methods.split(',') if n}
    clips = sorted(os.path.basename(p) for p in glob.glob(D + '/*'))
    rows = []

    for s in clips:
        n = len(glob.glob(os.path.join(D, s, '*.png')))
        room = n - args.gap - 1
        starts = [min(1 + int(round(k * room / args.pairs)), room) for k in range(args.pairs)]
        for a0 in sorted(set(starts)):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not os.path.exists(dpath(s, 'vis', a1)):
                continue
            tau = (tm - a0) / float(a1 - a0)
            t1 = torch.full((1,), tau, device=dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev)
            v0 = to_t(Image.open(dpath(s, 'vis', a0)).convert('RGB')).unsqueeze(0).to(dev)
            v1 = to_t(Image.open(dpath(s, 'vis', a1)).convert('RGB')).unsqueeze(0).to(dev)
            i0 = to_t(Image.open(dpath(s, 'ir', a0)).convert('RGB')).unsqueeze(0).to(dev)
            i1 = to_t(Image.open(dpath(s, 'ir', a1)).convert('RGB')).unsqueeze(0).to(dev)
            with torch.inference_mode():
                f01, f10 = m.rife(v0, v1, t1)
                g01, g10 = m.rife(i0, i1, t1)
                wa0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                wa1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                ia0 = y_np(flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                ia1 = y_np(flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                m.arm_flow_selfsup()
                _orig = m._maxy_fuse
                _cap = {}
                m._maxy_fuse = lambda v, i: (
                    _cap.setdefault('p', (v.detach().clone(), i.detach().clone())),
                    _orig(v, i))[1]
                pred = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                m._maxy_fuse = _orig
            pair = (0.5 * (wa0 + wa1), 0.5 * (ia0 + ia1))
            if args.order == 'model' and 'p' in _cap:
                # the pair the network itself fuses: the fusor and our own base
                # then see identical input, so only the fusion rule differs
                pair = (y_np(_cap['p'][0][0].permute(1, 2, 0).float().cpu().numpy()),
                        y_np(_cap['p'][1][0].permute(1, 2, 0).float().cpu().numpy()))
            proto = 'P5' if args.order == 'model' else 'P4'

            g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
            mag = (tt * f01).norm(dim=1)[0].cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))

            r = metrics(y_np(pred[0].permute(1, 2, 0).cpu().numpy()), g, msk)
            rows.append(dict(scene=s, a0=a0, method='ours', protocol=proto, **r))

            for name, fn in bl.items():
                y = np.clip(fn(*pair), 0, 1)
                rows.append(dict(scene=s, a0=a0, method=name, protocol=proto,
                                 **metrics(y, g, msk)))
                rows.append(dict(scene=s, a0=a0, method=name + '+lsq', protocol=proto,
                                 **metrics(np.clip(lsq_fit(y, g), 0, 1), g, msk)))
        print('%-10s done' % s, flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('saved', args.out, len(rows))

    keys = ['ours', 'cddfuse', 'cddfuse+lsq', 'emma', 'emma+lsq', 'dcevo', 'dcevo+lsq']
    agg = {}
    for r in rows:
        agg.setdefault(r['method'], []).append((r['psnr'], r['psnr_m'], r['ssim'], r['lap']))
    print('\n%-12s %8s %8s %8s %8s' % ('method', 'PSNR', 'motion', 'SSIM', 'lap'))
    for k in keys:
        if k in agg:
            a = np.array(agg[k])
            print('%-12s %8.3f %8.3f %8.4f %8.5f  (n=%d)'
                  % (k, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), len(a)))


if __name__ == '__main__':
    main()
