"""Does the medium obey the geometry?  And in which algebra does it evolve?

This is the one prediction of the semigroup argument that can be tested
without any factorisation, any training or any airlight inversion, because it
only concerns the SPATIAL and TEMPORAL behaviour of the transmission field t.

The argument:
  object layer   phi_tau is a group    -> invertible -> a flow may carry it
  medium layer   t = exp(-od), od additive along a path, dissipation
                 irreversible          -> od is the additive quantity

Two consequences, each a separate row below:

  P2a  carrying t with the object's flow must not help, because t is not
       attached to the surface.  Row "static" (no warp) vs "warp".
  P3   if od is additive, t must be interpolated in the log domain:
       t^(1-tau) * tN^tau, not (1-tau) t0 + tau tN.  Row "warp+lin"
       vs "warp+log", against the REAL transmission of the middle frame.

t is estimated with the dark channel prior.  Its absolute scale depends on
the airlight A, so one A is shared by all three frames of a pair -- the test
is about the SHAPE of t and its evolution, not its level, and a per-frame A
would inject exactly the kind of scale drift that would fake a result.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import minimum_filter, uniform_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

GF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, GF)
from models.gaussian_fusion import flow_warp              # noqa: E402
from demo_fusion import load_model                        # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()
EPS = 1e-3


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def y_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def dark(y, win=15, smooth=7):
    return uniform_filter(minimum_filter(y, size=win), size=smooth)


def airlight_from_dc(dc, y, frac=0.001):
    thr = np.quantile(dc, 1.0 - frac)
    sel = dc >= thr
    return float(np.quantile(y[sel], 0.9)) if sel.sum() >= 32 else float(y.max())


def trans_from_dc(dc, A, omega=0.95):
    return np.clip(1.0 - omega * dc / max(A, EPS), 0.02, 1.0)


def l1(a, b, m=None):
    d = np.abs(a - b)
    return float(d[m].mean() if m is not None and m.sum() > 64 else d.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/odt')
    ap.add_argument('--viz', type=int, default=1)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))
    os.makedirs(args.out, exist_ok=True)

    rows = []
    K = ['static', 'warp', 'warplog']
    acc = {k: [] for k in K}
    acc_m = {k: [] for k in K}      # restricted to the low-transmission region

    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for pi, a0 in enumerate(starts):
            a1, tm_i = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm_i))):
                continue
            tau = (tm_i - a0) / float(a1 - a0)
            Yv0 = y_np(arr(path(s, 'vis', a0)))
            Yv1 = y_np(arr(path(s, 'vis', a1)))
            Yvm = y_np(arr(path(s, 'vis', tm_i)))
            dc0, dcN, dcm = dark(Yv0), dark(Yv1), dark(Yvm)
            # one airlight per pair, from the darkest anchor pairs (smoke-free
            # pixels are the same physical objects in all three frames)
            A = airlight_from_dc(np.concatenate([dc0.ravel(), dcN.ravel()]),
                                 np.concatenate([Yv0.ravel(), Yv1.ravel()]))
            t0 = trans_from_dc(dc0, A)
            tN = trans_from_dc(dcN, A)
            tm = trans_from_dc(dcm, A)

            i0 = tensor(path(s, 'ir', a0), dev)
            i1 = tensor(path(s, 'ir', a1), dev)
            t1 = torch.full((1,), tau, device=dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=i0.dtype)
            with torch.inference_mode():
                f01, f10 = model.rife(i0, i1, t1)
                t0w = flow_warp(torch.from_numpy(t0.astype(np.float32))[None, None].to(dev),
                                -tt * f01)[0, 0].cpu().numpy()
                tNw = flow_warp(torch.from_numpy(tN.astype(np.float32))[None, None].to(dev),
                                -((1 - tt) * f10))[0, 0].cpu().numpy()

            w = tau
            pred = dict()
            pred['static'] = (1 - w) * t0 + w * tN                 # not carried
            pred['warp'] = (1 - w) * t0w + w * tNw                 # carried, linear
            pred['warplog'] = np.exp((1 - w) * np.log(t0w + EPS) +
                                     w * np.log(tNw + EPS))         # carried, log

            # the region where the claim is supposed to matter: thick medium
            msk = (t0 <= np.quantile(t0, 0.25)) | (tN <= np.quantile(tN, 0.25))
            rec = dict(scene=s, a0=a0, tau=tau, A=A,
                       t_med_a=float(np.median(t0)), t_med_n=float(np.median(tN)),
                       t_med_mid=float(np.median(tm)))
            for k in K:
                e = l1(pred[k], tm)
                em = l1(pred[k], tm, msk)
                acc[k].append(e)
                acc_m[k].append(em)
                rec[k] = e
                rec[k + '_m'] = em
            rows.append(rec)

            if pi < args.viz:
                draw(s, a0, args, t0, tN, tm, pred, msk)

    print('prediction of t at tau vs the REAL t of the middle frame (L1)')
    print('%-12s %9s %9s' % ('row', 'whole', 'thick'))
    for k in ['static', 'warp', 'warplog']:
        print('%-12s %9.4f %9.4f' % (k, np.mean(acc[k]), np.mean(acc_m[k])))
    print()
    print('P2a  warp - static   = %+.4f  (positive => the flow HURTS t)'
          % (np.mean(acc['warp']) - np.mean(acc['static'])))
    print('P3   warp_log - warp = %+.4f  (negative => od is the additive one)'
          % (np.mean(acc['warplog']) - np.mean(acc['warp'])))
    print('     ... in the thick region: %+.4f'
          % (np.mean(acc_m['warplog']) - np.mean(acc_m['warp'])))
    if rows:
        import csv
        with open(os.path.join(args.out, 'odt.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print('-> %s/odt.csv (%d pairs)' % (args.out, len(rows)))


def draw(s, a0, args, t0, tN, tm, pred, msk):
    fig, ax = plt.subplots(2, 4, figsize=(15.0, 7.2))
    top = [('t(anchor 0)', t0), ('t(anchor N)', tN), ('t(mid, REAL)', tm),
           ('region', msk.astype(np.float32))]
    for c, (nm, img) in enumerate(top):
        a = ax[0, c]
        a.imshow(img, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(nm, fontsize=9)
        if c < 3:
            a.set_xlabel('median %.3f' % np.median(img), fontsize=8)
    bot = [('static', pred['static'], 'viridis'), ('warp+lin', pred['warp'], 'viridis'),
           ('warp+log', pred['warplog'], 'viridis'),
           ('|lin-log|', np.abs(pred['warp'] - pred['warplog']), 'inferno')]
    for c, (nm, img, cm) in enumerate(bot):
        a = ax[1, c]
        a.imshow(img, cmap=cm, vmin=0, vmax=1 if cm == 'viridis' else 0.3,
                 interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(nm, fontsize=9)
        if cm == 'viridis':
            a.set_xlabel('L1 vs real %.4f' % l1(img, tm), fontsize=8)
        else:
            a.set_xlabel('mean %.4f' % img.mean(), fontsize=8)
    fig.suptitle('%s  a0=%d   transmission at tau under three transport rules'
                 % (s, a0), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(args.out, '%s_%04d.png' % (s, a0))
    fig.savefig(p, dpi=118)
    plt.close(fig)


if __name__ == '__main__':
    main()
