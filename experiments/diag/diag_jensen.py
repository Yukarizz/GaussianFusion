"""The Jensen gap of image-domain fusion, measured.

Claim under test.  Let a = Y_vis, b = Y_ir, d = a - b, and let the two
anchors be indexed 0 and N with stationary weights, tau = 1/2.

    F = max (convex, 1-Lipschitz)      T = linear interpolation
    T(F) = max(a_tau, b_tau)                  image-domain fusion
    F(T) = 1/2 max(a0,b0) + 1/2 max(aN,bN)    fusion-then-interpolate

    F(T) - T(F) = 1/2 [ |d0| + |dN| - |d0 + dN| ]  =  min(|d0|,|dN|) * 1[flip]

where flip means sign(d0) != sign(dN).  The identity is exact, not
asymptotic, and it says something specific: the information that image-domain
fusion destroys is not "the error", it is the set of pixels where the two
anchors pick DIFFERENT modalities -- and there the destroyed amount is the
smaller of the two disagreements.

Why this matters for the task.  The GT is max(Y_vis, Y_ir) at tau, i.e. T(F).
So the network is being asked to hit a target that is itself the product of
the non-commuting order.  F(T) is the other order: temporally continuous by
construction (it is a fixed average of two fixed fusions), but it lands
min(|d0|,|dN|) away from GT wherever the choice flips.  Measuring both orders
against GT prices the two halves of the trade-off separately.

Rows
  T(F)      maxY(avg), the official naive baseline
  F(T)      fusion first, then interpolate -- a baseline that has never been
            measured here, and the only one that is continuous in tau by
            construction
  |D|       the gap itself, plus a check that the closed form reproduces it
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

GF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, GF)
from models.gaussian_fusion import flow_warp              # noqa: E402
from demo_fusion import load_model                        # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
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


def y_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/jensen')
    ap.add_argument('--viz', type=int, default=1)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))
    os.makedirs(args.out, exist_ok=True)

    rows, acc = [], {'TF': [], 'FT': [], 'D': [], 'flip': [], 'err': []}
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for pi, a0 in enumerate(starts):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            t1 = torch.full((1,), tau, device=dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            with torch.inference_mode():
                f01v, f10v = model.rife(v0, v1, t1)
                f01i, f10i = model.rife(i0, i1, t1)
                mag = (tt * f01i).norm(dim=1)[0].cpu().numpy()
                a0w = flow_warp(y_t(v0), -tt * f01v)
                aNw = flow_warp(y_t(v1), -((1 - tt) * f10v))
                b0w = flow_warp(y_t(i0), -tt * f01i)
                bNw = flow_warp(y_t(i1), -((1 - tt) * f10i))
            a0w, aNw = a0w[0, 0].cpu().numpy(), aNw[0, 0].cpu().numpy()
            b0w, bNw = b0w[0, 0].cpu().numpy(), bNw[0, 0].cpu().numpy()

            w = tau
            TF = np.maximum((1 - w) * a0w + w * aNw, (1 - w) * b0w + w * bNw)
            FT = (1 - w) * np.maximum(a0w, b0w) + w * np.maximum(aNw, bNw)
            gap = FT - TF
            d0, dN = a0w - b0w, aNw - bNw
            flip = (np.sign(d0) != np.sign(dN)) & (np.abs(d0) > 1e-4) & (np.abs(dN) > 1e-4)
            # tau = 0.5 exactly, so the gap is HALF the smaller disagreement
            closed = np.where(flip, 0.5 * np.minimum(np.abs(d0), np.abs(dN)), 0.0)

            g = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))
            thr = float(np.quantile(mag, 0.75))
            mov = mag >= thr
            acc['TF'].append(psnr(TF, g))
            acc['FT'].append(psnr(FT, g))
            acc['D'].append(float(gap.mean()))
            acc['flip'].append(float(flip.mean()))
            acc.setdefault('Dm', []).append(float(gap[mov].mean()))
            acc.setdefault('Ds', []).append(float(gap[~mov].mean()))
            acc.setdefault('flipm', []).append(float(flip[mov].mean()))
            acc.setdefault('TFm', []).append(psnr(TF[mov], g[mov]))
            acc.setdefault('FTm', []).append(psnr(FT[mov], g[mov]))
            acc.setdefault('Dflip', []).append(
                float(gap[flip].mean()) if flip.sum() > 32 else np.nan)
            acc.setdefault('d0abs', []).append(float(np.abs(d0).mean()))
            acc['err'].append(float(np.abs(gap - closed).max()))
            rows.append(dict(scene=s, a0=a0, tau=tau,
                             psnr_TF=acc['TF'][-1], psnr_FT=acc['FT'][-1],
                             delta_mean=float(gap.mean()),
                             delta_max=float(gap.max()),
                             flip_frac=float(flip.mean()),
                             flip_frac_motion=acc['flipm'][-1],
                             delta_motion=acc['Dm'][-1],
                             delta_static=acc['Ds'][-1],
                             delta_in_flip=acc['Dflip'][-1],
                             psnr_TF_motion=acc['TFm'][-1],
                             psnr_FT_motion=acc['FTm'][-1],
                             closed_err=acc['err'][-1]))
            if pi < args.viz:
                draw(s, a0, args, TF, FT, gap, closed, flip, g, a0w - b0w, aNw - bNw)

    print('%-10s %8s %8s %9s %7s %9s' %
          ('', 'T(F) dB', 'F(T) dB', 'mean D', 'flip%', '|D-closed|'))
    print('%-10s %8.3f %8.3f %9.5f %6.2f %9.2e'
          % ('all', np.mean(acc['TF']), np.mean(acc['FT']),
             np.mean(acc['D']), 100 * np.mean(acc['flip']),
             max(acc['err'])))
    print()
    print('%-14s %10s %10s' % ('region', 'mean Delta', 'flip %'))
    print('%-14s %10.5f %9.2f' % ('static (q1-3)', np.mean(acc['Ds']),
                                  100 * (1 - np.mean(acc['flipm']) - 1e-9)))
    print('%-14s %10.5f %9.2f' % ('motion (q4)', np.mean(acc['Dm']),
                                  100 * np.mean(acc['flipm'])))
    print('%-14s %10.5f %9s' % ('inside flip', np.nanmean(acc['Dflip']), '-'))
    print()
    print('motion region only:  T(F) %.3f   F(T) %.3f   (F(T)-T(F) = %+.3f dB)'
          % (np.mean(acc['TFm']), np.mean(acc['FTm']),
             np.mean(acc['FTm']) - np.mean(acc['TFm'])))
    print('mean |d0| over the frame: %.4f  (scale of the cross-modal gap)'
          % np.mean(acc['d0abs']))
    if rows:
        with open(os.path.join(args.out, 'jensen.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print('-> %s/jensen.csv (%d pairs)' % (args.out, len(rows)))


def draw(s, a0, args, TF, FT, gap, closed, flip, g, d0, dN):
    fig, ax = plt.subplots(2, 4, figsize=(14.4, 7.2))
    panels = [
        ('T(F) = maxY(avg)', TF, 'gray', (0, 1)),
        ('F(T) = fuse then interp', FT, 'gray', (0, 1)),
        ('GT = maxY at tau', g, 'gray', (0, 1)),
        ('Delta = F(T)-T(F)', gap, 'inferno', (0, 0.25)),
    ]
    for c, (nm, img, cm, rg) in enumerate(panels):
        a = ax[0, c]
        a.imshow(img, cmap=cm, vmin=rg[0], vmax=rg[1], interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(nm, fontsize=9)
        if nm.startswith('T(F)') or nm.startswith('F(T)'):
            a.set_xlabel('PSNR %.2f dB' % psnr(img, g), fontsize=8)
        elif nm.startswith('Delta'):
            a.set_xlabel('mean %.5f  max %.4f' % (gap.mean(), gap.max()), fontsize=8)
        b = ax[1, c]
        if c < 3:
            b.imshow(np.abs(img - g) * 6.0, cmap='inferno', vmin=0, vmax=0.5,
                     interpolation='nearest')
            b.set_xlabel('|err| x6  mean %.4f' % np.abs(img - g).mean(), fontsize=8)
        else:
            b.imshow(np.where(flip, closed, 0), cmap='inferno', vmin=0, vmax=0.25,
                     interpolation='nearest')
            b.set_xlabel('closed form, flip %.1f%%' % (100 * flip.mean()), fontsize=8)
        b.set_xticks([]); b.set_yticks([])
    fig.suptitle('%s  a0=%d   Jensen gap of max-fusion under linear interpolation'
                 % (s, a0), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(args.out, '%s_%04d.png' % (s, a0))
    fig.savefig(p, dpi=118)
    plt.close(fig)
    print('   viz ->', p)


if __name__ == '__main__':
    main()
