"""Feeding CDDFuse / EMMA the pair "warp each anchor to tau, then average".

The construction is the one the figure uses and the one the user asked for:

    wv = 0.5*(warp(V0, -tau f01) + warp(V1, -(1-tau) f10))      visible at tau
    wi = same on the infrared pair, with the infrared's own flow
    out = fusor(wv, wi)     then oracle lsq, then score

Purpose of this script: show the *inputs* next to the *outputs*, so it is
visible whether the fusor is handed a pair that already disagrees about where
a structure sits, and what each fusor does with that disagreement.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_aligned_fuse.py
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy import ndimage as ndi

from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np
from models.gaussian_fusion import flow_warp
from baselines_m3svd import build

to_t = T.ToTensor()


def lsq_fit(y, g):
    """y -> a*y + b fitted on g (the oracle recalibration the table gives)."""
    a = np.stack([y.ravel(), np.ones(y.size)], 1)
    sol, *_ = np.linalg.lstsq(a, g.ravel().astype(np.float64), rcond=None)
    return np.clip(y * sol[0] + sol[1], 0, 1)


def psnr(a, b, msk=None):
    e = (a - b) ** 2
    if msk is not None:
        e = e[msk]
    return 10 * np.log10(1.0 / max(e.mean(), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--t', type=int, default=334)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--box', default='245,120,135,180')
    ap.add_argument('--qtop', type=float, default=0.30)
    ap.add_argument('--out', default='results_viz/paper/aligned_fuse.png')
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
        w0 = flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        w1 = flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j0 = flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j1 = flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        m.arm_flow_selfsup()
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        wrb = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    wv = y_np(0.5 * (w0 + w1))       # <-- the pair the fusors are handed
    wi = y_np(0.5 * (j0 + j1))
    mx = np.maximum(wv, wi)
    ours = y_np(out[0].permute(1, 2, 0).float().cpu().numpy())
    base = y_np(wrb)
    g = np.maximum(y_np(arr(dpath(args.scene, 'vis', args.t))),
                   y_np(arr(dpath(args.scene, 'ir', args.t))))

    fus = {}
    for n in ('cddfuse', 'emma', 'dcevo'):
        f = build(n, dev)
        fus[f.name] = lsq_fit(np.clip(f(wv, wi), 0, 1), g)

    # motion region, same definition as the figure (top qtop of the smoothed
    # |tau f01|), so these numbers are comparable with the printed ones
    mag = ndi.gaussian_filter(np.linalg.norm((0.5 * f01)[0].float().cpu().numpy(), axis=0), 4.0)
    msk = mag >= np.quantile(mag, 1.0 - args.qtop)

    pan = {'GT (target)': g, 'wv: vis warped avg': wv, 'wi: ir warped avg': wi,
           "max'Y'(wv,wi)": mx, 'baseline (_warp_base)': base}
    for k, v in fus.items():
        pan['%s + lsq' % k] = v
    pan['ours'] = ours

    def crop(a):
        return a[y0:y0 + h, x0:x0 + w]

    print('%-24s %8s %8s %8s %8s' % ('panel', 'PSNR', 'motion', 'SSIM~', 'lap'))
    print('-' * 62)
    for k, v in pan.items():
        c = crop(v)
        lap = 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
        # crude SSIM proxy: variance ratio + covariance over 8x8 blocks
        print('%-24s %8.3f %8.3f %8.4f %8.5f'
              % (k, psnr(v, g), psnr(v, g, msk),
                 np.corrcoef(v.ravel(), g.ravel())[0, 1] ** 2, lap.var()))

    # how far apart do the two modalities put the same edge?  brute-force the
    # shift that best correlates the gradient magnitudes of wv and wi in the crop
    def grad(a):
        return np.hypot(ndi.sobel(a, 0), ndi.sobel(a, 1))

    cwv, cwi = crop(grad(wv)), crop(grad(wi))
    best, bs = (0, 0), -2
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            b = cwi[y0 * 0 + max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            a = cwv[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            cc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
            if cc > bs:
                bs, best = cc, (dy, dx)
    print('\nvisible vs infrared warp: best gradient alignment shift (dy,dx) = %s, corr %.3f'
          % (best, bs))

    # double-edge test: high-pass response of each panel correlated with itself
    # shifted by that offset.  A ghost is a second copy at exactly this offset.
    def hi(a):
        return a - ndi.gaussian_filter(a, 1.2)

    print('\n%-24s %10s' % ('panel', 'ghost@shift'))
    for k, v in pan.items():
        c = hi(crop(v))
        dy, dx = best
        sh = c[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        o = c[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
        r = np.corrcoef(sh.ravel(), o.ravel())[0, 1]
        print('%-24s %10.3f' % (k, r))

    # ghost energy: a doubled stroke puts a ring at the frequency 1/offset.
    # Report the share of horizontal high-pass energy in the 0.10-0.30 cyc/px
    # band (offsets 1.7-5 px) and the peak frequency inside it.
    print('\n%-24s %10s %10s' % ('panel', 'band 0.1-0.3', 'peak cyc/px'))
    for k, v in pan.items():
        c = crop(v)
        hp = c - ndi.gaussian_filter(c, (0, 1.2))
        P = (np.abs(np.fft.rfft(hp, axis=1)) ** 2).mean(0)
        fr = np.fft.rfftfreq(c.shape[1])
        P = P / P.sum()
        band = (fr >= 0.10) & (fr <= 0.30)
        print('%-24s %10.3f %10.3f' % (k, P[band].sum(),
                                       fr[band][np.argmax(P[band])]))

    # ---------------------------------------------------------------- figure
    def disp(a, k):
        """Infrared panels get a display-only stretch, as in the paper figure."""
        if 'ir' in k:
            lo, hi = np.quantile(a, 0.01), np.quantile(a, 0.995)
            return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.85
        return a

    keys = ['GT (target)', 'wv: vis warped avg', 'wi: ir warped avg',
            "max'Y'(wv,wi)", 'baseline (_warp_base)', 'CDDFuse + lsq',
            'EMMA + lsq', 'ours']
    fig, axs = plt.subplots(2, 4, figsize=(11.6, 5.6))
    for j, k in enumerate(keys):
        ax = axs[j // 4, j % 4]
        ax.imshow(disp(crop(pan[k]), k), cmap='gray', vmin=0, vmax=1,
                  interpolation='lanczos')
        ax.set_title(k, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=260)
    print('\nwrote', args.out)


if __name__ == '__main__':
    main()
