"""Render candidate blendings of the stored tau sweep, so the choice is made by
looking rather than by argument.

Reads results_viz/paper/blend_tau.pkl (frames for tau = 0.1..0.9 on one anchor
pair, three scenes) and writes a contact sheet with the candidates:

  mean   equal-weight average (long exposure)
  max    per-pixel maximum (motion envelope)
  cyc    time coded with a cyclic ramp (hue = tau), averaged: static content
         goes neutral because a full hue cycle sums to grey, a moving edge keeps
         a colour fringe whose hue is its time and whose order is the direction
  mix    0.6 * long exposure + 0.4 * cyc, so the scene stays recognisable and
         the motion still carries colour
"""
import argparse
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb


def luma(f):
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def cyc(F):
    K = F.shape[0]
    cols = np.stack([hsv_to_rgb((k / max(K - 1, 1), 1.0, 1.0)) for k in range(K)])
    Y = np.stack([luma(f) for f in F])
    num = np.tensordot(cols, Y, axes=(0, 0))          # [H,W,3]
    den = Y.sum(0) + 1e-6
    hue = num / den[..., None]
    yb = Y.mean(0)
    out = 0.60 * F.mean(0) + 0.40 * np.clip(hue, 0, 1) * (yb / max(yb.mean(), 1e-6))[..., None]
    return np.clip(out, 0, 1), np.clip(hue, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', default='results_viz/paper/blend_tau.pkl')
    ap.add_argument('--cache', default='results_viz/paper/lc_final.pkl')
    ap.add_argument('--out', default='results_viz/paper/blend_variants.png')
    args = ap.parse_args()

    res = pickle.load(open(args.pkl, 'rb'))
    rows = pickle.load(open(args.cache, 'rb'))
    names = ['ours (tau=.5)', 'mean', 'max', 'cyc', 'mix']
    fig, axes = plt.subplots(2 * len(rows), len(names),
                             figsize=(2.7 * len(names), 2.1 * 2 * len(rows)))
    for i, d in enumerate(rows):
        y0, x0, h, w = d['box']
        F = res[d['note']]['frames']
        cyc_img, hue = cyc(F)
        imgs = dict(zip(names, [
            d['rgb']['ours'], F.mean(0), F.max(0), cyc_img,
            np.clip(0.65 * F.mean(0) + 0.35 * cyc_img, 0, 1)]))
        for j, nm in enumerate(names):
            img = np.asarray(imgs[nm]).astype(np.float32)
            if img.max() > 1.5:
                img = img / 255.0
            for r, crop in ((0, False), (1, True)):
                ax = axes[2 * i + r, j]
                ax.imshow(np.clip(img if not crop else img[y0:y0 + h, x0:x0 + w], 0, 1),
                          interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0 and r == 0:
                    ax.set_title(nm, fontsize=8.5)
                if j == 0 and r == 0:
                    ax.set_ylabel('%s\nt=%d' % (d['note'], d['t']), fontsize=8)
    fig.suptitle('candidate blendings of the same tau sweep (top: full frame, bottom: boxed window)',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(args.out, dpi=170)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
