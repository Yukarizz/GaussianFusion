"""Slit scan: read motion off a narrow vertical window, unrolled in time.

The blended columns failed visually because averaging nine instants of a moving
object is a ghost -- the very artefact the paper argues against.  This instead
keeps every instant intact and lets the *layout* carry the motion: take one
fixed narrow vertical window of the frame, cut the same window out of the frame
at each tau, and lay the cuts side by side left to right.

Each tile is then a short exposure of that window, and the row of tiles is the
window's history: for a rolling wheel, the spokes and the ground under it shift
a little from tile to tile, and the shift is the displacement the model actually
synthesised.  Nothing is averaged, so nothing is blurred by the figure itself.

Writes candidates at two tile counts plus the same scan built from the real
intermediate frames, for eyeballing before the column is added to the figure.
"""
import argparse
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image

import sys
import os
sys.path.insert(0, '.')
from eval_tau import path as dpath

to_t = T.ToTensor()
SCENE = {'bus': '1230_1154', 'smoke': '0118_1803', 'night crowd': '0115_1834'}


def strip_scan(F, y0, xc, h, sw):
    """F: [K,H,W,3] frames; vertical window rows y0..y0+h, column window sw wide
    centred on xc (the centre of the boxed region, so the tile contains the
    object crossing it rather than empty margin).  Tiles are laid left to right
    with a one-pixel light separator, so the row reads as K snapshots, not as
    one continuous image.
    """
    H, W = F.shape[1:3]
    xs = int(np.clip(xc - sw // 2, 0, W - sw))
    tiles = [F[k][y0:y0 + h, xs:xs + sw] for k in range(F.shape[0])]
    out = np.concatenate([np.pad(t, ((0, 0), (0, 1), (0, 0)), constant_values=1.0)
                          for t in tiles[:-1]] + [tiles[-1]], axis=1)
    return out, xs


def gt_frames(scene, t, dev='cpu'):
    """The real frames the model was never given: t-4 .. t+4."""
    fr = []
    for i in range(t - 4, t + 5):
        p = dpath(scene, 'vis', i)
        a = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
        fr.append(a)
    return np.stack(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', default='results_viz/paper/blend_tau.pkl')
    ap.add_argument('--cache', default='results_viz/paper/lc_final.pkl')
    ap.add_argument('--xfrac', type=float, default=0.5,
                    help='where inside the frame the window sits, 0..1')
    ap.add_argument('--out', default='results_viz/paper/strip_candidates.png')
    args = ap.parse_args()

    res = pickle.load(open(args.pkl, 'rb'))
    rows = pickle.load(open(args.cache, 'rb'))
    sets = [('9 tiles x 20 px', 9, 20), ('6 tiles x 30 px', 6, 30),
            ('13 tiles x 14 px', 13, 14)]
    fig, axes = plt.subplots(2 * len(rows), len(sets) + 1,
                             figsize=(2.9 * (len(sets) + 1), 1.75 * 2 * len(rows)))
    for i, d in enumerate(rows):
        F = res[d['note']]['frames']                 # 9 taus, 0.1..0.9
        y0, x0, h, w = d['box']
        G = gt_frames(SCENE[d['note']], d['t'])
        for j, (nm, K, sw) in enumerate(sets):
            idx = np.linspace(0, len(F) - 1, K).round().astype(int)
            sub = F[idx]
            img, xs = strip_scan(sub, y0, x0 + w // 2, h, sw)
            for r in (0, 1):
                ax = axes[2 * i + r, j]
                ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0 and r == 0:
                    ax.set_title(nm, fontsize=8)
                if j == 0 and r == 0:
                    ax.set_ylabel('%s  t=%d' % (d['note'], d['t']), fontsize=7.5)
        # reference scan built from the real frames (tau = 0, .125 .. 1)
        img, xs = strip_scan(G, y0, x0 + w // 2, h, 20)
        for r in (0, 1):
            ax = axes[2 * i + r, len(sets)]
            ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0 and r == 0:
                ax.set_title('real frames (9)', fontsize=8)
    fig.suptitle('slit scan of one narrow vertical window, unrolled left to right '
                 '(top row: model, bottom row: the same scan from real frames)',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(args.out, dpi=170)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
