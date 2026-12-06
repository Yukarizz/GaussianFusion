"""The slit scan as its own compact figure: three scenes, model on top, the real
intermediate frames underneath.

Why it is not a column of the main figure: a 20 px slit unrolled nine times gives
a ~1.4:1 image, and inside a nine-column figure each tile lands at ~2 mm, where
nothing is legible.  At a third of a text width per scene each tile is ~6 mm,
which is where the wheel's shift from tile to tile actually reads.

Nothing is averaged anywhere: every tile is one instant, so the figure adds no
blur of its own.  The bottom row is the same construction from the REAL frames
the model was never given (t-4 .. t+4), which is the check that matters: our
synthesised roll has to have the same number of turns, in the same direction, as
the real one.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '.')
from eval_tau import path as dpath

to_t = T.ToTensor()
SCENE = {'bus': '1230_1154', 'smoke': '0118_1803', 'night crowd': '0115_1834'}
SW = 20


def best_x(F, y0, h, x0, w):
    Y = np.stack([0.299 * F[k][..., 0] + 0.587 * F[k][..., 1] + 0.114 * F[k][..., 2]
                  for k in range(F.shape[0])])
    sd = Y[:, y0:y0 + h, :].std(0).mean(0)
    lo, hi = int(x0 + 0.15 * w), int(x0 + 0.85 * w)
    return int(np.clip(lo + np.argmax(sd[lo:hi]), 0, F.shape[2] - 1))


def cut(F, y0, xs, h, sw=SW, gap=1.0):
    tiles = [F[k][y0:y0 + h, xs:xs + sw] for k in range(F.shape[0])]
    out = []
    for i, t in enumerate(tiles):
        out.append(t)
        if i < len(tiles) - 1:
            out.append(np.full((h, 2, 3), gap, dtype=np.float32))
    return np.concatenate(out, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', default='results_viz/paper/blend_tau.pkl')
    ap.add_argument('--cache', default='results_viz/paper/lc_final.pkl')
    ap.add_argument('--out', default='results_viz/paper/fig_slit.png')
    args = ap.parse_args()

    res = __import__('pickle').load(open(args.pkl, 'rb'))
    rows = __import__('pickle').load(open(args.cache, 'rb'))
    fig, axes = plt.subplots(2, len(rows), figsize=(2.30 * len(rows), 3.55))
    for j, d in enumerate(rows):
        F = res[d['note']]['frames']
        y0, x0, h, w = d['box']
        xs = best_x(F, y0, h, x0, w)
        sc = cut(F, y0, xs, h)

        G = []
        for i in range(d['t'] - 4, d['t'] + 5):
            G.append(np.asarray(Image.open(dpath(SCENE[d['note']], 'vis', i))
                                .convert('RGB'), dtype=np.float32) / 255.0)
        gc = cut(np.stack(G), y0, xs, h)

        for r, (img, lab) in enumerate(((sc, 'ours, $\\tau$ = 0.1 $\\to$ 0.9'),
                                        (gc, 'real frames, $t-4 \\to t+4$'))):
            ax = axes[r, j]
            ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title('%s   t=%d' % (d['note'], d['t']), fontsize=8.2)
            ax.set_xlabel(lab, fontsize=6.6, labelpad=2)
            for sp in ax.spines.values():
                sp.set_edgecolor('#999999'); sp.set_linewidth(0.4)
    fig.suptitle('one 20 px slit, nine instants laid side by side', fontsize=8.6, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
