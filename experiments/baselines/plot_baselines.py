"""Two figures, both read straight from the eval csv so the picture cannot drift
from the table.

fig1  the two protocols side by side.  Every method appears twice: P1 (given the
      real middle frame) and P2 (given only the anchors, like us).  Ours is a
      single vertical line, because our number does not change between the two
      -- we never had the real frame to begin with.  That line is the whole
      argument: in P2 everything else is far below it, and in P1 the best method
      crosses it, which is the price we pay for the missing instant.

fig2  the per-clip differences behind the P2 gap, so a mean cannot hide a
      lopsided distribution.
"""
import argparse
import csv
import collections

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = [('psnr', 'PSNR (dB)'), ('psnr_m', 'motion-region PSNR (dB)'),
           ('ssim', 'SSIM'), ('lap', 'sharpness lapvar')]
COL_P1 = '#8c8c8c'
COL_P2 = '#2b7bba'
COL_OURS = '#c0392b'


def load(path):
    rows = list(csv.DictReader(open(path)))
    return rows


def mean_of(rows, method, proto, m):
    v = [float(r[m]) for r in rows
         if r['method'] == method and r['protocol'] == proto]
    return (np.mean(v) if v else np.nan), len(v)


def fig1(rows, out):
    methods = [('cddfuse', 'CDDFuse\nCVPR23'),
               ('emma', 'EMMA\nCVPR24'),
               ('dcevo', 'DCEvo\nCVPR25')]
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.0))
    for ax, (m, label) in zip(axes, METRICS):
        pts = []
        for i, (name, _) in enumerate(methods):
            v1, n1 = mean_of(rows, name + '+lsq', 'P1', m)
            v2, n2 = mean_of(rows, name + '+lsq', 'P2', m)
            if n1 and n2:
                ax.plot([v2, v1], [i, i], color='#bbb', lw=1.4, zorder=1)
                ax.scatter([v1], [i], s=64, color=COL_P1, zorder=3)
                ax.scatter([v2], [i], s=64, color=COL_P2, zorder=3)
                ax.text(v1, i + 0.24, '%.3f' % v1, ha='center', fontsize=7.6,
                        color=COL_P1)
                ax.text(v2, i - 0.30, '%.3f' % v2, ha='center', fontsize=7.6,
                        color=COL_P2)
                pts += [v1, v2]
        ours, _ = mean_of(rows, 'ours', '-', m)
        floor, _ = mean_of(rows, 'maxY(avg)', '-', m)
        ax.axvline(ours, color=COL_OURS, lw=1.8, zorder=2)
        ax.axvline(floor, color='#444', ls=':', lw=1.2, zorder=2)
        pts += [ours, floor]
        lo, hi = min(pts), max(pts)
        pad = (hi - lo) * 0.22 or 0.01
        ax.set_xlim(lo - pad, hi + pad * 1.5)
        ax.set_ylim(-0.62, len(methods) - 0.28)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([l for _, l in methods], fontsize=8)
        ax.set_title(m, fontsize=11)
        ax.grid(axis='x', alpha=0.25, lw=0.6)
    ax = axes[-1]
    ax.text(1.03, 1.0, 'red line   ours %.4f\n         (identical in both '
            'conditions)\ndotted     maxY(avg) floor %.4f'
            % (mean_of(rows, 'ours', '-', 'psnr')[0],
               mean_of(rows, 'maxY(avg)', '-', 'psnr')[0]),
            transform=ax.transAxes, fontsize=7.8, va='top', ha='left')
    fig.suptitle('Two input conditions, one horizontal axis per metric.  '
                 'Grey = given the real middle frame, blue = given only the '
                 'anchors (our condition).', fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 0.97, 0.92])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('saved', out)


def fig2(rows, out):
    ours = {(r['scene'], r['a0']): float(r['psnr'])
            for r in rows if r['method'] == 'ours'}
    pairs = [('dcevo', 'P2', 'DCEvo [P2]'), ('dcevo+lsq', 'P2', 'DCEvo+lsq [P2]'),
             ('cddfuse+lsq', 'P2', 'CDDFuse+lsq [P2]'),
             ('emma+lsq', 'P2', 'EMMA+lsq [P2]'),
             ('dcevo+lsq', 'P1', 'DCEvo+lsq [P1]\n(real frame)')]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    rng = np.random.RandomState(0)
    for i, (name, proto, lab) in enumerate(pairs):
        other = {(r['scene'], r['a0']): float(r['psnr']) for r in rows
                 if r['method'] == name and r['protocol'] == proto}
        d = np.array([ours[k] - other[k] for k in ours if k in other])
        x = i + rng.uniform(-0.13, 0.13, len(d))
        ax.scatter(x, d, s=13, alpha=0.55,
                   color=COL_P2 if proto == 'P2' else COL_P1, edgecolors='none')
        se = d.std(ddof=1) / np.sqrt(len(d))
        ax.errorbar(i, d.mean(), yerr=se, fmt='D', ms=7, color=COL_OURS,
                    capsize=5, lw=2)
        ax.text(i, d.mean(), '  %+.2f  (%d/%d)' % (d.mean(), int((d > 0).sum()), len(d)),
                color=COL_OURS, fontsize=9, va='bottom',
                ha='left' if i < len(pairs) - 1 else 'right')
    ax.axhline(0, color='k', lw=1)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([p[2] for p in pairs], fontsize=9)
    ax.set_ylabel('PSNR difference, ours - theirs (dB)')
    ax.set_title('Per-clip differences.  Every point is one clip/anchor pair, '
                 'same tau, same GT.\nAbove zero means we are better on that clip.',
                 fontsize=11)
    ax.grid(axis='y', alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('saved', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results_viz/baselines/rows_lsq.csv')
    ap.add_argument('--dir', default='results_viz/baselines')
    args = ap.parse_args()
    rows = load(args.csv)
    fig1(rows, args.dir + '/fig1_protocols.png')
    fig2(rows, args.dir + '/fig2_paired.png')


if __name__ == '__main__':
    main()
