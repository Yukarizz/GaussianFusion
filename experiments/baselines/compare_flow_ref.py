"""RIFE-flow vs SpyNet-flow for the two single-image baselines, side by side.

Same frames, same masks, same fusion network; the only difference is which flow
carries the two anchors to tau.  Drawn at the enlarged-crop scale with each
panel's own motion PSNR, so the question "was the baseline handicapped by our
flow choice" is answered by pixels rather than by argument.
"""
import argparse
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLS = [('CDDFuse', 'rife'), ('CDDFuse', 'spynet'), ('EMMA', 'rife'), ('EMMA', 'spynet')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rife', default='results_viz/paper/lc_riferef.pkl')
    ap.add_argument('--spy', default='results_viz/paper/lc_spynet.pkl')
    ap.add_argument('--out', default='results_viz/paper/flow_ref_ab.png')
    args = ap.parse_args()

    A = {d['note']: d for d in pickle.load(open(args.rife, 'rb'))}
    B = {d['note']: d for d in pickle.load(open(args.spy, 'rb'))}
    notes = [n for n in A if n in B]

    fig, axes = plt.subplots(len(notes), len(COLS),
                             figsize=(2.35 * len(COLS), 2.05 * len(notes)))
    for i, n in enumerate(notes):
        a, b = A[n], B[n]
        y0, x0, h, w = a['box']
        for j, (m, src) in enumerate(COLS):
            d = a if src == 'rife' else b
            img = np.asarray(d['rgb'][m]).astype(np.float32)
            if img.max() > 1.5:
                img = img / 255.0
            ax = axes[i, j]
            ax.imshow(np.clip(img[y0:y0 + h, x0:x0 + w], 0, 1), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('%s · %s flow   %.2f' % (m, 'RIFE' if src == 'rife' else 'SpyNet',
                                                  d['pm'][m]), fontsize=7.4)
            if j == 0:
                ax.set_ylabel('%s\nt=%d' % (n, a['t']), fontsize=7.4)
    fig.suptitle('the same baselines carried to $\\tau$ by two different flow estimators '
                 '($\\times$3.6 crop, number = motion PSNR in dB)', fontsize=8.6)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)
    for n in notes:
        print('%-12s  ' % n + '  '.join(
            '%s-%s %.2f' % (m, s, (A[n] if s == 'rife' else B[n])['pm'][m]) for m, s in COLS))


if __name__ == '__main__':
    main()
