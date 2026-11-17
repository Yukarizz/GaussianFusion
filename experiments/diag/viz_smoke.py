"""Visual proof that the low-transmission region is smoke, not a flat dark patch.

Per row: visible / transmission t / high-freq of visible / high-freq of infrared /
mask drawn on the visible frame.  Columns 3 and 4 share ONE colour scale, so the
difference between them is the whole argument: if visible contrast collapses while
infrared keeps its contrast on the same pixels, the region is a scattering medium,
not a featureless surface.
"""
import os
import glob
import numpy as np
from scipy.ndimage import minimum_filter, laplace, uniform_filter
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = '/home/athena/code/GaussianFusion/data/M3SVD/test'
OUT = '/home/athena/code/GaussianFusion/results_viz/smoke'
EPS = 1e-6
TOPN = 5


def load(p):
    return np.asarray(Image.open(p).convert('RGB')).astype(np.float32) / 255.


def y(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def pick_frame(fs):
    """The frame with the lowest p10 transmission, i.e. the most obscured one."""
    cand = np.linspace(3, len(fs) - 4, 9).astype(int)
    best, best_t = None, 1e9
    for i in cand:
        v = load(fs[i])
        t = 1.0 - 0.95 * minimum_filter(v.min(axis=2), size=15)
        p = np.percentile(t, 10)
        if p < best_t:
            best, best_t = i, p
    return best


def main(scenes):
    fig, axes = plt.subplots(len(scenes), 5, figsize=(22, 2.9 * len(scenes)),
                             facecolor='#0f1115')
    if len(scenes) == 1:
        axes = axes[None, :]
    for r, s in enumerate(scenes):
        fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        i = pick_frame(fs)
        v = load(fs[i])
        ir = load(fs[i].replace('visible_Enhance', 'infrared_Enhance'))
        t = 1.0 - 0.95 * minimum_filter(v.min(axis=2), size=15)
        hv = uniform_filter(np.abs(laplace(y(v))), 5)
        hi = uniform_filter(np.abs(laplace(y(ir))), 5)
        m = t <= np.percentile(t, 20)
        m = uniform_filter(m.astype(np.float32), 9) > 0.5
        nm = ~m
        vr = (hv[m].mean() + EPS) / (hv[nm].mean() + EPS)
        irr = (hi[m].mean() + EPS) / (hi[nm].mean() + EPS)
        rl = hv[m].mean() / (hv[m].mean() + hi[m].mean() + EPS)
        rh = hv[nm].mean() / (hv[nm].mean() + hi[nm].mean() + EPS)
        g = np.percentile(np.concatenate([hv.ravel(), hi.ravel()]), 99) + EPS

        ax = axes[r, 0]
        ax.imshow(v)
        ax.set_title('visible  frame %d/%d' % (i + 1, len(fs)),
                     color='#e8eaed', fontsize=9, pad=4)
        ax.contour(m, levels=[0.5], colors='#35e08a', linewidths=0.9)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[r, 1]
        im = ax.imshow(t, cmap='turbo', vmin=0, vmax=1)
        ax.set_title('transmission t  (prior: t<%.2f is the mask)' %
                     np.percentile(t, 20), color='#e8eaed', fontsize=9, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.01).ax.tick_params(
            colors='#9aa0a8', labelsize=7)

        ax = axes[r, 2]
        ax.imshow(np.clip(hv / g, 0, 1), cmap='gray', vmin=0, vmax=1)
        ax.set_title('hf visible   | in/out = %.3f' % vr,
                     color='#ff9d7a', fontsize=9, pad=4)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[r, 3]
        ax.imshow(np.clip(hi / g, 0, 1), cmap='gray', vmin=0, vmax=1)
        ax.set_title('hf infrared   | in/out = %.3f' % irr,
                     color='#7fd8ff', fontsize=9, pad=4)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[r, 4]
        ov = v.copy()
        ov[m] = 0.55 * ov[m] + 0.45 * np.array([0.05, 0.9, 0.55])
        ax.imshow(ov)
        ax.set_title('mask %.0f%% of frame   R: %.2f -> %.2f' %
                     (100 * m.mean(), rh, rl), color='#e8eaed', fontsize=9, pad=4)
        ax.set_xticks([]); ax.set_yticks([])

        axes[r, 0].set_ylabel(s, color='#e8eaed', fontsize=10)
        for c in range(4):
            axes[r, c].yaxis.set_visible(False)

    fig.suptitle('Smoke detection: visible contrast collapses, infrared keeps it  '
                 '(hf columns share one scale per row)', color='#e8eaed',
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    p = os.path.join(OUT, 'smoke_top%d.png' % len(scenes))
    fig.savefig(p, dpi=110, facecolor='#0f1115')
    print('saved', p)


if __name__ == '__main__':
    import sys
    ss = sys.argv[1:] or ['0114_1537', '1208_1711', '0112_1722',
                          '0113_1647', '0113_1714'][:TOPN]
    main(ss)
