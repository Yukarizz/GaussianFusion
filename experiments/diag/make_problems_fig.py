"""Diagnostic figure for the two reported problems."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
import numpy as np

ROOT = 'qual_tmp/ckpt_compare'
OUT = 'D:/GaussianFusion/figures'

ROWS = [
    ('1  grid artefact\nsmoke / pedestrians', (330, 130, 560, 390),
     [('Fusion target', 'target_0117_1620_anchor.png'),
      ('Baseline', 'base_0117_1620_anchor.png'),
      ('v2 (sharp)', 'v2_0117_1620_anchor.png'),
      ('v2 + grid suppression', 'v2g_0117_1620_anchor.png')]),
    ('2  text ghosting\nbus / tau=1/2', (280, 295, 500, 385),
     [('Fusion target', 'target_1230_1154_mid.png'),
      ('Baseline', 'base_1230_1154_mid.png'),
      ('v1 (sharp)', 'v1_1230_1154_mid.png'),
      ('v2 (sharp)', 'v2_1230_1154_mid.png')]),
    ('3  dense-grid switch\n(not trained)', (330, 130, 560, 390),
     [('Fusion target', 'target_0117_1620_anchor.png'),
      ('Baseline', 'base_0117_1620_anchor.png'),
      ('v2 normal grid', 'v2_0117_1620_anchor.png'),
      ('v2 dense grid', 'v2dense_0117_1620_anchor.png')]),
]


def cut(name, c):
    a = mpimg.imread(os.path.join(ROOT, name))
    if a.dtype != np.uint8:
        a = (a * 255).round().astype(np.uint8)
    x0, y0, w, h = c
    return a[..., :3][y0:y0 + h, x0:x0 + w]


def main():
    fig = plt.figure(figsize=(11.5, 2.5 * len(ROWS) + 0.5))
    gs = fig.add_gridspec(len(ROWS), 4, wspace=0.035, hspace=0.18,
                          left=0.125, right=0.995, top=0.94, bottom=0.015)
    for r, (label, crop, panels) in enumerate(ROWS):
        for c, (title, name) in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(cut(name, crop), interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.6); s.set_color('#888888')
            if r == 0:
                ax.set_title(title, fontsize=11, pad=6, fontweight='bold')
            elif title != panels[0][0]:
                ax.set_title(title, fontsize=9, pad=4)
        bb = gs[r, :].get_position(fig)
        fig.text(0.006, 0.5 * (bb.y0 + bb.y1), label,
                 fontsize=10, ha='left', va='center')
    fig.savefig(os.path.join(OUT, 'ckpt_problems.png'), dpi=170,
                bbox_inches='tight', pad_inches=0.02)
    print('saved')


if __name__ == '__main__':
    main()
