"""Trajectory of the 30-epoch from-scratch run.

Left: the training objective per epoch.
Middle: PSNR against its own naive floor, with the warm-started runs as flat
lines -- the question this answers is whether the warm start was an advantage or
a ceiling.
Right: motion PSNR, the column this task is supposed to win.

    PYTHONPATH=. python experiments/baselines/viz_scratch_curve.py
"""
import glob
import os
import re
import sys

sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG = 'save/run_scratch_hyp035/log.txt'
EVAL = 'results_viz/scratch'
OUT = 'results_viz/scratch/trajectory.png'

# flat references, same eval protocol (30 clips x 3 pairs, gap 8, tau 0.5, GT=maxy)
WARM = {'hyp R=0.35 (warm, ~4 ep)': (30.876, 28.318, 0.9482, 0.02840),
        'fbcons (warm, ~4 ep)': (30.874, 28.314, 0.9481, 0.02844)}


def read_loss():
    eps, losses = [], []
    for line in open(LOG):
        m = re.search(r'Epoch (\d+)/30 \| Loss: ([0-9.]+)', line)
        if m:
            eps.append(int(m.group(1)))
            losses.append(float(m.group(2)))
    return np.array(eps), np.array(losses)


def read_eval():
    rows = {}
    for f in sorted(glob.glob(os.path.join(EVAL, 'e_scr*.log'))):
        ep = int(re.search(r'e_scr(\d+)\.log', f).group(1))
        d = {}
        for line in open(f):
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'model':
                # model  PSNR  SSIM  PSNR_mot  L1_mot  lap  d_vs_avg
                d['psnr'], d['ssim'], d['mot'], d['l1'], d['lap'] = (
                    float(parts[1]), float(parts[2]), float(parts[3]),
                    float(parts[4]), float(parts[5]))
            elif parts[0] == 'maxY(avg)':
                d['f_psnr'], d['f_ssim'], d['f_mot'] = (
                    float(parts[1]), float(parts[2]), float(parts[3]))
                d['f_lap'] = float(parts[5])
        rows[ep] = d
    return rows


eps, losses = read_loss()
rows = read_eval()
ev = sorted(rows)
ps = [rows[e]['psnr'] for e in ev]
fl = [rows[e]['f_psnr'] for e in ev]
mo = [rows[e]['mot'] for e in ev]
fmo = [rows[e]['f_mot'] for e in ev]
lp = [rows[e]['lap'] for e in ev]

fig, ax = plt.subplots(1, 3, figsize=(16.2, 4.4))

ax[0].plot(eps, losses, 'o-', ms=3, lw=1.2, color='#1f4e79')
ax[0].set_xlabel('epoch')
ax[0].set_ylabel('training objective')
ax[0].set_title('training loss (30 epochs, from random init)\n'
                '%.4f -> %.4f, still falling at the end'
                % (losses[0], losses[-1]), fontsize=10)
ax[0].grid(alpha=0.25)

ax[1].plot(ev, ps, 'o-', ms=5, lw=1.6, color='#c00000', label='model (from scratch)')
ax[1].plot(ev, fl, 's--', ms=4, lw=1.2, color='#7f7f7f', label='its own maxY(avg) floor')
for i, (name, (p, m, s, l)) in enumerate(WARM.items()):
    col = '#2e75b6' if i == 0 else '#548235'
    ax[1].axhline(p, color=col, ls=':', lw=1.3)
    # the two lines are 0.002 dB apart, so the labels are staggered vertically
    # and joined by leader lines instead of sitting on top of each other
    ax[1].annotate(name, xy=(29.0, p), xytext=(7.0 + 5.5 * i, p + 0.062 + 0.048 * i),
                   fontsize=8.5, color=col,
                   arrowprops=dict(arrowstyle='-', lw=0.7, color=col))
ax[1].annotate('+%.3f over floor' % (ps[-1] - fl[-1]),
               xy=(ev[-1], ps[-1]), xytext=(ev[-2] - 3, ps[-1] - 0.16),
               fontsize=9, color='#c00000',
               arrowprops=dict(arrowstyle='->', color='#c00000', lw=1.0))
ax[1].set_xlabel('epoch')
ax[1].set_ylabel('PSNR (dB)')
ax[1].set_title('full-frame PSNR against the naive floor\n'
                'warm-started runs (flat lines) sat where the curve passed at ~4 epochs',
                fontsize=10)
ax[1].legend(fontsize=8.5, loc='lower right', framealpha=0.92)
ax[1].grid(alpha=0.25)

ax[2].plot(ev, mo, 'o-', ms=5, lw=1.6, color='#7030a0', label='model motion PSNR')
ax[2].plot(ev, fmo, 's--', ms=4, lw=1.2, color='#a6a6a6', label='floor motion PSNR')
ax2 = ax[2].twinx()
ax2.plot(ev, lp, '^-', ms=4, lw=1.2, color='#bf9000', label='lapvar (sharpness)')
ax2.set_ylabel('lapvar', color='#bf9000')
ax2.tick_params(axis='y', labelcolor='#bf9000')
ax[2].set_xlabel('epoch')
ax[2].set_ylabel('motion PSNR (dB)')
ax[2].set_title('the column this task is supposed to win\n'
                'motion PSNR +%.2f dB over its floor at epoch 30' % (mo[-1] - fmo[-1]),
                fontsize=10)
h1, l1 = ax[2].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, fontsize=8.5, loc='lower right')
ax[2].grid(alpha=0.25)

fig.suptitle('run_scratch_hyp035: current architecture trained end to end from random '
             'init, 145,320 steps', fontsize=12)
fig.tight_layout()
fig.savefig(OUT, dpi=120)
print('wrote', OUT)
for e in ev:
    d = rows[e]
    print('  ep%-3d %8.3f  floor %8.3f  gain %+0.3f   mot %8.3f (floor %8.3f, %+0.3f)  lap %.5f'
          % (e, d['psnr'], d['f_psnr'], d['psnr'] - d['f_psnr'],
             d['mot'], d['f_mot'], d['mot'] - d['f_mot'], d['lap']))
