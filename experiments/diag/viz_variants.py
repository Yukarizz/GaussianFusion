"""One figure for the variant comparison: the imagery, then the ledger.

Top row is the same clip rendered by each variant, with that clip's PSNR in the
title.  Bottom row is the 30-clip average of all four tracked metrics, drawn
relative to the v2 baseline so "which of the four moved" is read off directly
instead of from a table.
"""
import csv, glob, os, sys
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
S = sys.argv[1] if len(sys.argv) > 1 else '0115_1829'
A0 = int(sys.argv[2]) if len(sys.argv) > 2 else 200

V = [('v2 (3ep)', 'save/run_tri_v2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', '/tmp/e_v2.csv'),
     ('du diff (1ep)', 'save/run_tri_du/epoch_1.pth', 'configs/train/train-m3svd-tri-du.yaml', '/tmp/e_due1.csv'),
     ('shift (1ep)', 'save/run_tri_shift/epoch_1.pth', 'configs/train/train-m3svd-tri-shift.yaml', '/tmp/e_she1.csv'),
     ('alpha=0.3 only (1ep)', 'save/run_tri_shiftctl/epoch_1.pth', 'configs/train/train-m3svd-tri-shiftctl.yaml', '/tmp/e_ctl.csv'),
     ('both (3ep)', 'save/run_tri_both/epoch_3.pth', 'configs/train/train-m3svd-tri-both.yaml', '/tmp/e_both.csv')]


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, S, '*.png')))
    i = max(1, min(i, len(fs)))
    return to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0).to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


def metr(p):
    r = {x['row']: x for x in csv.DictReader(open(p))}
    m = r['model']
    return [float(m['psnr']), float(m['ssim']), float(m['psnr_mot']), float(m['lap'])]


v0, i0, v1, i1 = ld('vis', A0), ld('ir', A0), ld('vis', A0 + 8), ld('ir', A0 + 8)
gt = torch.max(luma(ld('vis', A0 + 4)), luma(ld('ir', A0 + 4)))
tt = torch.tensor([0.5], device=dev)

outs, ps = [], []
for name, ck, cfg, _ in V:
    m = load_model(ck, cfg, dev).eval()
    with torch.inference_mode():
        o = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
    outs.append(o)
    ps.append(psnr(luma(o), gt))

fig = plt.figure(figsize=(23, 9.4))
gs = fig.add_gridspec(2, 6, height_ratios=[1.25, 1.0], hspace=0.32, wspace=0.08)
ax0 = [fig.add_subplot(gs[0, i]) for i in range(6)]
for a in ax0:
    a.set_xticks([]); a.set_yticks([])
ax0[0].imshow(gt[0, 0].cpu(), cmap='gray', vmin=0, vmax=1)
ax0[0].set_title('truth  max(Y_vis, Y_ir)', fontsize=10)
for k, (name, _, _, _) in enumerate(V):
    ax0[k + 1].imshow(np.clip(outs[k][0].permute(1, 2, 0).cpu().numpy(), 0, 1))
    ax0[k + 1].set_title('%s\nPSNR %.2f dB' % (name, ps[k]), fontsize=10)

ax = fig.add_subplot(gs[1, :])
base = np.array([metr(V[0][3])])[0]
names, mats = [], []
for name, _, _, csvp in V:
    names.append(name.replace(' (', '\n('))
    mats.append(metr(csvp))
mats = np.array(mats)                       # [V,4]
rel = mats / base - 1.0
labels = ['PSNR', 'SSIM', 'motion PSNR', 'lap']
col = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
w = 0.15
x = np.arange(4)
for i in range(len(V)):
    ax.bar(x + (i - 2) * w, rel[i] * 100, w, color=col[i], label=V[i][0])
    for j in range(4):
        ax.annotate('%+.2f' % (rel[i, j] * 100), (x[j] + (i - 2) * w, rel[i, j] * 100),
                    ha='center', va='bottom' if rel[i, j] >= 0 else 'top',
                    fontsize=6.5, rotation=90)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(
    ['%s\n%.4f' % (labels[j], base[j]) for j in range(4)], fontsize=9)
ax.set_ylabel('%% change vs v2 (3ep) baseline', fontsize=9)
ax.set_title('30-clip averages, all four tracked metrics, relative to the v2 baseline '
             '(absolute value under each label)', fontsize=10)
ax.legend(fontsize=8, ncol=5, frameon=False, loc='upper left')
ax.grid(alpha=0.25, axis='y')
fig.suptitle('%s  f%d/%d   one clip (top) and the full ledger (bottom)' % (S, A0, A0 + 8), fontsize=12)
fig.savefig('variants_compare.png', dpi=150, bbox_inches='tight', facecolor='white')
for (n, _, _, _), p in zip(V, ps):
    print('%-22s clip PSNR %.3f' % (n, p))
print('wrote variants_compare.png')
