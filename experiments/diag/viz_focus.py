"""Raw before/after, not only heatmaps.

Row 1 is the actual imagery: the two anchors, the truth, and the two outputs.
Row 2 is the diagnostic: where the hint points, the two error maps on a shared
gain, and a 2x zoom on the hint's peak so the difference can be seen at pixel
level.  Numbers live in the titles, including the sharpness inside R, because
the global lap dropped and that has to be localised.
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
S = sys.argv[1] if len(sys.argv) > 1 else '0115_1829'
A0 = int(sys.argv[2]) if len(sys.argv) > 2 else 200
NEW = sys.argv[3] if len(sys.argv) > 3 else 'save/run_tri_v2/epoch_3.pth'
OLD = sys.argv[4] if len(sys.argv) > 4 else 'save/run_tri/epoch_3.pth'
CFG = 'configs/train/train-m3svd-tri-v2.yaml'


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, S, '*.png')))
    i = max(1, min(i, len(fs)))
    return to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0).to(dev)


def hp(x, k=3):
    return x - F.avg_pool2d(x, k, 1, k // 2)


v0, i0, v1, i1 = ld('vis', A0), ld('ir', A0), ld('vis', A0 + 8), ld('ir', A0 + 8)
vm, im_ = ld('vis', A0 + 4), ld('ir', A0 + 4)
gt = torch.max(luma(vm), luma(im_))
tt = torch.tensor([0.5], device=dev)

out, foc = {}, None
for tag, ck in (('old', OLD), ('new', NEW)):
    m = load_model(ck, CFG, dev).eval()
    with torch.inference_mode():
        out[tag] = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
        if tag == 'new':
            foc = m.tri.bfec._focus['vis']

e_old = (luma(out['old']) - gt).abs()
e_new = (luma(out['new']) - gt).abs()
thr = torch.quantile(foc.flatten().float(), 0.90)
R = (foc >= thr).float()
nR = R.sum() + 1e-6


def inR(x):
    return float((x * R).sum() / nR)


def lap(x, k=3):
    return (x - F.avg_pool2d(x, k, 1, k // 2)).abs()


keep = {t: inR(lap(luma(out[t]))) / (inR(lap(gt)) + 1e-8) for t in out}
psnr_R = {t: 10 * np.log10(1 / max(inR((luma(out[t]) - gt) ** 2), 1e-12)) for t in out}
y, x = np.unravel_index(int(foc.argmax()), foc.shape[-2:])
y, x = int(y), int(x)
H, W = foc.shape[-2:]
r = 70
y0, y1_ = max(0, y - r), min(H, y + r)
x0, x1_ = max(0, x - r), min(W, x + r)

fig, ax = plt.subplots(2, 5, figsize=(24, 9.6))
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])


def rgb(a, t):
    a.imshow(t[0].permute(1, 2, 0).cpu().numpy()); a.set_title(t2, fontsize=10) if False else None


def show_rgb(a, t, title):
    a.imshow(np.clip(t[0].permute(1, 2, 0).cpu().numpy(), 0, 1))
    a.set_title(title, fontsize=10)


def show_gray(a, t, title, cm=None, vmin=None, vmax=None, cb=False):
    h = a.imshow(t.cpu(), cmap=cm or 'gray', vmin=vmin, vmax=vmax)
    a.set_title(title, fontsize=10)
    if cb:
        fig.colorbar(h, ax=a, fraction=0.04, pad=0.01).ax.tick_params(labelsize=7)


show_rgb(ax[0, 0], v0, 'visible anchor f%d' % A0)
show_rgb(ax[0, 1], i0, 'infrared anchor f%d' % A0)
show_gray(ax[0, 2], gt[0, 0], 'truth f%d = max(Y_vis, Y_ir)' % (A0 + 4))
show_rgb(ax[0, 3], out['old'], 'BEFORE  (tri v1)\nPSNR in R %.2f dB' % psnr_R['old'])
show_rgb(ax[0, 4], out['new'], 'AFTER  (v2 + hint)\nPSNR in R %.2f dB' % psnr_R['new'])

show_gray(ax[1, 0], foc[0, 0], 'focus  (top 10%% = R)\nmean %.3f' % float(foc.mean()),
          cm='magma', vmin=0, vmax=2)
g = 12.0 * max(float(e_old.mean()), 1e-6)
show_gray(ax[1, 1], e_old[0, 0], 'error x%.0f, BEFORE\nmean in R %.4f' % (g, inR(e_old)),
          cm='inferno', vmin=0, vmax=g, cb=True)
show_gray(ax[1, 2], e_new[0, 0], 'error x%.0f, AFTER\nmean in R %.4f' % (g, inR(e_new)),
          cm='inferno', vmin=0, vmax=g, cb=True)

# 2x zoom on the hint peak, same crop for both, so the eye can compare
for c, tag in ((3, 'old'), (4, 'new')):
    crop = out[tag][0, :, y0:y1_, x0:x1_]
    ax[1, c].imshow(np.clip(F.interpolate(crop[None], scale_factor=2.0,
                                          mode='nearest')[0].permute(1, 2, 0).cpu().numpy(), 0, 1))
    ax[1, c].set_title('2x zoom at the hint peak, %s\nsharpness in R %.2f  of truth'
                       % ('BEFORE' if tag == 'old' else 'AFTER', keep[tag]), fontsize=10)

fig.suptitle('%s  f%d/%d   hint region R = top 10%% of focus   |   PSNR in R %.2f -> %.2f dB, '
             'sharpness in R %.2f -> %.2f'
             % (S, A0, A0 + 8, psnr_R['old'], psnr_R['new'], keep['old'], keep['new']),
             fontsize=12)
fig.tight_layout()
fig.savefig('focus_compare.png', dpi=150, facecolor='white')
print('PSNR in R  %.3f -> %.3f' % (psnr_R['old'], psnr_R['new']))
print('sharpness in R %.3f -> %.3f' % (keep['old'], keep['new']))
print('err in R   %.4f -> %.4f' % (inR(e_old), inR(e_new)))
print('wrote focus_compare.png')
