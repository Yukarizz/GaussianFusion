"""Is "visible is the unreliable modality" a smoke problem, or a general one?

BFEC currently detects a *medium* (dissipation / round-trip asymmetry).  That
framing only makes sense in smoke.  The phenomenon it is supposed to serve is
much broader: at night, in glare, in over-exposure, under motion blur, in rain,
the visible frame carries little photometric evidence for motion while the
infrared frame still does.

This measures, on all 30 test clips and without any model of a medium:
  visWorse   fraction of pixels where the visible warp is further from the
             truth than the infrared warp
  gradV/I    mean |grad Y| of each modality's anchor frame
  gIn/gOut   mean gradient of the visible frame INSIDE vs OUTSIDE that set
  PSNR v/i   warp accuracy per modality

If visWorse is large in night/backlit clips too, then "medium" is the wrong
variable and the module should be detecting *evidence*, not smoke.
"""
import os
import sys
import glob

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'


def L(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


CROP = 320   # training runs on all three cards; a centre crop keeps this under
             # ~1 GB and does not change a pixel-fraction statistic


def ld(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    x = to_t(Image.open(os.path.join(D, sub, s, '%06d.png' % i)).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    y0, x0 = h // 2 - CROP // 2, w // 2 - CROP // 2
    return x[:, :, y0:y0 + CROP, x0:x0 + CROP].to(dev)


def grad(y):
    dx = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
    dy = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
    return 0.5 * (dx.mean() + dy.mean())


m = load_model('save/run_base2/epoch_3.pth',
               'configs/train/train-m3svd-base2.yaml', dev).eval()

rows = []
for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
    fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    n = len(fs)
    a0, a1, tm = n // 2 - 4, n // 2 + 4, n // 2
    v0, i0 = ld(s, 'vis', a0), ld(s, 'ir', a0)
    v1, i1 = ld(s, 'vis', a1), ld(s, 'ir', a1)
    gt = torch.max(L(ld(s, 'vis', tm)), L(ld(s, 'ir', tm)))
    with torch.inference_mode():
        fv = m.rife(v0, v1, torch.tensor([0.5], device=dev))[0]
        fi = m.rife(i0, i1, torch.tensor([0.5], device=dev))[0]
        wv = 0.5 * (flow_warp(v0, -0.5 * fv) + flow_warp(v1, -0.5 * fv))
        wi = 0.5 * (flow_warp(i0, -0.5 * fi) + flow_warp(i1, -0.5 * fi))
        ev, ei = (L(wv) - gt).abs(), (L(wi) - gt).abs()
        mask = (ev > ei).float()
        gv, gi = grad(L(v0)), grad(L(i0))
        g_in = float((grad(L(v0)) * mask).sum() / mask.sum().clamp(min=1))
        g_out = float((grad(L(v0)) * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1))
        psv = 10 * np.log10(1 / max(float(((L(wv) - gt) ** 2).mean()), 1e-12))
        psi = 10 * np.log10(1 / max(float(((L(wi) - gt) ** 2).mean()), 1e-12))
    rows.append((s, float(mask.mean()), gv.item(), gi.item(), g_in, g_out, psv, psi))

rows.sort(key=lambda r: -r[1])
print('%-11s %8s %7s %7s %7s %7s %8s %8s'
      % ('scene', 'visWorse', 'gradV', 'gradI', 'gIn', 'gOut', 'PSNRv', 'PSNRi'))
for r in rows:
    print('%-11s %7.1f%% %7.4f %7.4f %7.4f %7.4f %8.2f %8.2f'
          % (r[0], 100 * r[1], r[2], r[3], r[4], r[5], r[6], r[7]))

fr = np.array([r[1] for r in rows])
gv = np.array([r[2] for r in rows])
gi = np.array([r[3] for r in rows])
print()
print('mean vis-worse %.1f%%   min %.1f%%   max %.1f%%'
      % (100 * fr.mean(), 100 * fr.min(), 100 * fr.max()))
print('clips with >25%% vis-worse: %d/%d' % (int((fr > 0.25).sum()), len(fr)))
print('corr(frac, gradV) %+.3f   corr(frac, gradV-gradI) %+.3f'
      % (np.corrcoef(fr, gv)[0, 1], np.corrcoef(fr, gv - gi)[0, 1]))
print('gradV inside vs outside the set: %.4f / %.4f = %.2fx'
      % (np.mean([r[4] for r in rows]), np.mean([r[5] for r in rows]),
         np.mean([r[4] for r in rows]) / max(np.mean([r[5] for r in rows]), 1e-9)))
