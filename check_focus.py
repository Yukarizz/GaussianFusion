"""Does `focus` point at the pixels the fusion actually gets wrong?

The claim behind exporting `focus` is that on a moving region where the visible
evidence is gone, the fused output is the least reliable -- because the max rule
is brightness-only and cannot know that.  If that is true, focus should rank
pixels by output error better than chance, and better than either ingredient
alone.

  focus   = motion * share_ir * e_ir      (what BFEC exports)
  motion  = normalised |u*|
  share_ir, e_ir                          (the ingredients, as controls)
  err     = |luma(out) - GT|, out from the baseline model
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

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
CROP = 320


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, mod, i, n):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - CROP // 2:h // 2 + CROP // 2,
             w // 2 - CROP // 2:w // 2 + CROP // 2].to(dev)


def auc(score, label):
    if torch.is_tensor(score):
        score, label = score.detach().cpu(), label.detach().cpu()
    s = np.asarray(score).ravel().astype(np.float64)
    y = np.asarray(label).ravel().astype(bool)
    n1, n0 = int(y.sum()), int(y.size - int(y.sum()))
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    r = np.empty(s.size)
    r[order] = np.arange(1, s.size + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


m = load_model('save/run_tri/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
rows = []
for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0, tm = n // 2 - 4, n // 2
    v0, i0 = ld(s, 'vis', a0, n), ld(s, 'ir', a0, n)
    v1, i1 = ld(s, 'vis', a0 + 8, n), ld(s, 'ir', a0 + 8, n)
    gt = torch.max(luma(ld(s, 'vis', tm, n)), luma(ld(s, 'ir', tm, n)))
    with torch.inference_mode():
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
        err = (luma(out).clamp(0, 1) - gt).abs()
        f = m.tri.bfec._last
        focus = f['focus']
        # focus is full-resolution, the evidence lives on the ds grid
        e_ir = torch.nn.functional.interpolate(
            f['e_ir'], size=focus.shape[-2:], mode='bilinear', align_corners=False)
        motion = focus / (e_ir + 1e-6)               # focus = motion * share * e_ir
        e_vis = torch.nn.functional.interpolate(
            f['e_vis'], size=focus.shape[-2:], mode='bilinear', align_corners=False)
        # the opposite hypothesis: the output fails where NEITHER modality has
        # evidence, not where the infrared has it
        blind = 1.0 - torch.maximum(e_vis, e_ir)
    lab = (err > err.median()).float()
    rows.append((s, auc(focus, lab), auc(blind, lab), auc(e_ir, lab),
                 0.0, float(err.mean()), float(focus.mean())))

print('%-11s %7s %7s %7s %8s %7s' % ('scene', 'AUCfoc', 'AUCblnd', 'AUCeir', 'errMean', 'focus'))
for r in rows:
    print('%-11s %7.3f %7.3f %7.3f %8.4f %7.3f' % (r[0], r[1], r[2], r[3], r[5], r[6]))
a = np.array([r[1] for r in rows])
b = np.array([r[2] for r in rows])
c = np.array([r[3] for r in rows])
print('\nfocus  AUC %.3f +- %.3f   (%d/%d > 0.5)' % (a.mean(), a.std(), (a > 0.5).sum(), len(a)))
print('blind  AUC %.3f +- %.3f   (%d/%d > 0.5)' % (b.mean(), b.std(), (b > 0.5).sum(), len(b)))
print('e_ir   AUC %.3f +- %.3f   (%d/%d > 0.5)' % (c.mean(), c.std(), (c > 0.5).sum(), len(c)))
