"""Calibrate the evidence field against the only thing that matters: flow accuracy.

The current evidence is an SNR of the local gradient.  Measured on five clips it
came out nearly equal for the two modalities (0.35-0.48) while the real flow
quality differed by up to 19 dB, so it has no discriminative power -- and every
routing decision rests on it.  This compares four candidates against the
measured per-modality warp error, inside each modality so appearance differences
cannot confound the score:

  e_snr    sqrt(max(mean|grad Y|^2 - 2 sigma^2, 0)) / sigma    (current)
  e_photo  exp(-|Y0 - warp(Y1, f)| / (2 sigma))                 residual of the
           flow's own explanation, in noise units -- no gradient involved, so a
           smooth dark region is not penalised for being dark
  e_coh    structure-tensor coherence x scale-free strength      (rejected once)
  e_grad   plain normalised gradient energy                      (baseline)

Two questions, both answered per clip and then averaged:
  AUC(e, error < median)        does the field rank pixels by flow quality?
  AUC(e_ir - e_vis, ir better)  can it decide WHICH modality to trust?
"""
import os
import sys
import glob

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp
from models.mm_tri import BidirEvidenceCorrector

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
    n1, n0 = int(y.sum()), int(y.size - y.sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    r = np.empty(s.size)
    r[order] = np.arange(1, s.size + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


ev = BidirEvidenceCorrector(ds=1)
m = load_model('save/run_base2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).eval()


@torch.no_grad()
def candidates(y, resid):
    gx, gy = ev._grad(y)
    g2 = F.avg_pool2d(gx * gx + gy * gy, 5, 1, 2)
    lap = (F.avg_pool2d(y, 3, 1, 1) - y).abs()
    sig = (1.4826 * torch.median(lap.flatten())).clamp(min=1e-5)
    snr = torch.sqrt(torch.clamp(g2 - 2 * sig * sig, min=0.0)) / sig
    e_snr = snr / (snr + 3.0)
    e_photo = torch.exp(-resid / (2.0 * sig))
    jxx = F.avg_pool2d(gx * gx, 5, 1, 2)
    jxy = F.avg_pool2d(gx * gy, 5, 1, 2)
    jyy = F.avg_pool2d(gy * gy, 5, 1, 2)
    tr = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = torch.sqrt(torch.clamp(tr * tr - 4 * det, min=0.0))
    l1, l2 = 0.5 * (tr + disc), 0.5 * (tr - disc)
    q = torch.quantile(l1.flatten().float(), 0.95).clamp(min=1e-8)
    e_coh = (l2 / (l1 + 1e-8)) * torch.clamp(l1 / q, 0, 1)
    e_grad = torch.clamp(torch.sqrt(g2) / (torch.sqrt(g2).mean() + 1e-8), 0, 1)
    # residual converted to an implied displacement error: pixels of error
    gmag = torch.sqrt(g2)
    e_px = torch.exp(-(resid / (gmag + 2.0 * sig)) / 1.0)
    return {'snr': e_snr, 'photo': e_photo, 'coh': e_coh, 'grad': e_grad,
            'px': e_px}


scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))
KEYS = ('snr', 'photo', 'coh', 'grad', 'px')
res = {k: [] for k in KEYS}
cm = {k: [] for k in KEYS}
qtab = []

for s in scenes:
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0, a1, tm = n // 2 - 4, n // 2 + 4, n // 2
    pack = {}
    for mod in ('vis', 'ir'):
        x0, x1 = ld(s, mod, a0, n), ld(s, mod, a1, n)
        gt = luma(ld(s, mod, tm, n))
        with torch.inference_mode():
            f = m.rife(x0, x1, torch.tensor([0.5], device=dev))[0]
            w = 0.5 * (flow_warp(x0, -0.5 * f) + flow_warp(x1, -0.5 * f))
            err = (luma(w) - gt).abs()
            resid = (x0 - flow_warp(x1, -f)).abs().mean(dim=1, keepdim=True)
        evd = candidates(luma(x0), resid)
        pack[mod] = dict(err=err, ev=evd, acc=float((luma(w) - gt).pow(2).mean()))
    good = {k: pack['vis']['ev'][k] for k in res}
    for k in res:
        lab = (pack['vis']['err'] < pack['vis']['err'].median()).float()
        res[k].append(auc(pack['vis']['ev'][k], lab))
        cm[k].append(auc((pack['ir']['ev'][k] - pack['vis']['ev'][k]),
                         (pack['ir']['err'] < pack['vis']['err']).float()))
    qtab.append((s,
                 float(pack['vis']['err'].mean()), float(pack['ir']['err'].mean()),
                 float(pack['vis']['ev']['snr'].mean()), float(pack['ir']['ev']['snr'].mean()),
                 float(pack['vis']['ev']['photo'].mean()), float(pack['ir']['ev']['photo'].mean())))
    del pack

print('%-6s %-28s %-28s' % ('', 'AUC(e, error<median)  vis', 'AUC(e_ir-e_vis, ir better)'))
for k in KEYS:
    a = np.array(res[k]); b = np.array(cm[k])
    print('%-6s %8.3f +- %5.3f (%d/%d>0.5)   %8.3f +- %5.3f (%d/%d>0.5)'
          % (k, a.mean(), a.std(), (a > 0.5).sum(), len(a),
             b.mean(), b.std(), (b > 0.5).sum(), len(b)))

print('\nper-clip means (err = |warp - true mid| within the modality, luma)')
print('%-11s %7s %7s %8s %8s %8s %8s'
      % ('scene', 'errV', 'errI', 'snrV', 'snrI', 'phoV', 'phoI'))
for row in qtab:
    print('%-11s %7.4f %7.4f %8.3f %8.3f %8.3f %8.3f' % row)
qv = np.array([[r[3], r[4]] for r in qtab])
qp = np.array([[r[5], r[6]] for r in qtab])
qerr = np.array([[r[1], r[2]] for r in qtab])
print('\ncorr(e_snr gap, err gap)  %+.3f' % np.corrcoef(qv[:, 1] - qv[:, 0], qerr[:, 1] - qerr[:, 0])[0, 1])
print('corr(e_photo gap, err gap) %+.3f' % np.corrcoef(qp[:, 1] - qp[:, 0], qerr[:, 1] - qerr[:, 0])[0, 1])
