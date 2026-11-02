"""Is there a DEPLOYABLE selective rule? (no training, inference-time gate)

Nine rounds showed every learned router collapses to the 0.5 average, and the
best single cue agrees with the oracle pick only ~50-55% of the time. Two
questions decide whether any further router work can pay off:

  Q1  Does cue accuracy rise where the stakes are high, i.e. on pixels with a
      large |e0 - e1| gap? Ghosting is caused by large-error pixels, so a cue
      that is 60% accurate on the big-gap pixels is worth more than one that is
      55% accurate everywhere.

  Q2  Can a pure inference-time gate beat the average WITHOUT any training?
      Rule: trust the cue only where its own margin |s| is large, otherwise
      fall back to 0.5*warp0+0.5*warpN. Sweep the trusted fraction q and report
      the resulting per-pixel error. If e(q) < e_avg at some q, that rule is
      free performance and it also validates the abstain design.

Labels are the oracle pick min |c - T| (privileged, test-time unavailable).
"""
import sys, argparse, torch, yaml, numpy as np
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--crop', default='320,256')
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]

# (cue name, smoothing scale) -- scales chosen from probe_ar_cues results
RULES = [('render', 9), ('render', 17), ('grad', 5), ('xmodal', 5)]

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
kb = torch.ones(1, 1, 5, 5, device=dev) / 25.0
tau_t = torch.tensor([0.5], device=dev)


def box(x, sc):
    k = torch.ones(1, 1, sc, sc, device=dev)
    return F.conv2d(F.pad(x, (sc // 2,) * 4, mode='reflect'), k)


def gmag(x):
    gy = torch.zeros_like(x); gx = torch.zeros_like(x)
    gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
    gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
    return F.conv2d((gx + gy), kb, padding=2)


QS = [0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100]
TAUS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16]

pool = dict(e_avg=[], e_oracle=[])
for key in ['%s@%d' % r for r in RULES]:
    pool.setdefault('q_' + key, {q: [] for q in QS})
pool['tau'] = {t: [] for t in TAUS}
for key in ['%s@%d' % r for r in RULES]:
    pool.setdefault('acc_' + key, {t: [] for t in TAUS})

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    IG = ld(IR / v / f[L + 4].name)

    mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
    sm = F.conv2d(mo[None], torch.ones(1, 1, CH // 8, CW // 8))
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
    x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
    sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

    Ac = A[sl][None].to(dev); Bc = B[sl][None].to(dev); Gc = G[sl][None].to(dev)
    IAc = IA[sl][None].to(dev); IBc = IB[sl][None].to(dev); IGc = IG[sl][None].to(dev)

    with torch.inference_mode():
        out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
        f01 = m.spynet(Ac, Bc); f10 = m.spynet(Bc, Ac)
        W0 = flow_warp(Ac, -0.5 * f01); WN = flow_warp(Bc, -0.5 * f10)
        I0 = flow_warp(IAc, -0.5 * f01); IN = flow_warp(IBc, -0.5 * f10)

    c0 = torch.max(luma(W0), I0[:, 0:1])
    c1 = torch.max(luma(WN), IN[:, 0:1])
    Ty = torch.max(luma(Gc), IGc[:, 0:1])
    oy = luma(out)

    ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
    msk = (ab > torch.quantile(ab.flatten(), 0.80))

    e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
    oracle0 = (e0 <= e1)
    avg = 0.5 * (c0 + c1)
    gap = (e0 - e1).abs()

    cues = {
        ('render', 9): box((c1 - oy).abs() - (c0 - oy).abs(), 9),
        ('render', 17): box((c1 - oy).abs() - (c0 - oy).abs(), 17),
        ('grad', 5): box(gmag(c0) - gmag(c1), 5),
        ('xmodal', 5): box(torch.abs(luma(WN) - IN[:, 0:1])
                           - torch.abs(luma(W0) - I0[:, 0:1]), 5),
    }

    pool['e_avg'].append((avg - Ty).abs()[msk].mean().item())
    pool['e_oracle'].append(torch.minimum(e0, e1)[msk].mean().item())

    # Q1: cue agreement as a function of the label gap |e0-e1|
    for t in TAUS:
        sel = msk & (gap > t)
        pool['tau'][t].append(float(sel.sum()))
        for key, s in cues.items():
            key = '%s@%d' % key
            ok = ((s >= 0) == oracle0).float()[sel].mean().item()
            pool['acc_' + key][t].append(ok if sel.sum() > 0 else np.nan)

    # Q2: deployable gate -- trust the top-q% by |cue margin|, average the rest
    for key, s in cues.items():
        key = '%s@%d' % key
        marg = s.abs().flatten()
        pick = torch.where(s >= 0, c0, c1)
        val = torch.where(s >= 0, c0, c1)
        flat_m = marg
        for q in QS:
            if q == 0:
                e = (avg - Ty).abs()
            else:
                thr = torch.quantile(flat_m, 1.0 - q / 100.0)
                use = (s.abs() >= thr)
                e = torch.where(use, val, avg)
                e = (e - Ty).abs()
            pool['q_' + key][q].append(e[msk].mean().item())

print('===== Q1: does cue agreement rise on big-gap pixels? =====')
print('  gap>tau   pixels%   ' + ''.join('%11s' % ('%s@%d' % r) for r in RULES))
tot = np.mean([p for p in pool['tau'][0.0]])
for t in TAUS:
    cov = np.mean(pool['tau'][t]) / tot * 100
    row = '  %-9s %6.1f%%   ' % ('%.2f' % t, cov)
    for r in RULES:
        row += '%10.1f%%' % (np.nanmean(pool['acc_%s@%d' % r][t]) * 100)
    print(row)

print()
print('===== Q2: gate on |cue margin|, fall back to average elsewhere =====')
print('  trusted%  ' + ''.join('%11s' % ('%s@%d' % r) for r in RULES))
for q in QS:
    row = '  %6d%%   ' % q
    for r in RULES:
        row += '%10.4f ' % np.mean(pool['q_%s@%d' % r][q])
    print(row)
print()
print('  reference: e_avg = %.4f (q=0 row, no gate)   e_oracle_pick = %.4f'
      % (np.mean(pool['e_avg']), np.mean(pool['e_oracle'])))
print('  lower is better; a deployable rule must beat e_avg at its best q')
