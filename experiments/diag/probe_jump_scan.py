"""How many evaluation windows straddle a brightness discontinuity?

A window [L, L+G] with the midpoint L+G/2 is "clean" only if no consecutive-frame
jump occurs inside it.  A jump makes the two anchors photometrically different,
which spynet reads as a huge translation.
"""
import sys, statistics
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path('data/M3SVD/test/visible_Enhance')
to_t = transforms.ToTensor()
G = 8

tot_win = tot_bad = 0
for vd in sorted(ROOT.iterdir()):
    if not vd.is_dir():
        continue
    fs = sorted(vd.glob('*.png'))
    if len(fs) < G + 2:
        continue
    ims = [to_t(Image.open(p).convert('RGB')).unsqueeze(0) for p in fs]
    ds = np.array([float((ims[i] - ims[i - 1]).abs().mean()) for i in range(1, len(ims))])
    med = float(np.median(ds))
    thr = max(8 * med, 0.02)
    jumps = [i + 1 for i in range(len(ds)) if ds[i] > thr]   # jump between i and i+1
    starts = list(range(0, len(fs) - G, 4))
    bad = [L for L in starts if any(L < j <= L + G for j in jumps)]
    tot_win += len(starts); tot_bad += len(bad)
    if jumps or bad:
        print('%-11s frames %4d  median %.4f  jumps at %s  windows %d/%d bad'
              % (vd.name, len(fs), med, jumps[:8], len(bad), len(starts)))
print()
print('TOTAL windows %d, straddling a jump %d (%.1f%%)'
      % (tot_win, tot_bad, 100.0 * tot_bad / max(tot_win, 1)))
