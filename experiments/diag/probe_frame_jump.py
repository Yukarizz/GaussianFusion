"""Scan 1207_1712 for temporal discontinuities: consecutive-frame L1 and mean brightness."""
import sys
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

VID = Path('data/M3SVD/test/visible_Enhance/1207_1712')
to_t = transforms.ToTensor()
fs = sorted(VID.glob('*.png'))
print('n frames', len(fs))
prev = None
rows = []
for i, p in enumerate(fs):
    x = to_t(Image.open(p).convert('RGB')).unsqueeze(0)
    d = float((x - prev).abs().mean()) if prev is not None else 0.0
    rows.append((i, p.name, float(x.mean()), d))
    prev = x
import statistics
ds = [r[3] for r in rows[1:]]
med = statistics.median(ds)
print('median consecutive L1 %.4f   p95 %.4f   max %.4f' %
      (med, sorted(ds)[int(len(ds) * .95)], max(ds)))
print()
print('%-5s %-12s %8s %8s %6s' % ('idx', 'name', 'mean', 'd(prev)', 'flag'))
for i, nm, mu, d in rows:
    flag = 'JUMP' if d > 8 * med and d > 0.02 else ''
    if 440 <= i <= 470 or flag:
        print('%-5d %-12s %8.4f %8.4f %6s' % (i, nm, mu, d, flag))
