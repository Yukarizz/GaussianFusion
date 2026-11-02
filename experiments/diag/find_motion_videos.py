"""Rank M3SVD test videos by motion, and dump a contact sheet to spot vehicles.

Usage: python find_motion_videos.py --top 6 --out save/motion_sheet.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ap = argparse.ArgumentParser()
ap.add_argument('--data_root', default='data/M3SVD/test')
ap.add_argument('--top', type=int, default=6)
ap.add_argument('--out', default='save/motion_sheet.png')
args = ap.parse_args()

to_t = transforms.ToTensor()
root = Path(args.data_root) / 'visible_Enhance'
videos = sorted(d.name for d in root.iterdir() if d.is_dir())

rows = []
for v in videos:
    files = sorted((root / v).glob('*.png'))
    if len(files) < 40:
        continue
    # sample 12 consecutive pairs spread over the clip
    scores = []
    for st in range(5, len(files) - 20, max(1, (len(files) - 25) // 6)):
        a = to_t(Image.open(files[st]).convert('RGB'))
        b = to_t(Image.open(files[st + 8]).convert('RGB'))
        scores.append(((b - a).abs().mean().item(), st))
    scores.sort(reverse=True)
    rows.append((scores[0][0], v, scores[0][1]))

rows.sort(reverse=True)
print(f'{"motion":>8}  {"video":<12} {"start":>6}')
for m, v, st in rows[:16]:
    print(f'{m:>8.4f}  {v:<12} {st:>6}')

# contact sheet: one frame from the highest-motion window of each of the top N
top = rows[:args.top]
tiles = []
for m, v, st in top:
    files = sorted((root / v).glob('*.png'))
    f = files[min(st + 4, len(files) - 1)]
    img = Image.open(f).convert('RGB')
    tiles.append(np.asarray(img))
h = min(t.shape[0] for t in tiles)
sheet = np.concatenate([t[:h] for t in tiles], axis=1)
Image.fromarray(sheet).save(args.out)
print(f'\nsaved {args.out}  (order: ' + ', '.join(v for _, v, _ in top) + ')')
