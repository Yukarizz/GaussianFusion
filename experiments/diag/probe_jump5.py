"""Are the five hand-picked 'large motion' windows actually free of exposure jumps?"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path('data/M3SVD/test/visible_Enhance')
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
G = 8
to_t = transforms.ToTensor()
print('%-11s %6s %6s %9s %9s %9s %8s' %
      ('clip', 'L', 'G', 'd(a,g)', 'd(g,b)', 'd(a,b)', 'jumps'))
print('-' * 68)
for video, L in SEGS:
    vf = sorted((ROOT / video).glob('*.png'))
    idx = [L, L + G // 2, L + G]
    ims = {i: to_t(Image.open(vf[i]).convert('RGB')).unsqueeze(0) for i in idx}
    # consecutive differences inside the window, to locate any jump
    win = [to_t(Image.open(vf[i]).convert('RGB')).unsqueeze(0)
           for i in range(L, L + G + 1)]
    ds = [float((win[i] - win[i - 1]).abs().mean()) for i in range(1, len(win))]
    med = float(np.median(ds))
    jump = [L + i for i, d in enumerate(ds, start=1) if d > max(8 * med, 0.02)]
    a, g, b = ims[L], ims[L + G // 2], ims[L + G]
    print('%-11s %6d %6d %9.4f %9.4f %9.4f  %s%s'
          % (video, L, G, float((a - g).abs().mean()), float((g - b).abs().mean()),
             float((a - b).abs().mean()), jump if jump else 'none',
             '' if not jump else '  <-- BAD WINDOW'))
