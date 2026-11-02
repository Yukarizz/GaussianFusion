"""Model output vs its own supervision target: how much detail is lost?

The 120-sample test run already showed the model sits at the PSNR ceiling of the
fusion target.  This checks the second half of the question: even relative to
that target, is the model smoothing fine texture away?

  grad ratio ~1.0 -> edge energy matches the target
  lap  ratio ~1.0 -> fine texture (Laplacian variance) matches the target

Usage: python diag_vs_target.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

import kornia
import models

os.environ['CUDA_VISIBLE_DEVICES'] = '1'
np.random.seed(0)
dev = 'cuda'

cfg = yaml.safe_load(open('configs/train/train-m3svd-fusion.yaml'))
model = models.make(cfg['model']).to(dev)
ck = torch.load('save/run_h_v2/best.pth', map_location='cpu')
sd = ck['model'] if 'model' in ck else ck
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)
model.eval()

to_t = transforms.ToTensor()


def lap(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    return F.conv2d(x, k, groups=3).var()


def grad(x):
    return ((x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            + (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()) / 2


def tgt(v, i):
    vy = kornia.color.rgb_to_ycbcr(v)
    iy = kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], 1)).clamp(0, 1)


vr = Path('data/M3SVD/test/visible_Enhance')
irr = Path('data/M3SVD/test/infrared_Enhance')
lg, lq = [], []

for v in sorted(d.name for d in vr.iterdir() if d.is_dir()):
    vf = sorted((vr / v).glob('*.png'))
    nm = {p.name for p in (irr / v).glob('*.png')}
    for _ in range(2):
        i = int(np.random.randint(0, len(vf) - 5))
        f0, f1 = vf[i], vf[i + 4]
        if f0.name not in nm or f1.name not in nm:
            continue
        v0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(dev)
        v1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(dev)
        i0 = to_t(Image.open(irr / v / f0.name).convert('RGB')).unsqueeze(0).to(dev)
        i1 = to_t(Image.open(irr / v / f1.name).convert('RGB')).unsqueeze(0).to(dev)
        gt = to_t(Image.open(vf[i + 2]).convert('RGB')).unsqueeze(0).to(dev)
        t = tgt(gt, (0.5 * i0 + 0.5 * i1).clamp(0, 1))
        with torch.inference_mode():
            o = model(v0, i0, v1, i1, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        lg.append((grad(o) / grad(t)).item())
        lq.append((lap(o) / lap(t)).item())

print('model output relative to its own supervision target:')
print(f'  grad ratio  {np.mean(lg):.3f}   (1.0 = as detailed as target)')
print(f'  lap  ratio  {np.mean(lq):.3f}   (1.0 = as textured as target)')
print(f'  n = {len(lg)}')
