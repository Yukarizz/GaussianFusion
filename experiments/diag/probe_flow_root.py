"""Is the failure on the crowd clip a flow failure?

RIFE produces a coherent frame on 1207_1712 where our pipeline produces a global
smear, so the failure is not a property of the problem. The pipeline has exactly
one input it can get catastrophically wrong: the optical flow. This probe measures

  |f01|            mean displacement the flow claims
  fb               forward-backward consistency |f01 + warp(f10, f01)|
  photo            |b - warp(b, f01)|, i.e. does f01 actually map a onto b
  mid              |g - warp(a, -0.5 f01)|, does half the flow land on the middle frame

for the flow as computed now, and for the same flow computed on a 0.5x downscaled
pair and rescaled by 2. Spynet has a bounded search range, so a 41 px displacement
is close to its limit; downscaling doubles the effective range. If 'mid' collapses
on the crowd clip and the half-scale variant fixes it, the smear is a flow-range
bug, not an architectural limit.
"""
import sys, os, numpy as np, torch, yaml
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import models
from models.gaussian_fusion import flow_warp

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]

cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()
sp = m.spynet


def flow_at(a, b, s):
    if s == 1.0:
        return sp(a, b)
    hh, ww = int(a.shape[2] * s), int(a.shape[3] * s)
    aa = F.interpolate(a, (hh, ww), mode='bilinear', align_corners=False)
    bb = F.interpolate(b, (hh, ww), mode='bilinear', align_corners=False)
    f = sp(aa, bb)
    return F.interpolate(f, (a.shape[2], a.shape[3]), mode='bilinear', align_corners=False) / s


def err(x, y):
    return float((x - y).abs().mean().item())


print('%-11s %6s %7s %8s %8s %8s' % ('clip', 'scale', '|f01|', 'fb', 'photo', 'mid'))
print('-' * 52)
for clip, L in SEGS:
    vf = sorted((VR / clip).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    g = ld(vf[L + G // 2])
    for s in (1.0, 0.5):
        with torch.inference_mode():
            f01 = flow_at(a, b, s)
            f10 = flow_at(b, a, s)
            fb = err(f01, -flow_warp(f10, f01))
            photo = err(b, flow_warp(a, f01))
            mid = err(g, flow_warp(a, -0.5 * f01))
            mag = float(f01.norm(dim=1).mean().item())
        print('%-11s %6.2f %7.1f %8.4f %8.4f %8.4f' % (clip, s, mag, fb, photo, mid))
    print()

print('fb    = |f01 + warp(f10, f01)| , 0 means the two directions agree')
print('photo = |b - warp(a, f01)|      , 0 means the flow really maps a onto b')
print('mid   = |g - warp(a, -0.5 f01)| , 0 means half the flow lands on the middle frame')
