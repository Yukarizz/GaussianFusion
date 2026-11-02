"""Is the infrared branch being warped with the wrong flow?

The pipeline computes one flow field, from the visible pair, and applies it to
both modalities.  RIFE, used per-modality, computes a second flow from the
infrared pair.  If the two cameras are not perfectly co-registered (parallax,
lens, or an outright pixel offset), then the visible flow misplaces the
infrared, and the infrared branch is damaged by construction -- which would show
up exactly as `aux_ir` scoring *worse than a plain average of the two anchors*.

Measures, per window: warp IR with the visible flow vs with IR's own flow, and
score each against the true IR midpoint ig.  A large gap means the flow source,
not the decoder, is the defect.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')

import json

import kornia
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import models
from models.rife_flow import RifeFlow
from warp_utils import flow_warp

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G, TAU = 8, 0.5


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def gray_shift(x, y, r=6):
    """Best integer (dy, dx) taking y onto x, by SSD on luminance."""
    gx = kornia.color.rgb_to_grayscale(x)
    gy = kornia.color.rgb_to_grayscale(y)
    best = (1e9, 0, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ys = torch.roll(torch.roll(gy, (dy, dx), dims=(2, 3)), 0)
            e = float(((ys[..., r:-r, r:-r] - gx[..., r:-r, r:-r]) ** 2).mean())
            if e < best[0]:
                best = (e, dy, dx)
    return best[1], best[2]


rf = RifeFlow('/home/zeyang/vfi/rife49.onnx', scale=1.0).to(dev).eval()
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(r['clip'], r['L']) for r in ref['per']]

rows = []
print('%-11s %-4s %8s %8s %8s %8s %8s %8s'
      % ('clip', 'L', 'avg', 'warp_vis', 'warp_ir', 'shift_dy', 'shift_dx', '|d_vis|'))
print('-' * 78)
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        f01v, _ = rf(a, b, torch.tensor([TAU], device=dev))
        f01i, _ = rf(ia, ib, torch.tensor([TAU], device=dev))
        d0v, d0i = -TAU * f01v, -TAU * f01i
        w_vis = flow_warp(ia, d0v).clamp(0, 1)
        w_ir = flow_warp(ia, d0i).clamp(0, 1)
        avg = (0.5 * ia + 0.5 * ib).clamp(0, 1)
        dy, dx = gray_shift(g_, ig)
        mv = float(d0v.abs().mean())
    r = (psnr(avg, ig), psnr(w_vis, ig), psnr(w_ir, ig), dy, dx, mv)
    rows.append(r)
    print('%-11s L%-4d %8.2f %8.2f %8.2f %8d %8d %8.3f' % ((clip, L) + r), flush=True)

n = len(rows)
print()
print('%-24s %8.2f' % ('IR midpoint, plain average', sum(r[0] for r in rows) / n))
print('%-24s %8.2f' % ('IR midpoint, visible flow', sum(r[1] for r in rows) / n))
print('%-24s %8.2f' % ('IR midpoint, IR own flow', sum(r[2] for r in rows) / n))
print('%-24s %8.2f' % ('gain from using IR flow', sum(r[2] - r[1] for r in rows) / n))
print('mean |flow| of the visible pair: %.3f px' % (sum(r[5] for r in rows) / n))
