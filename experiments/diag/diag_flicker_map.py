"""Locate the flicker: temporal variance inside regions that are static.

Global statistics said the sequence is smooth, so the flicker must be localised.
The cleanest definition of flicker is temporal variation where *nothing moves*:
in a static background pixel, a temporally consistent model produces the same
value at every output frame, whatever the anchors or tau are.

Outputs
  mean temporal std inside the static mask, for the fused / blend / GT sequences
  a heat map of temporal std so the flicker location is visible

Usage: python diag_flicker_map.py --model save/run_h_v2/best.pth
"""
import argparse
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
from torchvision.utils import save_image

import models


def load_model(path, cfg_path, dev):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    ck = torch.load(path, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def tstd(seq):
    """per-pixel temporal std over a list of [3,H,W] tensors -> [H,W]"""
    a = torch.stack(seq)                      # [T,3,H,W]
    return a.std(dim=0).mean(dim=0)           # [H,W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--videos', default='0114_1551,0114_1609')
    ap.add_argument('--start', type=int, default=520)
    ap.add_argument('--nframes', type=int, default=13)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    model = load_model(args.model, args.config, dev)
    to_t = transforms.ToTensor()

    for video in args.videos.split(','):
        vdir = Path(args.data_root) / 'visible_Enhance' / video
        idir = Path(args.data_root) / 'infrared_Enhance' / video
        files = sorted(vdir.glob('*.png'))[args.start: args.start + args.nframes]
        vis = [to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        ir = [to_t(Image.open(idir / f.name).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        n = len(files)

        # ---- static mask: pixels that never change across the whole clip
        stack = torch.cat(vis, 0)
        rng = (stack.max(0).values - stack.min(0).values).mean(0)   # [H,W]
        thr_s = torch.quantile(rng.flatten(), 0.25)
        static = (rng <= thr_s).float().cpu()

        poss = [i + s / 2 for i in range(n - 1) for s in range(2)] + [float(n - 1)]
        outs, blends = [], []
        with torch.inference_mode():
            for p in poss:
                iv = min(args.interval, n - 1)
                left = max(0, min(int(round(p - iv / 2.0)), n - 1 - iv))
                right = left + iv
                tau = max(0.0, min(1.0, (p - left) / iv))
                o = model(vis[left], ir[left], vis[right], ir[right],
                          scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev)).clamp(0, 1)
                outs.append(o[0].cpu())
                blends.append(((1 - tau) * vis[left] + tau * vis[right])[0].cpu())

        gt_seq = [v[0].cpu() for v in vis]
        s_model = tstd(outs)
        s_blend = tstd(blends)
        s_gt = tstd(gt_seq)

        m = static > 0
        print(f'\n=== {video}  static pixels: {m.sum().item()} / {m.numel()} '
              f'({100 * m.sum().item() / m.numel():.1f}%) ===')
        print(f'{"series":<10} {"temporal std (static)":>22} {"ratio vs GT":>13}')
        print('-' * 50)
        for nm, s in (('GT', s_gt), ('blend', s_blend), ('model', s_model)):
            v = s[m].mean().item()
            print(f'{nm:<10} {v:>22.5f} {v / s_gt[m].mean().item():>13.2f}x')

        # where is the flicker? top 1% pixels of the model's temporal std
        flat = s_model.flatten()
        thr = torch.quantile(flat, 0.99)
        hot = (s_model >= thr)
        print(f'model top-1% temporal std > {thr:.4f}; '
              f'{100 * hot.float().mean().item():.1f}% of pixels')
        print(f'  of those hot pixels, {100 * static[hot].mean().item():.1f}% are static '
              f'(flicker) vs {100 * (1 - static[hot]).mean().item():.1f}% moving (legit)')

        # visual: GT frame | model temporal std heatmap | static mask
        heat = (s_model / (s_model.max() + 1e-8)).clamp(0, 1).unsqueeze(0).repeat(3, 1, 1)
        heat = (heat * 4).clamp(0, 1)
        mask = static.unsqueeze(0).repeat(3, 1, 1)
        out = torch.cat([vis[n // 2][0].cpu(), heat, mask], dim=2)
        save_image(out.unsqueeze(0), f'save/flicker_map_{video}.png')
        print(f'  saved save/flicker_map_{video}.png '
              f'(GT frame | temporal std x4 | static mask)')


if __name__ == '__main__':
    main()
