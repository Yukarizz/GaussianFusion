"""Does the model degrade at full resolution vs the 224x224 crops it trained on?

Training crops 224x224 patches out of 640x480 frames; demo_fusion runs the model
on the whole frame at once. If the offset head / rendering do not generalise,
full-frame inference will be much worse than patch inference on the same content.

Compares, for identical content, PSNR against GT:
  full     model on the whole 640x480 frame
  crop     model on a 224x224 crop, scored on that crop only
  warp     0.5*flow-warp of a single anchor (reference upper bound)

Usage: python diag_resolution.py --model save/run_h_v2/best.pth --video 0112_1732 --start 172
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

import models
from warp_utils import flow_warp


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--video', default='0112_1732')
    ap.add_argument('--start', type=int, default=172)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--patch', type=int, default=224)
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    cfg = yaml.safe_load(open(args.config))
    model = models.make(cfg['model']).to(dev)
    ck = torch.load(args.model, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()

    to_t = transforms.ToTensor()
    vdir = Path(args.data_root) / 'visible_Enhance' / args.video
    idir = Path(args.data_root) / 'infrared_Enhance' / args.video
    files = sorted(vdir.glob('*.png'))
    N = args.interval
    P = args.patch

    res = {'full': [], 'crop': [], 'warp': []}
    for i in range(args.n):
        b = args.start + i * N
        f0, f1, fg = files[b], files[b + N], files[b + N // 2]
        vis0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(dev)
        vis1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(dev)
        ir0 = to_t(Image.open(idir / f0.name).convert('RGB')).unsqueeze(0).to(dev)
        ir1 = to_t(Image.open(idir / f1.name).convert('RGB')).unsqueeze(0).to(dev)
        gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(dev)

        with torch.no_grad():
            full = model(vis0, ir0, vis1, ir1, scale=(1.0, 1.0),
                         tau=torch.tensor([0.5], device=dev)).clamp(0, 1)

            # a crop that contains the moving car: take the middle-left band
            top = (vis0.shape[2] - P) // 2
            left = (vis0.shape[3] - P) // 2
            c0 = vis0[:, :, top:top + P, left:left + P]
            c1 = vis1[:, :, top:top + P, left:left + P]
            d0 = ir0[:, :, top:top + P, left:left + P]
            d1 = ir1[:, :, top:top + P, left:left + P]
            cg = gt[:, :, top:top + P, left:left + P]
            crop = model(c0, d0, c1, d1, scale=(1.0, 1.0),
                         tau=torch.tensor([0.5], device=dev)).clamp(0, 1)

            f01 = model.spynet(c0, c1)
            w0 = flow_warp(c0, -0.5 * f01)

        # score the full-frame output on the identical crop region
        full_c = full[:, :, top:top + P, left:left + P]
        res['full'].append(psnr(full_c, cg))
        res['crop'].append(psnr(crop, cg))
        res['warp'].append(psnr(w0, cg))

    print(f'{args.video}  tau=0.5, interval={N}, patch={P}, n={args.n}')
    print(f'{"inference":<28} {"PSNR->GT (same crop)":>21}')
    print('-' * 52)
    print(f'{"full frame 640x480":<28} {np.mean(res["full"]):>21.3f}')
    print(f'{"224x224 crop":<28} {np.mean(res["crop"]):>21.3f}')
    print(f'{"flow warp of one anchor":<28} {np.mean(res["warp"]):>21.3f}')


if __name__ == '__main__':
    main()
