"""Is the ghosting inherited from the frozen optical flow?

The temporal cross-attention warps both endpoint features to time tau with
SpyNet flow, then fuses them with a forward-backward consistency mask.  If the
flow is wrong on a fast object, both warped copies land in the wrong place and
you get a translucent double instead of one solid object.

This measures, on the moving-SUV clip at tau=0.5:
  PSNR(warp(vis0), GT)   pure flow warp of the first anchor
  PSNR(warp(vis1), GT)   pure flow warp of the second anchor
  PSNR(blend, GT)        0.5/0.5 average of the anchors
  PSNR(model, GT)        the network output

If the flow warps are clearly better than the model, the ghosting is added by
the model and not inherited from the flow.

Usage: python diag_flow_quality.py --model save/run_h_v2/best.pth --video 0112_1732 --start 172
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
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--interval', type=int, default=4)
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

    acc = {'warp0': [], 'warp1': [], 'blend': [], 'model': []}
    for i in range(args.n):
        b = args.start + i * N
        f0, f1, fg = files[b], files[b + N], files[b + N // 2]
        vis0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(dev)
        vis1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(dev)
        ir0 = to_t(Image.open(idir / f0.name).convert('RGB')).unsqueeze(0).to(dev)
        ir1 = to_t(Image.open(idir / f1.name).convert('RGB')).unsqueeze(0).to(dev)
        gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(dev)

        with torch.no_grad():
            f01 = model.spynet(vis0, vis1)
            f10 = model.spynet(vis1, vis0)
            w0 = flow_warp(vis0, -0.5 * f01)
            w1 = flow_warp(vis1, -0.5 * f10)
            o = model(vis0, ir0, vis1, ir1, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        acc['warp0'].append(psnr(w0, gt))
        acc['warp1'].append(psnr(w1, gt))
        acc['blend'].append(psnr((0.5 * vis0 + 0.5 * vis1).clamp(0, 1), gt))
        acc['model'].append(psnr(o, gt))

    print(f'{args.video}  tau=0.5, interval={N}, n={args.n}')
    print(f'{"method":<22} {"PSNR->GT":>9}')
    print('-' * 33)
    for k, label in (('warp0', 'flow warp anchor0'), ('warp1', 'flow warp anchor1'),
                     ('blend', 'alpha blend'), ('model', 'model output')):
        print(f'{label:<22} {np.mean(acc[k]):>9.3f}')
    print('\n(if both warps beat the model, the model adds the ghosting itself)')


if __name__ == '__main__':
    main()
