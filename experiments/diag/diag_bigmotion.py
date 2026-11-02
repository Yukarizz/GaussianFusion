"""Pick the largest-motion test pairs and dump anchors | GT | blend | model.

This is the direct test of the alpha-blending / double-exposure problem: with a
large inter-anchor displacement a naive temporal blend leaves two ghost copies
of the moving object, while a correct interpolation produces exactly one.

Usage:
  python diag_bigmotion.py --model save/run_h_v2/best.pth --n 4 --out save/bigmotion.png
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
from torchvision.utils import save_image

import kornia


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def fusion_target_of(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(path, cfg_path, device):
    import models
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(device)
    ck = torch.load(path, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--interval', type=int, default=8)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default='save/bigmotion.png')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    model = load_model(args.model, args.config, device)

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    videos = sorted(d.name for d in vis_root.iterdir()
                    if d.is_dir() and (ir_root / d.name).is_dir())
    to_t = transforms.ToTensor()

    # ---- pass 1: find the largest-motion anchor pairs
    cand = []
    for video in videos:
        files = sorted((vis_root / video).glob('*.png'))
        names = {p.name for p in (ir_root / video).glob('*.png')}
        if len(files) <= args.interval + 2:
            continue
        for _ in range(6):
            left = int(np.random.randint(0, len(files) - args.interval - 2))
            f0, f1 = files[left], files[left + args.interval]
            if f0.name not in names or f1.name not in names:
                continue
            a = to_t(Image.open(f0).convert('RGB')).unsqueeze(0)
            b = to_t(Image.open(f1).convert('RGB')).unsqueeze(0)
            cand.append(((b - a).abs().mean().item(), video, left, f0.name, f1.name))
    cand.sort(reverse=True)
    print('top motion candidates:')
    for c in cand[:args.n]:
        print(f'  motion={c[0]:.4f}  {c[1]}  {c[3]}..{c[4]}')

    rows, info = [], []
    for motion, video, left, n0, n1 in cand[:args.n]:
        files = sorted((vis_root / video).glob('*.png'))
        names = [p.name for p in files]
        k = args.interval // 2
        fg = files[left + k]
        if fg.name not in names:
            continue
        vis0 = to_t(Image.open(vis_root / video / n0).convert('RGB')).unsqueeze(0).to(device)
        vis1 = to_t(Image.open(vis_root / video / n1).convert('RGB')).unsqueeze(0).to(device)
        ir0 = to_t(Image.open(ir_root / video / n0).convert('RGB')).unsqueeze(0).to(device)
        ir1 = to_t(Image.open(ir_root / video / n1).convert('RGB')).unsqueeze(0).to(device)
        gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(device)
        # real intermediate IR frame (not a blend of the anchors)
        ir_gt = to_t(Image.open(ir_root / video / fg.name).convert('RGB')
                     ).unsqueeze(0).to(device)
        tgt = fusion_target_of(gt, ir_gt)

        tau_t = torch.tensor([0.5], dtype=torch.float32, device=device)
        with torch.inference_mode():
            out = model(vis0, ir0, vis1, ir1, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
        blend = (0.5 * vis0 + 0.5 * vis1).clamp(0, 1)

        rows.append(torch.cat([vis0[0].cpu(), vis1[0].cpu(), gt[0].cpu(),
                               blend[0].cpu(), out[0].cpu(), tgt[0].cpu()], dim=2))
        info.append((video, n0, n1, motion, psnr(out, gt), psnr(blend, gt), psnr(out, tgt)))

    save_image(torch.cat(rows, dim=1), args.out, nrow=1)

    print(f'\n{"video":<12} {"frames":<22} {"motion":>7} | {"model->GT":>9} | '
          f'{"blend->GT":>9} | {"model->tgt":>9}')
    for r in info:
        print(f'{r[0]:<12} {r[1][:6]}..{r[2][:6]}        {r[3]:>7.4f} | '
              f'{r[4]:>9.3f} | {r[5]:>9.3f} | {r[6]:>9.3f}')
    print(f'\ncolumns: vis0 | vis1 | GT | blend | model | fusion_target')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
