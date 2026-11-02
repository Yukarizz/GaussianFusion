"""Side-by-side dump: anchors | GT | fusion target | model | blend | error maps.

Answers the question "is the model faithfully hitting the fusion target, or is it
inventing artifacts?"  The fusion target (Y = max(Y_vis, Y_ir)) is the exact
supervision the model was trained against, so it is the fairest reference.

Usage:
  python diag_fusion_gap.py --model save/run_h_v2/best.pth --n 6 --out save/gap.png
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

import kornia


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


def err_map(a, b, boost=4.0):
    d = (a - b).abs().mean(1, keepdim=True).repeat(1, 3, 1, 1)
    return (d * boost).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default='save/gap.png')
    ap.add_argument('--min_motion', type=float, default=0.012)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    model = load_model(args.model, args.config, device)
    np.random.seed(1)

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    videos = sorted(d.name for d in vis_root.iterdir()
                    if d.is_dir() and (ir_root / d.name).is_dir())
    to_t = transforms.ToTensor()
    rows, logs = [], []

    for video in videos:
        if len(rows) >= args.n:
            break
        files = sorted((vis_root / video).glob('*.png'))
        names = {p.name for p in (ir_root / video).glob('*.png')}
        if len(files) <= args.interval + 2:
            continue
        for _ in range(3):
            left = int(np.random.randint(0, len(files) - args.interval - 2))
            k = args.interval // 2
            tau = 0.5
            f0, f1, fg = files[left], files[left + args.interval], files[left + k]
            if f0.name not in names or f1.name not in names or fg.name not in names:
                continue
            vis0 = to_t(Image.open(f0).convert('RGB')).unsqueeze(0).to(device)
            vis1 = to_t(Image.open(f1).convert('RGB')).unsqueeze(0).to(device)
            ir0 = to_t(Image.open(ir_root / video / f0.name).convert('RGB')).unsqueeze(0).to(device)
            ir1 = to_t(Image.open(ir_root / video / f1.name).convert('RGB')).unsqueeze(0).to(device)
            gt = to_t(Image.open(fg).convert('RGB')).unsqueeze(0).to(device)
            # real intermediate IR frame -> the target the model was trained on
            ir_gt = to_t(Image.open(ir_root / video / fg.name).convert('RGB')
                         ).unsqueeze(0).to(device)
            tgt = fusion_target_of(gt, ir_gt)

            if (vis1 - vis0).abs().mean().item() < args.min_motion:
                continue

            tau_t = torch.tensor([tau], dtype=torch.float32, device=device)
            with torch.inference_mode():
                out = model(vis0, ir0, vis1, ir1, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
            blend = (0.5 * vis0 + 0.5 * vis1).clamp(0, 1)

            rows.append(torch.cat([
                vis0[0].cpu(), vis1[0].cpu(), ir0[0].cpu(), gt[0].cpu(), tgt[0].cpu(),
                out[0].cpu(), blend[0].cpu(),
                err_map(out, tgt)[0].cpu(), err_map(out, gt)[0].cpu(),
            ], dim=2))
            logs.append(f'{video} [{f0.name}..{f1.name}] tau={tau}')
            break

    save_image(torch.cat(rows, dim=1), args.out, nrow=1)
    print('\n'.join(logs))
    print(f'saved {len(rows)} rows -> {args.out}')
    print('columns: vis0 | vis1 | ir0 | GT | fusion_target | model | blend | '
          '|model-target| |model-GT|')


if __name__ == '__main__':
    main()
