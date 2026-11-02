"""Zoom on the moving car of the worst clip: vis0 | vis1 | GT | blend | model | target.

Crops a window around the fastest-moving region so the failure mode (ghost /
smear / missing object) is visible at pixel level.

Usage: python diag_car_zoom.py --model save/run_tc_v1/epoch_20.pth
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

import torch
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='save/run_tc_v1/epoch_20.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--video', default='1207_1712')
    ap.add_argument('--left', type=int, default=449)
    ap.add_argument('--interval', type=int, default=8)
    ap.add_argument('--win', type=int, default=160)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', default='save/car_zoom.png')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    model = load_model(args.model, args.config, device)

    vis_root = Path(args.data_root) / 'visible_Enhance' / args.video
    ir_root = Path(args.data_root) / 'infrared_Enhance' / args.video
    vfiles = sorted(vis_root.glob('*.png'))
    f0 = vfiles[args.left]
    f1 = vfiles[args.left + args.interval]
    fg = vfiles[args.left + args.interval // 2]

    to_t = transforms.ToTensor()
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
    vis0, vis1 = ld(f0), ld(f1)
    ir0 = ld(ir_root / f0.name)
    ir1 = ld(ir_root / f1.name)
    gt = ld(fg)
    ir_gt = ld(ir_root / fg.name)
    blend = (0.5 * vis0 + 0.5 * vis1).clamp(0, 1)
    tgt = fusion_target_of(gt, ir_gt)

    tau_t = torch.tensor([0.5], dtype=torch.float32, device=device)
    with torch.inference_mode():
        out = model(vis0, ir0, vis1, ir1, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)

    # centroid of the fastest-moving pixels (compare GT with blend)
    d = (gt - blend).abs().mean(dim=1, keepdim=True)[0, 0]
    H, W = d.shape
    k = max(1, int(H * W * 0.002))
    flat_idx = torch.topk(d.flatten(), k).indices
    ys, xs = flat_idx // W, flat_idx % W
    cy, cx = int(ys.float().mean()), int(xs.float().mean())

    hw = args.win // 2
    y0 = max(0, min(H - args.win, cy - hw))
    x0 = max(0, min(W - args.win, cx - hw))
    print(f'window y0={y0} x0={x0} size={args.win} (centroid {cy},{cx})')

    cols = [vis0, vis1, gt, blend, out, tgt]
    names = ['vis0', 'vis1', 'GT', 'blend', 'model', 'target']
    crops = []
    for c in cols:
        crops.append(c[:, :, y0:y0 + args.win, x0:x0 + args.win])

    # upscale 3x for visibility
    big = [torch.nn.functional.interpolate(c, scale_factor=3, mode='nearest')[0] for c in crops]
    grid = torch.cat(big, dim=2)
    save_image(grid, args.out, nrow=1, padding=4)
    print('columns: ' + ' | '.join(names))
    print(f'saved -> {args.out}  ({grid.shape[1]}x{grid.shape[2]})')

    # per-column PSNR vs GT inside the crop, to see who wins locally
    g = crops[2]
    def ps(a, b):
        return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()
    print()
    for n, c in zip(names, crops):
        if n in ('GT',):
            continue
        print(f'  crop {n:<7} ->GT {ps(c, g):6.3f} dB')


if __name__ == '__main__':
    main()
