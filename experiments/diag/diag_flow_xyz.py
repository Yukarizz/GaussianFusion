"""Inference-only ablation: does driving Gaussian centers with optical flow
(flow_driven_xyz) place the moving object at the right intermediate position?

The paper-aligned path forbids it (flow is only used to build F_tau, never to
displace xyz), but the measurements say the feature-space route leaves the
object smeared: in the motion region a plain warp of one anchor (|err| 0.254)
beats the trained model (~0.278). This switches the existing branch on without
any retraining, so it is a free read on whether the direction is worth a
finetune.

Usage: python diag_flow_xyz.py --model save/run_tc_v1/epoch_20.pth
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
import kornia

SEGS = [('1207_1712', 449), ('0115_1834', 224), ('0114_1551', 380),
        ('0114_1609', 814), ('0112_1732', 212)]
INTERVAL = 8


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


def fusion_target_of(vis, ir):
    vy = kornia.color.rgb_to_ycbcr(vis)
    iy = kornia.color.rgb_to_ycbcr(ir)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(path, cfg_path, device, overrides):
    import models
    cfg = yaml.safe_load(open(cfg_path))
    args = dict(cfg['model']['args'])
    args.update(overrides)
    m = models.make({'name': cfg['model']['name'], 'args': args}).to(device)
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
    ap.add_argument('--gpu', default='1')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    to_t = transforms.ToTensor()

    vis_root = Path(args.data_root) / 'visible_Enhance'
    ir_root = Path(args.data_root) / 'infrared_Enhance'
    samples = []
    for video, left in SEGS:
        vf = sorted((vis_root / video).glob('*.png'))
        if len(vf) <= left + INTERVAL + 1:
            continue
        inames = {p.name for p in (ir_root / video).glob('*.png')}
        f0, f1, fg = vf[left], vf[left + INTERVAL], vf[left + INTERVAL // 2]
        if not {f0.name, f1.name, fg.name} <= inames:
            continue
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)
        s = dict(video=video, vis0=ld(f0), vis1=ld(f1), gt=ld(fg),
                 ir0=ld(ir_root / video / f0.name), ir1=ld(ir_root / video / f1.name))
        s['blend'] = (0.5 * s['vis0'] + 0.5 * s['vis1']).clamp(0, 1)
        d = (s['gt'] - s['blend']).abs().mean(dim=1, keepdim=True)
        s['mask'] = d > torch.quantile(d.flatten(), 0.95)
        samples.append(s)
        print(f'loaded {video} {f0.stem}..{f1.stem}')

    tau = torch.tensor([0.5], device=device)
    ARMS = [('paper (flow_driven_xyz=False)', {}),
            ('flow xyz (True)', {'flow_driven_xyz': True})]
    hdr = f'{"arm":<32} {"video":<12} {"->GT":>7} {"->blend":>8} {"ghost%":>7}'
    print('\n' + hdr)
    print('-' * len(hdr))
    for name, ov in ARMS:
        m = load_model(args.model, args.config, device, ov)
        gs, ps, es = [], [], []
        for s in samples:
            with torch.inference_mode():
                out = m(s['vis0'], s['ir0'], s['vis1'], s['ir1'],
                        scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            mk = s['mask']
            e_gt = (out - s['gt']).abs().mean(dim=1, keepdim=True)
            e_bl = (out - s['blend']).abs().mean(dim=1, keepdim=True)
            ghost = (e_bl < e_gt)[mk].float().mean().item() * 100
            gs.append(ghost)
            ps.append(psnr(out, s['gt']))
            es.append(e_gt[mk].mean().item())
            print(f'{name:<32} {s["video"]:<12} {ps[-1]:>7.3f} '
                  f'{e_gt[mk].mean().item():>8.4f} {ghost:>6.1f}%')
        print(f'{"  >> mean":<32} {"":<12} {np.mean(ps):>7.3f} '
              f'{np.mean(es):>8.4f} {np.mean(gs):>6.1f}%')
        print('-' * len(hdr))
        del m
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
