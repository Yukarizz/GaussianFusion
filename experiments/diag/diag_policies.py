"""Compare anchor policies for temporal interpolation: flicker vs fidelity.

demo_fusion.py slides the anchor pair by 1-2 source frames every output frame
(interval=4), so the model is re-conditioned on a different input set while tau
also jumps.  This measures that against smoother scheduling policies on the same
clip, reporting both temporal smoothness and per-frame PSNR against the real
intermediate frames.

Policies
  demo4   interval=4, exactly what demo_fusion.py does
  center2 anchor distance 2, kept centred on the target -> tau stays near 0.5
  fixed   one anchor pair (0, last), tau 0..1 in 1/10 steps

Usage: python diag_policies.py --model save/run_h_v2/best.pth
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


def load_model(path, cfg_path, dev):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    ck = torch.load(path, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def d1(seq):
    return float(np.mean([(seq[i] - seq[i - 1]).abs().mean().item()
                          for i in range(1, len(seq))]))


def flick(seq):
    return float(np.mean([(seq[i] - 0.5 * (seq[i - 1] + seq[i + 1])).abs().mean().item()
                          for i in range(1, len(seq) - 1)]))


def sched_demo(n, interval, factor=2):
    out = []
    poss = [i + s / factor for i in range(n - 1) for s in range(factor)] + [float(n - 1)]
    for p in poss:
        iv = min(max(1, interval), n - 1)
        left = max(0, min(int(round(p - iv / 2.0)), n - 1 - iv))
        out.append((p, left, left + iv))
    return out


def sched_center(n, dist, factor=2):
    out = []
    poss = [i + s / factor for i in range(n - 1) for s in range(factor)] + [float(n - 1)]
    half = dist / 2.0
    for p in poss:
        left = int(round(p - half))
        left = max(0, min(left, n - 1 - dist))
        out.append((p, left, left + dist))
    return out


def sched_fixed(n, steps=10):
    return [(i / steps, 0, n - 1) for i in range(steps + 1)]


def run(model, vis, ir, sched, dev):
    outs, psnrs = [], []
    with torch.inference_mode():
        for p, l, r in sched:
            tau = max(0.0, min(1.0, (p - l) / max(1, r - l)))
            o = model(vis[l], ir[l], vis[r], ir[r], scale=(1.0, 1.0),
                      tau=torch.tensor([tau], device=dev)).clamp(0, 1)
            outs.append(o[0].cpu())
            gi = int(round(p))
            if abs(p - gi) < 1e-6 and 0 <= gi < len(vis):
                t = vis[gi][0].cpu()
                psnrs.append((-10 * torch.log10(((o[0].cpu() - t) ** 2).mean() + 1e-8)).item())
    return outs, psnrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--videos', default='0114_1551,0114_1609,1208_1717')
    ap.add_argument('--start', type=int, default=520)
    ap.add_argument('--nframes', type=int, default=13)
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
        if len(files) < 5:
            print(f'skip {video}: too few frames')
            continue
        vis = [to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        ir = [to_t(Image.open(idir / f.name).convert('RGB')).unsqueeze(0).to(dev) for f in files]
        n = len(files)
        gt_int = [v[0].cpu() for v in vis]

        print(f'\n=== {video}  frames {args.start}..{args.start + n - 1} ===')
        print(f'  GT sequence (integer frames only): d1={d1(gt_int):.5f} '
              f'flick={flick(gt_int):.5f}   <- natural motion, half density')
        hdr = f'  {"policy":<12} {"n":>4} {"d1":>9} {"flick":>9} {"d1/GT":>7} {"PSNR":>7}'
        print(hdr)
        print('  ' + '-' * (len(hdr) - 2))
        for name, sched in (('demo4', sched_demo(n, 4)),
                            ('center2', sched_center(n, 2)),
                            ('center4', sched_center(n, 4)),
                            ('fixed', sched_fixed(n))):
            outs, ps = run(model, vis, ir, sched, dev)
            # normalise d1 against GT at the same temporal density
            dens = 0.5 if name != 'fixed' else 0.1
            print(f'  {name:<12} {len(outs):>4} {d1(outs):>9.5f} {flick(outs):>9.5f} '
                  f'{d1(outs) / (d1(gt_int) * dens):>7.2f} '
                  f'{(np.mean(ps) if ps else float("nan")):>7.2f}')


if __name__ == '__main__':
    main()
