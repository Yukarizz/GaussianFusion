"""Make a comparison MP4 for a moving-object clip: baseline vs temporal smoothing.

Produces, for the same fused frame sequence:
  <out>_baseline.mp4     demo_fusion scheduling, no post-processing
  <out>_smooth3.mp4      3-tap temporal filter (0.25 / 0.5 / 0.25)
  <out>_sbs.mp4          both side by side (left = baseline, right = smoothed)
  <out>_slow.mp4         baseline at half speed for close inspection

and prints flicker statistics for each variant so the effect is not just visual.

Usage:
  python make_compare_clip.py --model save/run_h_v2/best.pth \
      --video 0111_1753 --start 1 --seconds 3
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

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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


def write_mp4(frames, path, fps):
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(np.array(f.crop((0, 0, w, h))), cv2.COLOR_RGB2BGR))
    vw.release()


def blur(x, sigma=1.0):
    r = int(3 * sigma)
    ax = torch.arange(-r, r + 1, device=x.device).float()
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), padding=(r, 0), groups=3)
    return F.conv2d(x, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), padding=(0, r), groups=3)


def report(name, seq):
    a = torch.stack(seq)                       # [T,3,H,W]
    tstd = a.std(dim=0).mean().item()
    d1 = float(np.mean([(seq[i] - seq[i - 1]).abs().mean().item() for i in range(1, len(seq))]))
    fk = float(np.mean([(seq[i] - 0.5 * (seq[i - 1] + seq[i + 1])).abs().mean().item()
                        for i in range(1, len(seq) - 1)]))
    hf = [(s - blur(s)).std().item() for s in seq]
    gf = float(np.mean([abs(hf[i] - hf[i - 1]) for i in range(1, len(hf))]))
    print(f'  {name:<12} temporal std={tstd:.5f}  d1={d1:.5f}  curvature={fk:.5f}  '
          f'grain flicker={gf:.5f}')
    return tstd, d1, fk, gf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--config', default='configs/train/train-m3svd-fusion.yaml')
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--video', default='0111_1753')
    ap.add_argument('--start', type=int, default=1)
    ap.add_argument('--seconds', type=float, default=3.0)
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--interp', type=int, default=2)
    ap.add_argument('--interval', type=int, default=4)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default='save/car_clip/car')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    dev = torch.device('cuda')
    model = load_model(args.model, args.config, dev)
    to_t = transforms.ToTensor()

    vdir = Path(args.data_root) / 'visible_Enhance' / args.video
    idir = Path(args.data_root) / 'infrared_Enhance' / args.video
    n_src = int(round(args.seconds * args.fps))
    files = sorted(vdir.glob('*.png'))[args.start: args.start + n_src]
    vis = [to_t(Image.open(f).convert('RGB')).unsqueeze(0).to(dev) for f in files]
    ir = [to_t(Image.open(idir / f.name).convert('RGB')).unsqueeze(0).to(dev) for f in files]
    n = len(files)
    print(f'{args.video}: {n} source frames, interp x{args.interp} -> '
          f'{(n - 1) * args.interp + 1} output frames')

    poss = []
    for i in range(n - 1):
        for s in range(args.interp):
            poss.append(i + s / args.interp)
    poss.append(float(n - 1))

    outs = []
    with torch.inference_mode():
        for p in poss:
            iv = min(args.interval, n - 1)
            left = max(0, min(int(round(p - iv / 2.0)), n - 1 - iv))
            right = left + iv
            tau = max(0.0, min(1.0, (p - left) / iv))
            o = model(vis[left], ir[left], vis[right], ir[right],
                      scale=(1.0, 1.0), tau=torch.tensor([tau], device=dev)).clamp(0, 1)
            outs.append(o[0])

    # 3-tap temporal filter (0.25, 0.5, 0.25)
    sm = []
    for i in range(len(outs)):
        lo, hi = max(0, i - 1), min(len(outs) - 1, i + 1)
        sm.append((0.25 * outs[lo] + 0.5 * outs[i] + 0.25 * outs[hi]).clamp(0, 1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps_out = args.fps * args.interp

    def pil(seq):
        return [transforms.ToPILImage()(s.detach().clamp(0, 1).cpu()) for s in seq]

    print('\nflicker statistics:')
    report('baseline', outs)
    report('smooth3', sm)

    write_mp4(pil(outs), f'{out}_baseline.mp4', fps_out)
    write_mp4(pil(sm), f'{out}_smooth3.mp4', fps_out)
    write_mp4(pil(outs), f'{out}_slow.mp4', fps_out / 2)

    # side by side
    sbs = []
    for a, b in zip(pil(outs), pil(sm)):
        c = Image.new('RGB', (a.width * 2 + 8, a.height), (20, 20, 20))
        c.paste(a, (0, 0))
        c.paste(b, (a.width + 8, 0))
        sbs.append(c)
    write_mp4(sbs, f'{out}_sbs.mp4', fps_out)

    # original reference at source rate
    write_mp4([transforms.ToPILImage()(v[0].cpu()) for v in vis], f'{out}_reference.mp4', args.fps)

    print(f'\nwrote {out}_baseline.mp4 / _smooth3.mp4 / _sbs.mp4 / _slow.mp4 / _reference.mp4 '
          f'(@{fps_out:g} fps)')


if __name__ == '__main__':
    main()
