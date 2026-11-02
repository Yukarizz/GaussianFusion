"""Render a slow-motion clip: every output frame is the midpoint of (k-1, k+1).

Because the midpoint has a real frame of its own, each output frame carries a
ground truth, so the three panels are directly comparable. Streams raw BGR into
the ffmpeg bundled with imageio-ffmpeg so the result is H.264 / yuv420p and
plays in a browser.

  python experiments/diag/render_clip.py --clip 1230_1154 --start 340 --n 48 \
      --out save/vid_bus.mp4
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')

import cv2
import imageio_ffmpeg
import kornia
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
PANEL = (640, 480)
GAP = 6


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def to_bgr(x):
    a = (x.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True)
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--gap', type=int, default=8,
                    help='endpoint separation; the midpoint is a real frame at any even gap')
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cfg', default='configs/train/train-m3svd-irmid.yaml')
    ap.add_argument('--ckpt', default='save/run_reg_v1/best.pth')
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.cfg))
    m = models.make(cfg['model']).to(dev)
    m.load_state_dict(load_sd(a.ckpt), strict=False)
    m.eval()

    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    vf = sorted((VID / a.clip).glob('*.png'))
    tau = torch.tensor([0.5], device=dev)

    W = PANEL[0] * 3 + GAP * 2
    H = PANEL[1]
    raw = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
         '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
         '-r', str(a.fps), '-i', '-',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
         '-movflags', '+faststart', a.out],
        stdin=subprocess.PIPE)

    acc = {'blend': [], 'ours': []}
    labels = [('blend  two frames averaged', (150, 150, 150)),
              ('ours  maxY(aux_vis, ir_mid)', (125, 200, 170)),
              ('ground truth', (90, 130, 240))]

    h = a.gap // 2
    for k in range(a.start + 1, a.start + 1 + a.n):
        va0, vb0 = ld(vf[k - h]), ld(vf[k + h])
        ia0, ib0 = ld(IRDIR / a.clip / vf[k - h].name), ld(IRDIR / a.clip / vf[k + h].name)
        g_, ig = ld(vf[k]), ld(IRDIR / a.clip / vf[k].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * va0 + 0.5 * vb0, 0.5 * ia0 + 0.5 * ib0)
            y = m(va0, ia0, vb0, ib0, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            pb, po = psnr(blend, T), psnr(y, T)
        acc['blend'].append(pb)
        acc['ours'].append(po)

        tiles = [(to_bgr(blend), 'PSNR %.2f' % pb),
                 (to_bgr(y), 'PSNR %.2f' % po),
                 (to_bgr(T), '')]
        canvas = np.zeros((H, W, 3), np.uint8)
        for i, (img, sc) in enumerate(tiles):
            x0 = i * (PANEL[0] + GAP)
            canvas[:, x0:x0 + PANEL[0]] = img
            bar = canvas[0:46, x0:x0 + PANEL[0]]
            canvas[0:46, x0:x0 + PANEL[0]] = (bar * 0.25).astype(np.uint8)
            cv2.putText(canvas, labels[i][0], (x0 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, labels[i][1], 1, cv2.LINE_AA)
            cv2.putText(canvas, sc + '   frame %d' % k, (x0 + 10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.44, (230, 230, 230), 1, cv2.LINE_AA)
        raw.stdin.write(canvas.tobytes())
        if (k - a.start) % 12 == 0:
            print('  %d/%d  blend %.2f  ours %.2f' % (k - a.start, a.n, pb, po), flush=True)

    raw.stdin.close()
    raw.wait()
    nb = len(acc['blend'])
    print('%s  n=%d  blend %.2f  ours %.2f  delta %+.2f'
          % (a.out, nb, sum(acc['blend']) / nb, sum(acc['ours']) / nb,
             sum(acc['ours']) / nb - sum(acc['blend']) / nb))
    Path(a.out.replace('.mp4', '.json')).write_text(json.dumps(acc, indent=1))


if __name__ == '__main__':
    main()
