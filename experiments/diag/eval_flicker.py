"""Temporal stability measured as excess motion, and shown as a heat map.

Every frame is rendered the way the model is actually deployed: its own pair of
anchors (k-h, k+h), so consecutive output frames come from different Gaussian
sets -- the arrangement in which flicker appears. Two checkpoints are rendered
in the same pass so every comparison is paired.

Four numbers per clip, all in Y units:

  err        |Y(F) - Y(T)|           how wrong a frame is
  dF         |Y(F_k) - Y(F_k-1)|     how much the output changes
  dT         |Y(T_k) - Y(T_k-1)|     how much the scene really changes
  excess     dF - dT                 the part of the output's change the scene
             does not ask for. A faithful render moves exactly like its target
             and scores 0; ghosting and shimmer are this excess.
  dR         |R_k - R_k-1| with R = F - T, the change of the error itself.
             dR ~ err means the error is white in time: not a fixed bias but
             re-drawn every frame, which is what the eye reads as flicker.

The video puts the two renders side by side with their amplified frame-to-frame
differences beside them, so the numbers can be checked by eye.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '0')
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


def ftgt(v, i):
    vy = kornia.color.rgb_to_ycbcr(v)
    t = torch.max(vy[:, 0:1], i[:, 0:1])
    return kornia.color.ycbcr_to_rgb(torch.cat([t, vy[:, 1:]], dim=1)).clamp(0, 1)


def y_of(x):
    return kornia.color.rgb_to_ycbcr(x)[:, 0:1]


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def to_bgr(x):
    a = (x.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def text(img, s, colour):
    cv2.putText(img, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', default='1230_1154:340,0117_1620:80',
                    help='clip:start,clip:start')
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--gap', type=int, default=2)
    ap.add_argument('--cfg', default='configs/train/train-m3svd-yhf480x3.yaml')
    ap.add_argument('--ckpt_a', default='save/run_gauss_v1/best.pth')
    ap.add_argument('--ckpt_b', default='')
    ap.add_argument('--label_a', default='A')
    ap.add_argument('--label_b', default='B')
    ap.add_argument('--gain', type=float, default=5.0)
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--out', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.cfg))
    arms = []
    for tag, ck, lab in (('A', a.ckpt_a, a.label_a), ('B', a.ckpt_b, a.label_b)):
        if not ck:
            continue
        m = models.make(cfg['model']).to(dev)
        m.load_state_dict(load_sd(ck), strict=False)
        m.eval()
        arms.append((tag, lab, m))
    if not arms:
        raise SystemExit('no checkpoint')

    tau = torch.tensor([0.5], device=dev)
    h = a.gap // 2
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

    writer = None
    if a.out and len(arms) == 2:
        W, H = PANEL[0] * 4 + 6 * 3, PANEL[1]
        writer = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
             '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
             '-r', str(a.fps), '-i', '-',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
             '-movflags', '+faststart', a.out],
            stdin=subprocess.PIPE)

    summary = {}
    for spec in a.clips.split(','):
        clip, start = spec.rsplit(':', 1)
        start = int(start)
        vf = sorted((VID / clip).glob('*.png'))
        stats = {tag: {'err': [], 'dF': [], 'dR': []} for tag, _, _ in arms}
        dT = []
        prev = {}

        for k in range(start + 1, start + 1 + a.n):
            if k - h < 0 or k + h >= len(vf):
                break
            va, vb = ld(vf[k - h]), ld(vf[k + h])
            ia, ib = ld(IRDIR / clip / vf[k - h].name), ld(IRDIR / clip / vf[k + h].name)
            g_, ig = ld(vf[k]), ld(IRDIR / clip / vf[k].name)

            with torch.inference_mode():
                T = ftgt(g_, ig)
                yT = y_of(T)
                if 'yT' in prev:
                    dT.append(float((yT - prev['yT']).abs().mean()))
                prev['yT'] = yT

                out, diff = {}, {}
                for tag, lab, m in arms:
                    y = m(va, ia, vb, ib, scale=(1.0, 1.0), tau=tau)
                    y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
                    yY = y_of(y)
                    r = yY - yT
                    stats[tag]['err'].append(float(r.abs().mean()))
                    if tag in prev:
                        d = (yY - prev[tag]).abs()
                        diff[tag] = d
                        stats[tag]['dF'].append(float(d.mean()))
                        stats[tag]['dR'].append(float((r - prev[tag + '_r']).abs().mean()))
                    prev[tag], prev[tag + '_r'] = yY, r
                    out[tag] = y

            if writer is not None:
                ta, tb = arms[0][0], arms[1][0]
                tiles = [text(to_bgr(out[ta]), arms[0][1], (120, 200, 255)),
                         text(to_bgr(out[tb]), arms[1][1], (120, 255, 180))]
                for tag in (ta, tb):
                    d = diff.get(tag)
                    img = (np.zeros((PANEL[1], PANEL[0], 3), np.uint8) if d is None
                           else to_bgr((d / a.gain).clamp(0, 1).repeat(1, 3, 1)))
                    tiles.append(text(img, '%s  |dF| x%.0f' % (tag, a.gain), (200, 200, 200)))
                writer.stdin.write(np.hstack(tiles).tobytes())

        row = {}
        dt = float(np.mean(dT)) if dT else float('nan')
        for tag, lab, _ in arms:
            e = float(np.mean(stats[tag]['err']))
            df = float(np.mean(stats[tag]['dF']))
            dr = float(np.mean(stats[tag]['dR']))
            row[tag] = dict(err=e, dF=df, dT=dt, excess=df - dt, dR=dr,
                            ratio=dr / (e + 1e-8))
        summary[clip] = row
        print('%-10s  scene change dT %.4f' % (clip, dt))
        for tag, lab, _ in arms:
            r = row[tag]
            print('   %-3s err %.4f  dF %.4f  excess %+.4f  dR %.4f  dR/err %.2f'
                  % (lab, r['err'], r['dF'], r['excess'], r['dR'], r['ratio']))

    if writer is not None:
        writer.stdin.close()
        writer.wait()
        print('wrote', a.out)
    if a.json:
        json.dump(summary, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
