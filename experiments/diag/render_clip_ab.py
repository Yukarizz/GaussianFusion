"""Four-panel comparison clip: naive blend | Gaussian render | maxY regression | GT.

Both models live in one process; OVERFIT_REGRESS_OUT is flipped right before each
forward so the regression checkpoint is scored on its own output path.

  python experiments/diag/render_clip_ab.py --clip 1230_1154 --start 340 \
      --n 48 --out save/vid_bus_ab.mp4
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ['OVERFIT_REGRESS_OUT'] = '0'
sys.path.insert(0, '.')

import cv2
import imageio_ffmpeg
import kornia
import numpy as np
import torch
import torch.nn.functional as F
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
LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=dev)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def sharp(x):
    return float(F.conv2d(luma(x), LAP.view(1, 1, 3, 3), padding=1).var()) * 1000.0


def ghost_coef(out, T, blend, frac=0.10):
    e, d = luma(out) - luma(T), luma(blend) - luma(T)
    thr = torch.quantile(d.abs().flatten(), 1.0 - frac)
    m = d.abs() >= thr
    return float((e[m] * d[m]).sum() / ((d[m] ** 2).sum() + 1e-12))


def to_bgr(x):
    a = (x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def run(m, reg, *args, **kw):
    os.environ['OVERFIT_REGRESS_OUT'] = '1' if reg else '0'
    y = m(*args, **kw)
    return (y[0] if isinstance(y, tuple) else y).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True)
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cfg', default='configs/train/train-m3svd-gauss.yaml')
    ap.add_argument('--cfg_reg', default='configs/train/train-m3svd-rife.yaml')
    ap.add_argument('--yhf', action='store_true',
                    help='third panel = same gauss ckpt with y_hard_fuse on')
    ap.add_argument('--ckpt_gauss', default='save/run_gauss_v1/best.pth')
    ap.add_argument('--ckpt_reg', default='save/run_reg_v1/best.pth')
    a = ap.parse_args()

    # Two instances: res_anchor_gauss changes the anchor fed to the aux
    # decoders, so the regression checkpoint must be built from its own config.
    cfg = yaml.safe_load(open(a.cfg))
    m = models.make(cfg['model']).to(dev)
    r = m.load_state_dict(load_sd(a.ckpt_gauss), strict=False)
    print('gauss ckpt missing', len(r.missing_keys), r.missing_keys[:3])
    m.eval()
    cfgr = yaml.safe_load(open(a.cfg_reg))
    mr = None if a.yhf else models.make(cfgr['model']).to(dev)
    if mr is not None:
        rr = mr.load_state_dict(load_sd(a.ckpt_reg), strict=False)
        print('reg ckpt missing', len(rr.missing_keys), rr.missing_keys[:3])
        mr.eval()

    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    vf = sorted((VID / a.clip).glob('*.png'))
    tau = torch.tensor([0.5], device=dev)

    W = PANEL[0] * 4 + GAP * 3
    H = PANEL[1]
    raw = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
         '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H),
         '-r', str(a.fps), '-i', '-',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
         '-movflags', '+faststart', a.out],
        stdin=subprocess.PIPE)

    if a.yhf:
        labels = [('naive blend', (150, 150, 150)),
                  ('gauss render', (125, 200, 170)),
                  ('gauss + Y hard fuse', (110, 220, 210)),
                  ('ground truth', (90, 130, 240))]
    else:
        labels = [('naive blend', (150, 150, 150)),
                  ('gauss render (new)', (125, 200, 170)),
                  ('maxY regress (26.80)', (150, 170, 240)),
                  ('ground truth', (90, 130, 240))]

    tags = ('blend', 'gauss', 'yhf') if a.yhf else ('blend', 'gauss', 'reg')
    acc = {t: [] for t in tags}
    accs = {t: [] for t in tags}
    accg = {t: [] for t in tags}

    h = a.gap // 2
    for k in range(a.start + 1, a.start + 1 + a.n):
        va0, vb0 = ld(vf[k - h]), ld(vf[k + h])
        ia0, ib0 = ld(IRDIR / a.clip / vf[k - h].name), ld(IRDIR / a.clip / vf[k + h].name)
        g_, ig = ld(vf[k]), ld(IRDIR / a.clip / vf[k].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * va0 + 0.5 * vb0, 0.5 * ia0 + 0.5 * ib0)
            args = (va0, ia0, vb0, ib0)
            m.y_hard_fuse = False
            yg = run(m, False, *args, scale=(1.0, 1.0), tau=tau)
            if a.yhf:
                m.y_hard_fuse = True
                yr = run(m, False, *args, scale=(1.0, 1.0), tau=tau)
                m.y_hard_fuse = False
            else:
                yr = run(mr, True, *args, scale=(1.0, 1.0), tau=tau)
            st = max(sharp(T), 1e-9)
            for tag, im in zip(tags, (blend, yg, yr)):
                acc[tag].append(psnr(im, T))
                accs[tag].append(sharp(im) / st)
                accg[tag].append(ghost_coef(im, T, blend))
        pb, pg, pr = acc['blend'][-1], acc['gauss'][-1], acc[tags[2]][-1]

        tiles = [to_bgr(blend), to_bgr(yg), to_bgr(yr), to_bgr(T)]
        scores = ['PSNR %.2f' % pb,
                  'PSNR %.2f  sharp %.2f' % (pg, accs['gauss'][-1]),
                  'PSNR %.2f  sharp %.2f' % (pr, accs[tags[2]][-1]), '']
        canvas = np.zeros((H, W, 3), np.uint8)
        for i, (img, sc) in enumerate(zip(tiles, scores)):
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
            print('  %d/%d  blend %.2f  gauss %.2f  %s %.2f'
                  % (k - a.start, a.n, pb, pg, tags[2], pr), flush=True)

    raw.stdin.close()
    raw.wait()
    n = len(acc['blend'])
    print('\n%s  n=%d' % (a.out, n))
    for tag in tags:
        print('  %-6s PSNR %6.2f  sharp %.2f  ghost %5.3f'
              % (tag, sum(acc[tag]) / n, sum(accs[tag]) / n, sum(accg[tag]) / n))
    Path(a.out.replace('.mp4', '.json')).write_text(
        json.dumps(dict(psnr=acc, sharp=accs, ghost=accg), indent=1))


if __name__ == '__main__':
    main()
