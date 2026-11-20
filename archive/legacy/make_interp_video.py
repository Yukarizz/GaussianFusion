"""Synthesise an interpolation video for one anchor pair.

Fix the two anchors (a0, a1), sweep tau from 0 to 1, and write an mp4 where every
frame is a 2x2 comparison:

    +----------------+----------------+
    | GT (nearest t) | model          |
    +----------------+----------------+
    | maxY(rife)     | maxY(avg)      |
    +----------------+----------------+

Numbers are only printed on frames whose tau lands exactly on a real frame
(tau = j/gap), because that is the only place where a PSNR against GT is
well defined.  In-between frames show the tau itself instead of a bogus number.

Usage
  python make_interp_video.py --scene 1230_1154 --a0 365 --gap 8
  python make_interp_video.py --scene 0111_1716 --a0 72  --gap 8 --fps 8 --steps 64
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                             # noqa: E402
from models.gaussian_fusion import flow_warp                   # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def np_img(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def maxy(vis, ir):
    yv = y_np(vis)
    yi = y_np(ir)
    out = vis.copy()
    out += (np.maximum(yv, yi) - yv)[..., None]
    return out


def u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def font(sz):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


CW, CH = 480, 360          # cell size
CT = 22                    # caption strip above each cell
TOP = 46
BOT = 58
GRID = (18, 18, 22)
FG = (238, 238, 240)
ACC = (110, 220, 150)
DIM = (150, 150, 158)


def build(scene, a0, gap, steps, fps, ckpt, cfg, out_path, tag, dump=False):
    dev = 'cuda'
    model = load_model(ckpt, cfg, dev).eval()
    model.arm_flow_selfsup()

    a1 = a0 + gap
    v0, v1 = tensor(path(scene, 'vis', a0), dev), tensor(path(scene, 'vis', a1), dev)
    i0, i1 = tensor(path(scene, 'ir', a0), dev), tensor(path(scene, 'ir', a1), dev)

    # GT for every integer offset inside [a0, a1]: colour to display, luma to score
    gt_rgb, gt_y = {}, {}
    for j in range(gap + 1):
        vis, ir = arr(path(scene, 'vis', a0 + j)), arr(path(scene, 'ir', a0 + j))
        gt_rgb[j] = maxy(vis, ir)
        gt_y[j] = y_np(gt_rgb[j])

    W, H = CW * 2, TOP + (CH + CT) * 2 + BOT
    f_top, f_cap, f_sub = font(19), font(15), font(13)
    frames = []

    for k in range(steps + 1):
        tau = k / float(steps)
        tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
        with torch.inference_mode():
            # _flow_cache is written only by an *armed* forward and then disarmed,
            # so without re-arming every frame every tau would reuse frame 0's flow.
            model.arm_flow_selfsup()
            pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                              model._flow_cache[2])
            w0 = flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype)))
            wn = flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype)))
            t1 = torch.full((1,), tau, device=dev)
            rr = model.rife(v0, v1, t1, return_mask=True, return_image=True)
            im = rr[3] if len(rr) == 4 else rr[-1]
            if01, if10 = model.rife(i0, i1, t1)
            ia0 = np_img(flow_warp(i0, -tt * if01))
            ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))

        avg = 0.5 * (np_img(w0) + np_img(wn))
        rife_img = np_img(im)
        cand = {
            'model': np_img(pred),
            'maxY(rife)': maxy(rife_img, 0.5 * (ia0 + ia1)),
            'maxY(avg)': maxy(avg, 0.5 * (ia0 + ia1)),
        }
        if dump and abs(tau - 0.5) < 1e-6:
            d = os.path.join(GF, 'results_viz/video/dump')
            os.makedirs(d, exist_ok=True)
            for nm, x in (('avg', avg), ('ira', 0.5 * (ia0 + ia1)),
                          ('maxyavg', cand['maxY(avg)']), ('maxyrife',
                                                           cand['maxY(rife)'])):
                Image.fromarray(u8(x)).save(os.path.join(d, '%s_%s.png' % (nm, scene)))
        jf = tau * gap
        j = int(round(jf))
        exact = abs(jf - j) < 1e-6
        gt = gt_rgb[j]

        cv = Image.new('RGB', (W, H), GRID)
        dr = ImageDraw.Draw(cv)

        dr.text((16, 12), '%s   a0=%d  a1=%d  gap=%d  |  %s'
                % (scene, a0, a1, gap, tag), font=f_top, fill=FG)
        dr.text((W - 200, 14), 'tau %.3f   step %d/%d' % (tau, k, steps),
                font=f_cap, fill=ACC)

        panels = [
            ('GT  t=%d%s' % (a0 + j, '' if exact else '  (nearest)'), gt, None, FG),
            ('model', cand['model'], 'model', ACC),
            ('maxY(rife)', cand['maxY(rife)'], 'maxY(rife)', DIM),
            ('maxY(avg)', cand['maxY(avg)'], 'maxY(avg)', DIM),
        ]

        for idx, (cap, img, key, col) in enumerate(panels):
            r, c = divmod(idx, 2)
            x = c * CW
            y = TOP + r * (CH + CT)
            dr.text((x + 8, y + 3), cap, font=f_cap, fill=col)
            if key is not None:
                if exact:
                    p = psnr(y_np(img), gt_y[j])
                    dr.text((x + CW - 96, y + 4), '%.2f dB' % p, font=f_cap, fill=col)
                else:
                    dr.text((x + CW - 96, y + 4), 'tau %.2f' % tau, font=f_cap,
                            fill=DIM)
            cell = Image.fromarray(u8(img)).resize((CW, CH), Image.LANCZOS)
            cv.paste(cell, (x, y + CT))
            dr.rectangle([x, y + CT, x + CW - 1, y + CT + CH - 1],
                         outline=(60, 60, 68))

        by = TOP + (CH + CT) * 2 + 12
        dr.rectangle([16, by, W - 16, by + 6], fill=(40, 40, 46))
        dr.rectangle([16, by, 16 + int((W - 32) * tau), by + 6], fill=ACC)
        dr.text((16, by + 15),
                'scores only on frames whose tau lands on a real frame '
                '(every %d steps)' % max(1, steps // gap),
                font=f_sub, fill=DIM)

        frames.append(np.asarray(cv))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Encode through a PNG sequence + an explicit CRF.  imageio's default mp4
    # bitrate is low enough that fine texture (bare branches, text edges) turns
    # into speckle that has nothing to do with the model.
    import shutil
    import subprocess
    import imageio_ffmpeg
    tmp = os.path.join(GF, 'results_viz/video', '_seq_%s_%d' % (scene, a0))
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(tmp, '%05d.png' % i))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-framerate', str(fps),
           '-i', os.path.join(tmp, '%05d.png'),
           '-c:v', 'libx264', '-crf', '16', '-preset', 'slow',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out_path]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    mb = os.path.getsize(out_path) / 1e6
    print('wrote %s   %d frames  %dx%d  %.1f s  %.1f MB'
          % (out_path, len(frames), W, H, len(frames) / float(fps), mb))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--a0', type=int, required=True)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--steps', type=int, default=48)
    ap.add_argument('--fps', type=int, default=6)
    ap.add_argument('--ckpt', default='save/run_base/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base.yaml')
    ap.add_argument('--out', default='')
    ap.add_argument('--dump', action='store_true')
    args = ap.parse_args()
    tag = os.path.basename(os.path.dirname(args.ckpt)) + '_' + \
        os.path.splitext(os.path.basename(args.ckpt))[0]
    out = args.out or os.path.join(GF, 'results_viz/video',
                                   '%s_%04d_%s.mp4' % (args.scene, args.a0, tag))
    build(args.scene, args.a0, args.gap, args.steps, args.fps,
          args.ckpt, args.config, out, tag, dump=args.dump)
