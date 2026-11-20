"""Zoom the model output to pixel level next to average/mask/GT, and separate
"structural error" from "global photometric offset" -- because a 4 dB PSNR gap
can be caused entirely by a uniform gain/offset, which the eye ignores.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

D = os.path.join(GF, 'data/M3SVD/test')
OUT = os.path.join(GF, 'results_viz/zoomcheck')
os.makedirs(OUT, exist_ok=True)
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def t(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def np_img(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def yy(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def aff(a, b):
    """Best global gain+offset taking `a` onto `b`:  b ~ g*a + o."""
    A = np.stack([a.ravel(), np.ones(a.size)], 1)
    sol, *_ = np.linalg.lstsq(A, b.ravel(), rcond=None)
    return float(sol[0]), float(sol[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--a0', type=int, default=393)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--ckpt', default='save/run_r51/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-r51train.yaml')
    ap.add_argument('--box', default='250,15,330,95', help='x0,y0,x1,y1 of the moto')
    ap.add_argument('--zoom', type=int, default=7)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()
    s, a0 = args.scene, args.a0
    a1, tm = a0 + args.gap, a0 + args.gap // 2
    tau = (tm - a0) / float(a1 - a0)

    v0, v1 = t(path(s, 'vis', a0), dev), t(path(s, 'vis', a1), dev)
    i0, i1 = t(path(s, 'ir', a0), dev), t(path(s, 'ir', a1), dev)
    with torch.inference_mode():
        pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
        f01, f10 = model.rife(v0, v1, torch.full((1,), tau, device=dev))
        mk = model.rife(v0, v1, torch.full((1,), tau, device=dev), return_mask=True)[-1]
        if01, if10 = model.rife(i0, i1, torch.full((1,), tau, device=dev))
        w0 = np_img(flow_warp(v0, -tt * f01))
        wn = np_img(flow_warp(v1, -((1 - tt) * f10)))
        ia0 = np_img(flow_warp(i0, -tt * if01))
        ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
    mm = np_img(mk)
    imgs = {
        'warp(V0)': w0,
        'warp(VN)': wn,
        'average': 0.5 * (w0 + wn),
        'mask': mm * w0 + (1 - mm) * wn,
        'model': np_img(pred),
    }
    g = arr(path(s, 'vis', tm))
    v0n, v1n = arr(path(s, 'vis', a0)), arr(path(s, 'vis', a1))

    x0, y0, x1, y1 = [int(v) for v in args.box.split(',')]
    gc = yy(g[y0:y1, x0:x1])

    print('=== photometric separation (whole frame) ===')
    print('%-9s %8s %8s %8s %8s %8s %8s' % ('', 'PSNR', 'PSNR_aff',
                                            'gain', 'offset', 'dY', 'lap'))
    lapf = lambda z: float((4 * z[1:-1, 1:-1] - z[:-2, 1:-1] - z[2:, 1:-1]
                            - z[1:-1, :-2] - z[1:-1, 2:]).var())
    for k, im in imgs.items():
        a, b = yy(im), yy(g)
        ga, go = aff(a, b)
        fixed = np.clip(ga * a + go, 0, 1)
        print('%-9s %8.2f %8.2f %8.3f %+8.3f %+8.4f %8.5f' % (
            k, psnr(a, b), psnr(fixed, b), ga, go, a.mean() - b.mean(), lapf(a)))
    print('%-9s %8s %8s %8s %8s %+8.4f %8.5f' % (
        'GT', '-', '-', '-', '-', 0.0, lapf(yy(g))))

    # ---- pixel-level zoom strip ----
    keys = ['warp(V0)', 'warp(VN)', 'average', 'mask', 'model']
    z = args.zoom
    tiles = []
    gl = yy(g)
    for k in keys + ['GT']:
        src = gl if k == 'GT' else yy(imgs[k])
        cc = src[y0:y1, x0:x1]
        rgb = np.repeat(cc[..., None], 3, -1)
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        tiles.append(im.resize((im.width * z, im.height * z), Image.LANCZOS))

    from PIL import ImageDraw
    W, H = tiles[0].size
    pad = 26
    sheet = Image.new('RGB', (W * len(tiles), H + pad), 'white')
    dr = ImageDraw.Draw(sheet)
    for i, (k, til) in enumerate(zip(keys + ['GT'], tiles)):
        sheet.paste(til, (i * W, pad))
        val = psnr(yy(imgs[k][y0:y1, x0:x1]), gc) if k != 'GT' else float('nan')
        lab = '%s  %.2f dB' % (k, val) if k != 'GT' else 'GT'
        dr.text((i * W + 6, 7), lab, fill=(0, 0, 0))
        dr.line([(i * W, pad), (i * W, H + pad)], fill=(200, 200, 200))
    p = os.path.join(OUT, '%s_%d_zoom%d.png' % (s, a0, z))
    sheet.save(p)
    print('\nzoom -> %s   box %s  x%d' % (p, args.box, z))

    # ---- ghost detector: two-peak test on the strongest edge ----
    print('\n=== ghost test: horizontal profile across the moto rear edge ===')
    row = (y0 + y1) // 2
    for k in keys + ['GT']:
        src = g if k == 'GT' else imgs[k]
        prof = yy(src[row, x0:x1])
        gx = np.abs(np.diff(prof))
        top = np.argsort(gx)[-4:][::-1]
        print('  %-9s strongest |dx| at %s   peak ratio %.2f' % (
            k, ', '.join('x+%d:%.3f' % (i, gx[i]) for i in top),
            gx[top[0]] / max(gx[top[1:]].mean(), 1e-6)))


    # ---- global shift search: is the PSNR gap an alignment artefact? ----
    print('\n=== best integer shift, whole frame (R=%d) ===' % 4)
    print('%-9s %8s %10s %10s %8s' % ('', 'zero', 'best', 'shift', 'gain'))
    for k in keys:
        a, b = yy(imgs[k]), yy(g)
        best, bs = -1e9, (0, 0)
        H, W = a.shape
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                ay = np.roll(np.roll(a, dy, 0), dx, 1)
                aa, bb = ay[4:-4, 4:-4], b[4:-4, 4:-4]
                v = psnr(aa, bb)
                if v > best:
                    best, bs = v, (dy, dx)
        print('%-9s %8.2f %10.2f  (%+d,%+d) %+8.2f' % (
            k, psnr(a, b), best, bs[0], bs[1], best - psnr(a, b)))


if __name__ == '__main__':
    main()
