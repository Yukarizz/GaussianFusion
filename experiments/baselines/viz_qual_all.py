"""All comparison methods on the same frames, at the same timestamp.

The timestamp convention is fixed by the task: pick the frame t we want to
*look at*, then take whatever anchors each method needs around it.

    ours            anchors t-4, t+4, tau=0.5                 (never sees t)
    CDDFuse/EMMA/
    DCEvo           fuse(t-4), fuse(t+4) -> frozen flow to t   (never sees t)
                    i.e. fusion first, interpolation second
    UniVF           5 consecutive frames t-2..t+2, take the    (sees t: it is a
                    middle of its 3 outputs                    video fusor)
    floor           max-Y fusion of the two warps: the row the
                    task is scored against

The single-image methods enter the temporal problem exactly the way Table 1
scores them: they are handed frames, never a timestamp, and interpolation to tau
happens on their *fused* outputs rather than on the raw inputs.  UniVF cannot be
put in that group at all -- to emit frame t it has to be given frame t -- so its
column is marked with a dagger and it belongs with the "sees the true frame"
rows of the table.

Every baseline is shown in its strongest form: official output plus the oracle
linear recalibration y -> ay+b fitted on the target, which is the most any
post-processing can contribute.  Chroma is shared (every panel takes the CbCr of
the visible frame at t) so colour cannot carry any part of the comparison; all
metrics in this paper are luma-only anyway.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/viz_qual_all.py
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy import ndimage as ndi

from baselines_m3svd import build
from demo_fusion import load_model
from eval_tau import arr, maxy_y, path as dpath, psnr, y_np
from univf_m3svd import UniVF, luma

to_t = T.ToTensor()
# scene, t, label, crop (y0, x0, h, w).  The crop is chosen by hand on the
# structure the task is about -- the bus door, the hose nozzle, the crowd -- not
# by a motion-energy heuristic, which reliably lands on empty sky or a window.
CASES = [('1230_1154', 357, 'bus', (215, 300, 135, 180)),
         ('0118_1803', 301, 'smoke', (260, 200, 135, 180)),
         ('0115_1834', 305, 'night crowd', (280, 270, 135, 180))]
OUT = 'results_viz/paper/qual_all.png'
OUT_ZOOM = 'results_viz/paper/qual_zoom.png'


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def lsq(y, g):
    """Oracle affine y -> ay+b in luma.  Nothing structural, pure calibration."""
    shp = np.shape(g)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    gv = np.asarray(g, dtype=np.float64).reshape(-1)
    A = np.stack([yv, np.ones_like(yv)], 1)
    coef, *_ = np.linalg.lstsq(A, gv, rcond=None)
    return (A @ coef).reshape(shp), coef


def colour(y, chroma, size):
    """Put luma y under a shared chroma so every panel is colourised once."""
    ycc = chroma.convert('YCbCr').resize(size, Image.BICUBIC)
    _, cb, cr = ycc.split()
    yy = Image.fromarray((np.clip(y, 0, 1) * 255).round().astype(np.uint8), 'L')
    return np.asarray(Image.merge('YCbCr', (yy, cb, cr)).convert('RGB'))


def to3(y, dev):
    t = torch.from_numpy(np.ascontiguousarray(y))[None, None].float().to(dev)
    return t.repeat(1, 3, 1, 1)


def anchor_tile(imgs):
    """2x2 montage: [V(a) I(a); V(b) I(b)] -- the four inputs, nothing else."""
    top = np.concatenate([imgs[0], imgs[1]], axis=1)
    bot = np.concatenate([imgs[2], imgs[3]], axis=1)
    return np.concatenate([top, bot], axis=0)


def crop_box(mag, h=170, w=230):
    """Window with the most motion energy, not the single peak pixel."""
    score = ndi.uniform_filter(mag.astype(np.float32), max(h, w))
    y, x = np.unravel_index(np.argmax(score), score.shape)
    y0 = int(np.clip(y - h // 2, 0, mag.shape[0] - h))
    x0 = int(np.clip(x - w // 2, 0, mag.shape[1] - w))
    return y0, x0, h, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--out-zoom', default=OUT_ZOOM)
    args = ap.parse_args()
    for p in (args.out, args.out_zoom):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    dev = 'cuda'

    m = load_model(args.ckpt, args.cfg, dev).eval()
    bl = {n: build(n, dev) for n in args.methods.split(',') if n}
    uv = UniVF(dev)
    order = ['GT'] + [b.name for b in bl.values()] + ['UniVF', 'floor', 'ours']

    rows = []
    print('%-12s %4s %6s  %s' % ('scene', 't', 'motion',
                                 ''.join('%10s' % n for n in order)))
    for s, tm, note, cbox in CASES:
        a0, a1 = tm - args.gap // 2, tm + args.gap // 2

        def tp(mod, i):
            sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
            return to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

        v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)
        m.arm_flow_selfsup()
        with torch.inference_mode():
            out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
            floor = m._warp_base.float().clamp(0, 1)
            mag = (0.5 * m._flow_cache[0]).norm(dim=1)[0].float().cpu().numpy()
        g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
        chroma = Image.open(dpath(s, 'vis', tm)).convert('RGB')
        size = (g.shape[1], g.shape[0])

        lum = {'GT': g,
               'floor': y_np(np_img(floor)),
               'ours': y_np(np_img(out))}
        # single-image fusors: fuse at both anchors, then interpolate the results
        for k, fn in bl.items():
            Fa = fn(y_np(arr(dpath(s, 'vis', a0))), y_np(arr(dpath(s, 'ir', a0))))
            Fb = fn(y_np(arr(dpath(s, 'vis', a1))), y_np(arr(dpath(s, 'ir', a1))))
            with torch.inference_mode():
                _, _, mid = m.rife(to3(Fa, dev), to3(Fb, dev),
                                   torch.full((1,), 0.5, device=dev),
                                   return_image=True)
            ym, _ = lsq(mid[0, 0].float().cpu().numpy(), g)
            lum[fn.name] = np.clip(ym, 0, 1)
        yu, _ = lsq(luma(uv.window(s, tm)), g)
        lum['UniVF'] = np.clip(yu, 0, 1)

        rgb = {k: colour(v, chroma, size) for k, v in lum.items()}
        rgb['inputs'] = anchor_tile([np_img(v0), np_img(i0), np_img(v1), np_img(i1)])
        p = {k: (None if k == 'GT' else psnr(lum[k], g)) for k in lum}
        rows.append(dict(scene=s, note=note, t=tm, mag=mag, rgb=rgb, psnr=p,
                         box=cbox))
        print('%-12s %4d %6.1f  %s' % (s, tm, np.median(mag),
                                       ''.join('%10s' % ('-' if p[k] is None
                                                         else '%.2f' % p[k])
                                               for k in order)))

    # ---------------------------------------------------------------- figure 1
    names = ['inputs'] + order
    fig, ax = plt.subplots(len(rows), len(names),
                           figsize=(7.0, 1.02 * len(rows) + 0.36))
    for r, d in enumerate(rows):
        for c, n in enumerate(names):
            a = ax[r, c]
            a.imshow(d['rgb'][n])
            if n == 'inputs':
                for lx, ly, lab in ((0.03, 0.97, '$V$'), (0.53, 0.97, '$I$'),
                                    (0.03, 0.47, '$V$'), (0.53, 0.47, '$I$')):
                    a.text(lx, ly, lab, transform=a.transAxes, fontsize=5, color='w',
                           va='top', ha='left',
                           bbox=dict(boxstyle='square,pad=0.05', fc='k',
                                     ec='none', alpha=0.45))
            v = d['psnr'].get(n)
            num = '' if v is None else ('%.2f dB' % v)
            if r == 0:
                head = {'GT': 'GT (max-$Y$)', 'floor': 'warp floor',
                        'ours': 'ours'}.get(n, n)
                head = 'UniVF$^\\dagger$' if n == 'UniVF' else head
                if n == 'inputs':
                    head = 'inputs\n$t\\!-\\!%d$ | $t\\!+\\!%d$' % (args.gap // 2,
                                                                  args.gap // 2)
                a.set_title('%s\n%s' % (head, num) if num else head, fontsize=5.5, pad=3)
            else:
                a.set_title(num, fontsize=5.8, pad=2)
            a.set_xticks([])
            a.set_yticks([])
        ax[r, 0].text(-0.03, 0.5, '%s\n$t{=}%d$\n%.1f px'
                      % (d['note'], d['t'], np.median(d['mag'])),
                      transform=ax[r, 0].transAxes, fontsize=5.8, rotation=0,
                      ha='right', va='center', linespacing=1.35)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.885, bottom=0.012,
                        wspace=0.045, hspace=0.16)
    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)

    # ---------------------------------------------------------------- figure 2
    # the same frames, one 230x170 window around the largest motion, panels 2.2x
    # larger: at 0.87 in wide the full frames cannot settle an edge-structure
    # argument, which is the only difference there is to see here.
    zn = ['GT', 'CDDFuse', 'EMMA', 'DCEvo', 'UniVF', 'ours']
    fig, ax = plt.subplots(len(rows), len(zn), figsize=(7.0, 1.24 * len(rows) + 0.34))
    for r, d in enumerate(rows):
        y0, x0, h, w = d['box']
        for c, n in enumerate(zn):
            a = ax[r, c]
            a.imshow(d['rgb'][n][y0:y0 + h, x0:x0 + w])
            v = d['psnr'].get(n)
            num = '' if v is None else ('%.2f dB' % v)
            if r == 0:
                head = 'UniVF$^\\dagger$' if n == 'UniVF' else (
                    'GT (max-$Y$)' if n == 'GT' else n)
                a.set_title('%s\n%s' % (head, num) if num else head, fontsize=6, pad=3)
            else:
                a.set_title(num, fontsize=6, pad=2)
            a.set_xticks([])
            a.set_yticks([])
        ax[r, 0].text(-0.03, 0.5, '%s\n$t{=}%d$' % (d['note'], d['t']),
                      transform=ax[r, 0].transAxes, fontsize=6, rotation=0,
                      ha='right', va='center', linespacing=1.3)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.012,
                        wspace=0.04, hspace=0.13)
    fig.savefig(args.out_zoom, dpi=300)
    print('wrote', args.out_zoom)


if __name__ == '__main__':
    main()
