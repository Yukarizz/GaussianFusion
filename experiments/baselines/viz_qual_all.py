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

Layout: two rows per scene.  The first draws the full frame and boxes the window
the second row enlarges, so the reader can see where the argument is made.

Only the motion PSNR is printed, inside the image, bottom right, and the motion
region is the top 10% of |tau*f01| (the table's column uses the top quartile, so
these per-frame numbers are stricter and not comparable to that column).
Full-frame PSNR is the wrong number for this figure: on a 640x480 frame the
methods are within a tenth of a dB overall while the structures differ visibly,
because the frame is mostly static sky, road and wall.

Every baseline is shown in its strongest form: official output plus the oracle
linear recalibration y -> ay+b fitted on the target.  Chroma is shared (every
panel takes the CbCr of the visible frame at t) so colour cannot carry any part
of the comparison; all metrics in this paper are luma-only anyway.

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
from matplotlib.gridspec import GridSpec

from baselines_m3svd import build
from demo_fusion import load_model
from eval_tau import arr, maxy_y, path as dpath, psnr, y_np
from univf_m3svd import UniVF, luma

to_t = T.ToTensor()
# scene, t, label, crop (y0, x0, h, w).  The crop is chosen by hand on the
# structure the task is about -- the bus window frames, the hose nozzle, the
# walking pedestrians -- not by a motion-energy heuristic, which reliably lands
# on empty sky or a dark window.
CASES = [('1230_1154', 102, 'bus', (330, 320, 135, 180)),
         ('0118_1803', 678, 'smoke', (120, 230, 135, 180)),
         ('0115_1834', 222, 'night crowd', (250, 200, 135, 180))]
COLS = ['GT', 'CDDFuse', 'EMMA', 'DCEvo', 'UniVF', 'floor', 'ours']
OUT = 'results_viz/paper/qual_all.png'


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


def tag(ax, txt):
    """Number inside the image: a title above the panel competes with the row
    above it and is read as that row's number."""
    ax.text(0.965, 0.05, txt, transform=ax.transAxes, fontsize=5.0, color='w',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.22', fc='k', ec='none', alpha=0.55))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--out', default=OUT)
    # Columns to omit.  'floor' is our own ablative baseline, not a comparison
    # method, so it is dropped from the figure of record and its three numbers
    # are quoted in the text instead.
    ap.add_argument('--drop', default='')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    drop = {c for c in args.drop.split(',') if c}
    cols = [c for c in COLS if c not in drop]
    dev = 'cuda'

    m = load_model(args.ckpt, args.cfg, dev).eval()
    bl = {n: build(n, dev) for n in args.methods.split(',') if n}
    uv = UniVF(dev)
    print('%-12s %4s %6s  %s' % ('scene', 't', 'mot px',
                                 ''.join('%14s' % c for c in cols)))

    rows = []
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
            f01, _ = m.rife(v0, v1, torch.full((1,), 0.5, device=dev))
            mag = (0.5 * f01).norm(dim=1)[0].float().cpu().numpy()
        # moving pixels: the top 10% of |tau*f01| from the frozen interpolator.
        # Stricter than Table 1's top quartile -- the figure is about the pixels
        # that actually move, and 25% of a mostly static frame drags the number
        # back towards the full-frame one.
        msk = mag >= float(np.quantile(mag, 0.90))

        g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
        chroma = Image.open(dpath(s, 'vis', tm)).convert('RGB')
        size = (g.shape[1], g.shape[0])

        lum = {'GT': g,
               'floor': y_np(np_img(floor)),
               'ours': y_np(np_img(out))}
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
        pm = {k: (None if k == 'GT' else psnr(lum[k][msk], g[msk])) for k in lum}
        pf = {k: (None if k == 'GT' else psnr(lum[k], g)) for k in lum}
        rows.append(dict(note=note, t=tm, rgb=rgb, pm=pm, pf=pf, box=cbox, mag=mag))
        print('%-12s %4d %6.1f  %s' % (s, tm, np.median(mag),
                                       ''.join('%14s' % ('-' if pm[k] is None else
                                                         '%.2f/%.2f' % (pf[k], pm[k]))
                                               for k in cols)))

    # --------------------------------------------------------------- the figure
    # two image rows per scene plus a thin spacer, so the three scenes read as
    # blocks and the crop row is visibly attached to the frame above it
    hr = []
    for i in range(len(rows)):
        hr += [1.0, 1.0] + ([0.20] if i < len(rows) - 1 else [])
    fig = plt.figure(figsize=(7.0, 4.05))
    gs = GridSpec(len(hr), len(cols), figure=fig, height_ratios=hr,
                  left=0.075, right=0.995, top=0.925, bottom=0.010,
                  wspace=0.045, hspace=0.10)

    for i, d in enumerate(rows):
        r0 = 3 * i
        y0, x0, h, w = d['box']
        for c, name in enumerate(cols):
            a = fig.add_subplot(gs[r0, c])
            a.imshow(d['rgb'][name])
            a.add_patch(plt.Rectangle((x0, y0), w, h, fill=False,
                                      edgecolor='#ffd35a', lw=0.7))
            if d['pm'][name] is not None:
                tag(a, '%.2f' % d['pm'][name])
            if i == 0:
                a.set_title('UniVF$^\\dagger$' if name == 'UniVF' else name,
                            fontsize=5.8, pad=3)
            a.set_xticks([])
            a.set_yticks([])
            if c == 0:
                a.text(-0.035, 0.5, '%s\n$t{=}%d$' % (d['note'], d['t']),
                       transform=a.transAxes, fontsize=5.5, rotation=0,
                       ha='right', va='center', linespacing=1.3)

            b = fig.add_subplot(gs[r0 + 1, c])
            b.imshow(d['rgb'][name][y0:y0 + h, x0:x0 + w])
            # no number here: it is the same number, and the enlarged row is for
            # looking at structure, not for reading a score twice
            b.set_xticks([])
            b.set_yticks([])
            if c == 0:
                b.text(-0.035, 0.5, '$\\times3.5$', transform=b.transAxes,
                       fontsize=5.5, rotation=0, ha='right', va='center')

    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)
    print('panels print motion-region PSNR; our margin over the floor there: '
          '%+.2f .. %+.2f dB'
          % (min(r['pm']['ours'] - r['pm']['floor'] for r in rows),
             max(r['pm']['ours'] - r['pm']['floor'] for r in rows)))


if __name__ == '__main__':
    main()
