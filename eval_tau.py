"""One protocol, one table, one picture -- the evaluation entry point.

Every number quoted so far came from a different diag_*.py with its own crop,
its own tau and its own alignment, so r48/r50/r51 are not comparable and no
claim about "reaching the RIFE-warp baseline" can be checked.  This fixes the
protocol AND binds every number to the pixels it was computed on:

  frames      a0, tm = a0+GAP/2, a1 = a0+GAP, taken from N pairs per clip
  tau         (tm - a0) / (a1 - a0) = 0.5
  metric      PSNR / SSIM / lapvar on luma, plus the same restricted to the
              motion region (top quartile of |flow|), which is where every
              failure so far has lived -- a fixed door bbox only works for one
              clip, flow magnitude works for all of them.
  rows        five references and the model, evaluated in one pass:
                warp(V0)          single anchor, no blending
                warp(VN)
                average           the naive baseline: 0.5*warp(V0)+0.5*warp(VN)
                mask              RIFE's own blend weight
                maxY(avg)         naive baseline through the max-Y rule, i.e.
                                  exactly step 0 of warp_residual
                rife              RIFE's own regressed middle frame
                model             the checkpoint under test

  viz         for every pair, a 2x6 sheet: top row the images, bottom row their
              own |error|*GAIN maps, every panel titled with the number it
              corresponds to.  The green contour on the top row IS the motion
              region that `_mot` columns are averaged over, so the restricted
              numbers are never disembodied.  Plus a crop on the strongest
              motion and a summary bar chart.

Usage
  python eval_tau.py --pairs 3                        # table + pictures
  python eval_tau.py --pairs 3 --no-viz               # numbers only
  python eval_tau.py --ckpt save/run_base/best.pth \
                     --config configs/train/train-m3svd-base.yaml
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from skimage.metrics import structural_similarity as ssim

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from scipy import ndimage as ndi                                   # noqa: E402

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                        # noqa: E402
from models.gaussian_fusion import flow_warp              # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()
C_ACC = '#00e07a'
C_BAD = '#ff5a5a'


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


def lapvar(a):
    g = a
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def maxy(vis, ir):
    """Y from vis/ir max, chroma from vis. Mirrors model._maxy_fuse."""
    yv = 0.299 * vis[..., 0] + 0.587 * vis[..., 1] + 0.114 * vis[..., 2]
    yi = 0.299 * ir[..., 0] + 0.587 * ir[..., 1] + 0.114 * ir[..., 2]
    ym = np.maximum(yv, yi)
    out = vis.copy()
    d = ym - yv
    out += d[..., None]
    return out


def maxy_y(vis, ir):
    """Just the fused luma: max(Y_vis, Y_ir). This is the training target."""
    yv = 0.299 * vis[..., 0] + 0.587 * vis[..., 1] + 0.114 * vis[..., 2]
    yi = 0.299 * ir[..., 0] + 0.587 * ir[..., 1] + 0.114 * ir[..., 2]
    return np.maximum(yv, yi)


def metrics(im, g, mask):
    l1 = np.abs(im - g)
    return dict(psnr=psnr(im, g),
                ssim=float(ssim(g, im, data_range=1.0)),
                lap=lapvar(im),
                psnr_m=psnr(im[mask], g[mask]),
                l1_m=float(l1[mask].mean()))


# --------------------------------------------------------------------------
# visualization: every panel carries the number it produced
# --------------------------------------------------------------------------
def main_regions(msk, min_frac=0.0015):
    """The top-quartile |flow| mask is speckled; drawn raw it buries the image.
    Statistics still use the full mask -- this only decides what gets outlined,
    so the reader can see *where* the motion region actually is."""
    m = ndi.binary_closing(msk, np.ones((7, 7)))
    m = ndi.binary_opening(m, np.ones((5, 5)))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    keep = np.zeros_like(m)
    for i in range(1, n + 1):
        b = lab == i
        if b.sum() >= min_frac * msk.size:
            keep |= b
    return keep if keep.any() else m


def _outline(ax, msk, lw=0.8, alpha=0.75):
    if msk.sum() == 0:
        return
    ax.contour(msk.astype(np.float32), levels=[0.5], colors=C_ACC,
               linewidths=lw, alpha=alpha)


def _titled(ax, img, title, sub='', gray=False, msk=None, vmax=1.0,
            cmap=None, mark=None):
    if gray:
        ax.imshow(img, cmap=cmap or 'gray', vmin=0, vmax=vmax, interpolation='nearest')
    else:
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
    if msk is not None:
        _outline(ax, msk)
    if mark is not None:
        y0, x0, w = mark
        ax.add_patch(plt.Rectangle((x0, y0), w, w, fill=False,
                                   edgecolor='#ffd35a', linewidth=1.1, alpha=0.95))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7.6, pad=3)
    if sub:
        ax.set_xlabel(sub, fontsize=6.9, labelpad=1.5)


def _err_panel(ax, pred_y, g, msk, gain, name, vmax=0.4):
    e = np.abs(pred_y - g) * gain
    ax.imshow(np.clip(e, 0, vmax), cmap='inferno', vmin=0, vmax=vmax,
              interpolation='nearest')
    _outline(ax, msk)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('|%s - GT| x%g' % (name, gain), fontsize=7.0, pad=3)
    ax.set_xlabel('mean %.4f   mot %.4f' % (np.abs(pred_y - g).mean(),
                                            np.abs(pred_y - g)[msk].mean()),
                  fontsize=6.5, labelpad=1.5)


def viz_pair(scene, a0, tm, a1, tau, imgs, g, msk, mag, viz_dir, gain=4.0,
             gt_name='maxY'):
    keys = ['warp(V0)', 'warp(VN)', 'average', 'mask', 'model']
    reg = main_regions(msk)
    win = int(min(200, 0.32 * min(g.shape)))
    # crop the window with the most motion energy, not the single peak pixel
    score = ndi.uniform_filter((mag * msk).astype(np.float32), win)
    my, mx = np.unravel_index(np.argmax(score), score.shape)
    y0 = int(np.clip(my - win // 2, 0, max(g.shape[0] - win, 0)))
    x0 = int(np.clip(mx - win // 2, 0, max(g.shape[1] - win, 0)))
    mark = (y0, x0, win)

    fig, axes = plt.subplots(2, len(keys) + 1,
                             figsize=(2.05 * (len(keys) + 1), 4.35))
    for j, k in enumerate(keys + ['GT']):
        ax = axes[0, j]
        if k == 'GT':
            _titled(ax, g, 'GT %s  t=%d' % (gt_name, tm),
                    'gap %d  tau %.2f' % (a1 - a0, tau),
                    gray=True, msk=reg, mark=mark)
        else:
            r = metrics(y_np(imgs[k]), g, msk)
            _titled(ax, imgs[k], k,
                    'PSNR %.2f  mot %.2f  SSIM %.4f' % (r['psnr'], r['psnr_m'],
                                                        r['ssim']),
                    msk=reg, mark=mark)
        e = axes[1, j]
        if k == 'GT':
            e.imshow(msk.astype(np.float32), cmap='Greens', vmin=0, vmax=1,
                     interpolation='nearest')
            e.set_xticks([])
            e.set_yticks([])
            e.set_title('eval region (mot)', fontsize=7.0, pad=3)
            e.set_xlabel('top quartile |flow|: %.1f%% of px' % (100 * msk.mean()),
                         fontsize=6.5, labelpad=1.5)
            e.add_patch(plt.Rectangle((x0, y0), win, win, fill=False,
                                      edgecolor='#ffd35a', linewidth=1.1))
        else:
            _err_panel(e, y_np(imgs[k]), g, msk, gain, k)

    fig.suptitle('%s   a0=%d  tm=%d  a1=%d      green = motion region (numbers '
                 'above are computed on the full mask), yellow = crop'
                 % (scene, a0, tm, a1), fontsize=9.2, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    p = os.path.join(viz_dir, '%s_%04d.png' % (scene, a0))
    fig.savefig(p, dpi=150)
    plt.close(fig)

    # --- crop on the strongest motion -------------------------------------
    sub = {k: v[y0:y0 + win, x0:x0 + win] for k, v in imgs.items()}
    gc = g[y0:y0 + win, x0:x0 + win]
    mc = msk[y0:y0 + win, x0:x0 + win]
    if mc.sum() < 32:
        mc = np.ones_like(mc, bool)
    show = ['average', 'mask', 'model', 'GT']
    fig, axes = plt.subplots(2, len(show), figsize=(2.7 * len(show), 5.4))
    for j, k in enumerate(show):
        ax = axes[0, j]
        if k == 'GT':
            _titled(ax, gc, 'GT %s t=%d' % (gt_name, tm), 'crop %dx%d @(%d,%d)'
                    % (win, win, x0, y0), gray=True)
        else:
            r = metrics(y_np(sub[k]), gc, mc)
            _titled(ax, sub[k], k, 'crop PSNR %.2f  mot %.2f'
                    % (r['psnr'], r['psnr_m']))
        e = axes[1, j]
        if k == 'GT':
            e.axis('off')
            e.text(0.02, 0.55, 'crop placed on the\nstrongest motion\nenergy window',
                   fontsize=8, va='center')
            e.text(0.02, 0.22, 'PSNR here is crop-only,\nso it differs from the\n'
                               'sheet above (full frame).',
                   fontsize=7.2, va='center', color='#555')
        else:
            _err_panel(e, y_np(sub[k]), gc, mc, gain, k)
    fig.suptitle('%s  crop @(%d,%d)  %dx%d' % (scene, x0, y0, win, win), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(viz_dir, '%s_%04d_crop.png' % (scene, a0)), dpi=150)
    plt.close(fig)


def viz_summary(names, summary, tag, viz_dir, path_out):
    labels = [d['row'] for d in summary]
    vals = [d['psnr_mot'] for d in summary]
    base = [d for d in summary if d['row'] == 'average']
    b = base[0]['psnr_mot'] if base else max(vals)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(labels) + 1.25))
    cols = [C_ACC if v >= b else C_BAD for v in vals]
    for i, (lb, v, c) in enumerate(zip(labels, vals, cols)):
        if lb == 'average':
            c = '#4aa3ff'
        ax.barh(i, v, color=c, alpha=0.86, height=0.62)
        ax.text(v + 0.12, i, '%.2f  (%+.2f)' % (v, v - b), va='center', fontsize=7.6)
    ax.axvline(b, color='#4aa3ff', ls='--', lw=0.9)
    ax.text(b, len(labels) - 0.35, ' naive baseline %.2f' % b, fontsize=7,
            color='#4aa3ff', va='bottom')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('PSNR on motion region (dB)   higher = better', fontsize=8)
    ax.set_title('%s   motion-region PSNR  (fixed gap/tau protocol)' % tag,
                 fontsize=9.5)
    lo = min(vals) - 1.5
    ax.set_xlim(lo, max(vals) + 2.6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='x', alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(path_out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    # The active line is baseline + focus: the max-Y baseline with the three
    # task modules and the focus hint, no alpha override and no layer shift.
    # 30.659 / 0.9469 / 28.012 / 0.02848 on 30 clips x 3 pairs, gap 8, tau 0.5,
    # GT = max(Yvis,Yir).  The naive floor is maxY(avg) = 30.712, so this line
    # is 0.053 dB UNDER the floor and only wins on sharpness (0.02848 vs
    # 0.02699) -- state that every time the number is quoted.
    # base2 is still reachable: pass --ckpt save/run_base2/epoch_3.pth     #                                    --config configs/train/train-m3svd-base2.yaml
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--scenes', default='', help='comma list; empty = all')
    ap.add_argument('--out', default='')
    ap.add_argument('--viz-dir', default='')
    ap.add_argument('--no-viz', dest='viz', action='store_false')
    ap.add_argument('--viz-pairs', type=int, default=2,
                    help='how many pairs per clip get a picture (cost is disk, not time)')
    ap.add_argument('--gain', type=float, default=4.0, help='error map gain')
    ap.add_argument('--gt', default='maxy', choices=['maxy', 'vis'],
                    help='GT luma: maxy = max(Yvis,Yir) which is the TRAINING '
                         'target; vis = visible only (wrong for this task)')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    names = ['warp(V0)', 'warp(VN)', 'average', 'mask', 'maxY(avg)', 'rife',
             'maxY(rife)', 'model']
    acc = {n: [] for n in names}
    per_scene = []
    tag = (os.path.basename(os.path.dirname(args.ckpt)) + '_' +
           os.path.splitext(os.path.basename(args.ckpt))[0])
    viz_dir = args.viz_dir or os.path.join(GF, 'results_viz/eval_tau', tag)
    if args.viz:
        os.makedirs(viz_dir, exist_ok=True)

    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = [1 + int(round(k * room / max(args.pairs, 1)))
                  for k in range(args.pairs)]
        starts = sorted(set(min(a0, n - args.gap - 1) for a0 in starts))
        rows = []
        for pi, a0 in enumerate(starts):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            with torch.inference_mode():
                # _flow_cache is only written by an armed forward and is then
                # disarmed, so it must be re-armed for EVERY pair.  Without this
                # the 2nd..Nth pair silently reuse the 1st pair's flow, and
                # warp(V0)/warp(VN)/average/mask/maxY(avg) all go wrong.
                model.arm_flow_selfsup()
                pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                f01, f10 = model._flow_cache[0], model._flow_cache[1]
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                # The naive row is the frozen interpolator's warps and nothing
                # else.  It used to add the model's learned flow residual, which
                # made the floor a property of the checkpoint: two checkpoints
                # then had two different baselines and the margin was not
                # comparable across them.  The residual now enters the model
                # once, on the fused frame, so the baseline can be model-free.
                w0 = flow_warp(v0, -(tt * f01))
                wn = flow_warp(v1, -((1 - tt) * f10))
                t1 = torch.full((1,), tau, device=dev)
                f01, f10, mk, im = model.rife(v0, v1, t1, return_mask=True,
                                              return_image=True)
                if01, if10 = model.rife(i0, i1, t1)
                ia0 = np_img(flow_warp(i0, -tt * if01))
                ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
                mag = (tt * f01).norm(dim=1)[0].cpu().numpy()
            img = dict()
            img['warp(V0)'] = np_img(w0)
            img['warp(VN)'] = np_img(wn)
            img['average'] = 0.5 * (img['warp(V0)'] + img['warp(VN)'])
            mm = np_img(mk)
            img['mask'] = mm * img['warp(V0)'] + (1 - mm) * img['warp(VN)']
            img['maxY(avg)'] = maxy(img['average'], 0.5 * (ia0 + ia1))
            img['rife'] = np_img(im)
            img['maxY(rife)'] = maxy(img['rife'], 0.5 * (ia0 + ia1))
            img['model'] = np_img(pred)

            vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
            if args.gt == 'maxy':
                g = maxy_y(vis_gt, ir_gt)
            else:
                g = y_np(vis_gt)
            thr = float(np.quantile(mag, 0.75))
            msk = mag >= thr

            for k in names:
                r = metrics(y_np(img[k]), g, msk)
                r['scene'], r['a0'], r['tau'] = s, a0, tau
                rows.append(dict(row=k, **r))
                acc[k].append(r)

            if args.viz and pi < args.viz_pairs:
                viz_pair(s, a0, tm, a1, tau, img, g, msk, mag, viz_dir,
                         gain=args.gain, gt_name=('maxY' if args.gt == 'maxy'
                                                  else 'vis'))
        if rows:
            sm = {}
            for k in names:
                v = [r for r in rows if r['row'] == k]
                sm[k] = (np.mean([x['psnr'] for x in v]),
                         np.mean([x['ssim'] for x in v]),
                         np.mean([x['psnr_m'] for x in v]),
                         np.mean([x['lap'] for x in v]))
            base = sm['average'][0]
            per_scene.append((s, len(starts), sm, base))
            print('%-10s n=%d  ' % (s, len(starts)) +
                  '  '.join('%s %.2f' % (k.replace('(', '_').replace(')', ''),
                                         sm[k][0]) for k in names))

    print('\n=== %s   clips=%d  pairs/clip=%d  gap=%d  tau=0.5  GT=%s'
          % (tag, len(per_scene), args.pairs, args.gap, args.gt))
    print('%-11s %8s %8s %9s %8s %8s %8s' % ('', 'PSNR', 'SSIM', 'PSNR_mot',
                                             'L1_mot', 'lap', 'd vs avg'))
    summary = []
    for k in names:
        v = acc[k]
        if not v:
            continue
        p = np.mean([x['psnr'] for x in v])
        sm = np.mean([x['ssim'] for x in v])
        pm = np.mean([x['psnr_m'] for x in v])
        l1m = np.mean([x['l1_m'] for x in v])
        lp = np.mean([x['lap'] for x in v])
        d = p - np.mean([x['psnr'] for x in acc['average']]) if k != 'average' else 0.0
        summary.append(dict(row=k, psnr=p, ssim=sm, psnr_mot=pm, l1_mot=l1m, lap=lp,
                            d_vs_avg=d))
        print('%-11s %8.3f %8.4f %9.3f %8.4f %8.5f %+8.2f' % (
            k, p, sm, pm, l1m, lp, d))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print('\nsaved %s' % args.out)

    if args.viz:
        viz_summary(names, summary, tag, viz_dir,
                    os.path.join(viz_dir, '_summary.png'))
        print('viz -> %s  (%d pair sheets + crop + _summary.png)'
              % (viz_dir, len(glob.glob(os.path.join(viz_dir, '*.png')))))


if __name__ == '__main__':
    main()
