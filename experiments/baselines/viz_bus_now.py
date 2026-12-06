"""Bus pair, current checkpoint: anchors -> GT -> pure base -> output, with the
numbers each panel is responsible for.

Row 1: anchor A visible, anchor A infrared, anchor N visible, anchor N infrared, GT.
Row 2: base (fused warp, no learned stage), ours, |base-GT|, |ours-GT|, motion region.
Figure 2: the painted characters at 4x -- GT, plain max-Y of the frozen-flow pair,
base, ours -- because that is where a ghost shows.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/viz_bus_now.py \
        --ckpt save/run_scratch_fresfused/epoch_5.pth \
        --cfg configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml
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

from demo_fusion import load_model
from eval_tau import arr, maxy_y, metrics, path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_fresfused/epoch_5.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--a0', type=int, default=330)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--box', default='292,125,62,178')
    ap.add_argument('--out', default='results_viz/paper/bus_now')
    args = ap.parse_args()

    dev = 'cuda'
    a1 = args.a0 + args.gap
    tm = args.a0 + args.gap // 2
    tau = 0.5
    y0, x0, h, w = (int(v) for v in args.box.split(','))

    m = load_model(args.ckpt, args.cfg, dev).eval()
    ld = lambda mod, i: to_t(Image.open(dpath(args.scene, mod, i)).convert('RGB')).unsqueeze(0).to(dev)
    v0, v1, i0, i1 = ld('vis', args.a0), ld('vis', a1), ld('ir', args.a0), ld('ir', a1)
    tt = torch.full((1, 1, 1, 1), tau, device=dev)

    with torch.inference_mode():
        f01, f10 = m.rife(v0, v1, torch.full((1,), tau, device=dev))
        g01, g10 = m.rife(i0, i1, torch.full((1,), tau, device=dev))
        w0 = flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        w1 = flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j0 = flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j1 = flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        m.arm_flow_selfsup()
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        base = m._warp_base.float().clamp(0, 1)

    wv, wi = 0.5 * (w0 + w1), 0.5 * (j0 + j1)
    clean = np.maximum(y_np(wv), y_np(wi))                # plain max-Y, no learning
    ours = y_np(out[0].permute(1, 2, 0).float().cpu().numpy())
    basel = y_np(base[0].permute(1, 2, 0).cpu().numpy())
    g = maxy_y(arr(dpath(args.scene, 'vis', tm)), arr(dpath(args.scene, 'ir', tm)))

    mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
    msk = mag >= float(np.quantile(mag, 0.75))
    fmag = ndi.gaussian_filter(mag, 4.0)
    shmsk = fmag >= float(np.quantile(fmag, 0.70))

    print('pair %s a0=%d a1=%d t=%d  |tau f01| median %.2f px'
          % (args.scene, args.a0, a1, tm, float(np.median(mag))))
    print('%-10s %8s %8s %8s %8s | crop %8s %8s'
          % ('panel', 'PSNR', 'motion', 'SSIM', 'lap', 'PSNR', 'lap'))
    for nm, im in (('clean maxY', clean), ('base', basel), ('ours', ours)):
        r = metrics(im, g, msk)
        c, gc = im[y0:y0 + h, x0:x0 + w], g[y0:y0 + h, x0:x0 + w]
        lap = (4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1]
               - c[1:-1, :-2] - c[1:-1, 2:]).var()
        print('%-10s %8.3f %8.3f %8.4f %8.5f | %8s %8.5f'
              % (nm, r['psnr'], r['psnr_m'], r['ssim'], r['lap'], '-', lap))
        print('           crop PSNR %.3f' % (10 * np.log10(1 / ((c - gc) ** 2).mean())))
    print('residual on the fused frame: |r_c| = %.3f px'
          % m._temporal_stats.get('flow_res_fused_abs', float('nan')))

    # ---------------------------------------------------------------- figure 1
    pan = lambda t: t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    fig, axs = plt.subplots(2, 5, figsize=(13.2, 5.9))
    top = [pan(v0), pan(i0), pan(v1), pan(i1)]
    names = ['visible a0=%d' % args.a0, 'infrared a0=%d' % args.a0,
             'visible a1=%d' % a1, 'infrared a1=%d' % a1]
    for j in range(4):
        axs[0, j].imshow(top[j])
        axs[0, j].set_title(names[j], fontsize=8)
    axs[0, 4].imshow(g, cmap='gray', vmin=0, vmax=1)
    axs[0, 4].set_title('GT = max(Yvis, Yir) at t=%d' % tm, fontsize=8)
    for ax in axs[0]:
        ax.set_xticks([]); ax.set_yticks([])

    axs[1, 0].imshow(pan(base))
    axs[1, 0].set_title('base: fused warp only\n%.2f dB / motion %.2f'
                        % (metrics(basel, g, msk)['psnr'], metrics(basel, g, msk)['psnr_m']),
                        fontsize=8)
    axs[1, 1].imshow(pan(out))
    axs[1, 1].set_title('ours: %.2f dB / motion %.2f'
                        % (metrics(ours, g, msk)['psnr'], metrics(ours, g, msk)['psnr_m']),
                        fontsize=8)
    eb, eo = np.abs(basel - g), np.abs(ours - g)
    hi = np.quantile(np.maximum(eb, eo), 0.99)
    for j, (e, nm) in enumerate(((eb, 'error |base-GT|'), (eo, 'error |ours-GT|'))):
        im = axs[1, 2 + j].imshow(np.clip(e / max(hi, 1e-6), 0, 1) ** 0.7,
                                  cmap='inferno', vmin=0, vmax=1)
        axs[1, 2 + j].set_title('%s  MAE %.4f' % (nm, e.mean()), fontsize=8)
    fig.colorbar(im, ax=axs[1, 2 + j], fraction=0.046, pad=0.02)
    axs[1, 4].imshow(g, cmap='gray', vmin=0, vmax=1)
    axs[1, 4].contour(shmsk.astype(np.float32), levels=[0.5], colors=['#00e6ff'],
                      linewidths=0.6)
    axs[1, 4].set_title('motion region (top 30%%)', fontsize=8)
    for ax in axs[1]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out + '_full.png', dpi=200)

    # ---------------------------------------------------------------- figure 2
    cr = lambda a: a[y0:y0 + h, x0:x0 + w]
    panels = [('GT (target)', cr(g)), ('max-Y of the frozen-flow pair', cr(clean)),
              ('base (fused warp)', cr(basel)), ('ours', cr(ours))]
    fig2, axs2 = plt.subplots(1, 4, figsize=(10.6, 2.6))
    for j, (nm, im) in enumerate(panels):
        axs2[j].imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
        c, gc = im, cr(g)
        lap = (4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1]
               - c[1:-1, :-2] - c[1:-1, 2:]).var()
        ps = (10 * np.log10(1 / ((c - gc) ** 2).mean())
              if nm != 'GT (target)' else float('nan'))
        axs2[j].set_title('%s\nPSNR %s / lap %.4f'
                          % (nm, '--' if np.isnan(ps) else '%.2f' % ps, lap), fontsize=8)
        axs2[j].set_xticks([]); axs2[j].set_yticks([])
    fig2.tight_layout(pad=0.4)
    fig2.savefig(args.out + '_crop.png', dpi=260)
    print('wrote', args.out + '_full.png', 'and', args.out + '_crop.png')


if __name__ == '__main__':
    main()
