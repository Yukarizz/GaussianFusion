"""What is the `baseline` column made of, and where does its doubling come from?

Dumps, for one pair and one crop, the pieces in the order the model assembles
them:

  wv  = 0.5*(warp(V0,-tau f01) + warp(V1,-(1-tau) f10))     visible at tau
  wi  = same for infrared
  max = max_Y(wv, wi)                                       the naive rule
  wrb = model._warp_base                                    what the figure plots
  ours= model output

If `wv` already carries the ghost, the single-image fusors see it too and only
hide it by smoothing; if `wv` is clean and `max` is not, the doubling is the
max-Y rule switching modality across an edge; if only `wrb` has it, the gated
stage after the fused warp is responsible.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_baseline_ghost.py \
        --scene 1230_1154 --t 334 --box 245,120,135,180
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

from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--t', type=int, default=334)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--box', default='245,120,135,180')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    dev = 'cuda'
    y0, x0, h, w = (int(v) for v in args.box.split(','))
    a0, a1 = args.t - args.gap // 2, args.t + args.gap // 2
    tau = 0.5

    m = load_model(args.ckpt, args.cfg, dev).eval()
    g = lambda mod, i: to_t(Image.open(dpath(args.scene, mod, i))
                            .convert('RGB')).unsqueeze(0).to(dev)
    v0, v1, i0, i1 = g('vis', a0), g('vis', a1), g('ir', a0), g('ir', a1)
    tt = torch.full((1, 1, 1, 1), tau, device=dev)

    with torch.inference_mode():
        f01, f10 = m.rife(v0, v1, torch.full((1,), tau, device=dev))
        h01, h10 = m.rife(i0, i1, torch.full((1,), tau, device=dev))
        w0 = flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).cpu().numpy()
        wn = flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).cpu().numpy()
        j0 = flow_warp(i0, -tt * h01)[0].permute(1, 2, 0).cpu().numpy()
        jn = flow_warp(i1, -((1 - tt) * h10))[0].permute(1, 2, 0).cpu().numpy()
        m.arm_flow_selfsup()
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        wrb = m._warp_base.float()[0].permute(1, 2, 0).cpu().numpy()

    wv, wi = 0.5 * (w0 + wn), 0.5 * (j0 + jn)
    mx = np.maximum(y_np(np.clip(wv, 0, 1)), y_np(np.clip(wi, 0, 1)))
    ours = out[0].permute(1, 2, 0).cpu().numpy()
    gt = arr(dpath(args.scene, 'vis', args.t))

    # how far apart are the two warps of the same modality?  a ghost is a
    # residual displacement, so measure the shift that best aligns w0 and wn
    def best_shift(a, b, r=12):
        ya, yb = y_np(np.clip(a, 0, 1)), y_np(np.clip(b, 0, 1))
        ca = ya[y0:y0 + h, x0:x0 + w]
        best, bd = (0, 0), 1e9
        for dy in range(-r, r + 1, 2):
            for dx in range(-r, r + 1, 2):
                cb = yb[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w]
                if cb.shape != ca.shape:
                    continue
                d = np.abs(ca - cb).mean()
                if d < bd:
                    best, bd = (dy, dx), d
        return best

    def y2d(im):
        return im if im.ndim == 2 else y_np(np.clip(im, 0, 1))

    # how much do the two modalities' flows disagree on the bus?
    dfl = (0.5 * (f01 - h01))[0].float().cpu().numpy()
    dmag = np.linalg.norm(dfl[:, y0:y0 + h, x0:x0 + w], axis=0)
    print('flow disagreement |tau(f01-g01)| in box: median %.2f  p90 %.2f px'
          % (np.median(dmag), np.quantile(dmag, 0.9)))
    print('tri stage active:', m.tri is not None)

    print('best shift w0->wn  (px):', best_shift(w0, wn))
    print('best shift j0->jn  (px):', best_shift(j0, jn))
    print('best shift wv->wi  (px):', best_shift(wv, wi))

    names = ['gt', 'wv (vis mean)', "max'Y'(wv,wi)", 'model._warp_base', 'ours']
    imgs = [gt, wv, np.repeat(mx[..., None], 3, 2), wrb, ours]
    fig, axs = plt.subplots(1, len(imgs), figsize=(3.2 * len(imgs), 3.2))
    for a, im, nm in zip(axs, imgs, names):
        a.imshow(np.clip(im, 0, 1)[y0:y0 + h, x0:x0 + w])
        a.set_title(nm, fontsize=7)
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3)
    out_p = args.out or 'results_viz/paper/ghost_%s_%d.png' % (args.scene, args.t)
    fig.savefig(out_p, dpi=260)
    print('wrote', out_p)

    # local sharpness of the character band, per piece
    for nm, im in [('wv', wv), ('wi', wi), ('maxY', mx), ('_warp_base', wrb),
                   ('ours', ours), ('gt', gt)]:
        c = y2d(im)[y0:y0 + h, x0:x0 + w]
        lap = 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
        print('%-12s lap-var %.5f  mean %.3f  std %.3f' % (nm, lap.var(), c.mean(), c.std()))

    mx_rgb = np.repeat(mx[..., None], 3, 2)
    d = np.abs(wrb.astype(np.float64) - mx_rgb)[y0:y0 + h, x0:x0 + w].mean(2)
    d2 = np.abs(ours.astype(np.float64) - wrb.astype(np.float64))[y0:y0 + h, x0:x0 + w].mean(2)
    print('|_warp_base - maxY| in box: mean %.4f max %.3f' % (d.mean(), d.max()))
    print('|ours - _warp_base| in box:  mean %.4f max %.3f' % (d2.mean(), d2.max()))


if __name__ == '__main__':
    main()
