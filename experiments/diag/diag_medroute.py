#!/usr/bin/env python
"""Does the medium layer want time interpolation instead of geometric warp?

The attribution run (diag_attrib.py) says the residual on the smoke clip is a
LOCAL BRIGHTNESS OFFSET: +2.46 dB available from a per-window mean correction,
while a per-window contrast (gain) correction returns +0.03 dB.  In the
scattering model I = J*t + A*(1-t) that offset is exactly the A*(1-t) term --
the medium's own additive contribution, not a modulation of the object.

If that term belongs to the medium, it does NOT follow the object's flow.
Warping the whole frame carries A*(1-t_0) to time tau, but the correct value
there is (1-tau)*A*(1-t_0) + tau*A*(1-t_N): the medium mixes linearly in TIME
and not at all in SPACE.  The object layer is the opposite.

So the two layers want opposite operators at the same pixel:

    object   J_tau = warp(J, f)          spatial, follows geometry
    medium   M_tau = (1-tau)*M_0 + tau*M_N   temporal, ignores geometry

and which one dominates is a spatially varying, physically determined
question.  This script estimates that split from the two modalities only:

    m(x) = sigmoid( log(g_ir) - log(g_vis) )

    smoke   vis structure destroyed, ir intact  -> m -> 1  -> blend in time
    glass   vis reflection sharp, ir flat/dim   -> m -> 0  -> warp in space
    normal  both carry structure                -> m ~ 0.5 -> either

That rule is only computable when BOTH modalities and the time axis are
present; a single-modality interpolator has no g_ir to compare against, and a
single-frame fusion has no tau to interpolate over.

Baselines compared, all against the true middle frame:
    warp      average of the two warped anchors        (current baseline)
    blend     average of the two anchors, no warp      (pure temporal)
    mask      RIFE's own forward-backward mask
    medroute  (1-m)*warp + m*blend                     (this proposal)
"""
import os
import sys
import argparse
import csv

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, HERE)
from demo_fusion import load_model            # noqa: E402
from models.gaussian_fusion import flow_warp  # noqa: E402

D = os.path.join(HERE, 'data/M3SVD/test')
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
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def grad_energy(y, win=15):
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2])
    gy[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    return uniform_filter(np.hypot(gx, gy), win)


def medium_mask(yv, yi, beta, win=15, eps=2e-3):
    """Where does the visible modality lose structure that infrared keeps?

    A ratio of log gradient energies, not a difference: the two modalities
    have different absolute contrast levels, so only their ratio is portable
    across scenes.  Flat-in-both regions give log(eps/eps)=0 -> m=0.5, which
    is the honest answer there.
    """
    gv = grad_energy(yv, win) + eps
    gi = grad_energy(yi, win) + eps
    return 1.0 / (1.0 + np.exp(-beta * (np.log(gi) - np.log(gv))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--betas', nargs='*', type=float, default=[0.6, 1.0, 1.6])
    ap.add_argument('--win', type=int, default=15)
    ap.add_argument('--out', default='results_viz/medroute/medroute.csv')
    ap.add_argument('--viz', default='', help='scene name to dump panels for')
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, args.config, dev).eval()

    root = os.path.join(D, 'visible_Enhance')
    scenes = args.scenes or sorted(os.listdir(root))

    rows = []
    for s in scenes:
        d = os.path.join(root, s)
        if not os.path.isdir(d):
            continue
        n = len(os.listdir(d))
        starts = [int(n * (i + 0.5) / (args.pairs + 1)) for i in range(args.pairs)]
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            tau = 0.5
            with torch.inference_mode():
                model.arm_flow_selfsup()
                model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                                  model._flow_cache[2])
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                w0 = np_img(flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype))))
                wn = np_img(flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype))))
                _, _, mk, _ = model.rife(v0, v1, torch.full((1,), tau, device=dev),
                                         return_mask=True, return_image=True)

            vis0 = arr(path(s, 'vis', a0))
            vis1 = arr(path(s, 'vis', a1))
            ir0 = arr(path(s, 'ir', a0))
            ir1 = arr(path(s, 'ir', a1))

            warp = 0.5 * (w0 + wn)
            blend = 0.5 * (vis0 + vis1)                    # tau = 0.5 exactly
            mrif = np_img(mk)[..., 0][..., None].repeat(3, axis=2)
            rife_mask = mrif * w0 + (1 - mrif) * wn
            yv = 0.5 * (y_np(w0) + y_np(wn))
            yi = 0.5 * (y_np(ir0) + y_np(ir1))

            ref = arr(path(s, 'vis', tm))
            rec = dict(scene=s, a0=a0,
                       warp=psnr(y_np(warp), y_np(ref)),
                       blend=psnr(y_np(blend), y_np(ref)),
                       rife_mask=psnr(y_np(rife_mask), y_np(ref)))
            viz = {}
            for b in args.betas:
                m = medium_mask(yv, yi, b, args.win)[..., None]
                out = (1 - m) * warp + m * blend
                rec['b%.1f' % b] = psnr(y_np(out), y_np(ref))
                rec['m%.1f' % b] = float(m.mean())
                if s == args.viz:
                    viz[b] = (m[..., 0], out)
            rows.append(rec)
            print('%-10s %4d  warp %.2f  blend %.2f  rife-mask %.2f  |  '
                  % (s, a0, rec['warp'], rec['blend'], rec['rife_mask'])
                  + '  '.join('b%.1f %.2f (m=%.2f)' % (b, rec['b%.1f' % b],
                                                       rec['m%.1f' % b])
                              for b in args.betas), file=sys.stderr)
            if viz:
                os.makedirs('results_viz/medroute/viz', exist_ok=True)
                np.savez_compressed(
                    'results_viz/medroute/viz/%s_%04d.npz' % (s, a0),
                    warp=warp, blend=blend, ref=ref, yi=yi, yv=yv,
                    **{('m%.1f' % b): viz[b][0] for b in viz},
                    **{('o%.1f' % b): viz[b][1] for b in viz})
            torch.cuda.empty_cache()

    if not rows:
        print('no pairs', file=sys.stderr)
        return
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    g = lambda k: np.mean([r[k] for r in rows])
    print('\n=== %d pairs, true middle frame, tau=0.5' % len(rows), file=sys.stderr)
    print('%-12s %8s %8s' % ('rule', 'PSNR', 'delta'), file=sys.stderr)
    base = g('warp')
    print('%-12s %8.3f %8s' % ('warp', base, '-'), file=sys.stderr)
    for k in ['blend', 'rife_mask']:
        print('%-12s %8.3f %+8.3f' % (k, g(k), g(k) - base), file=sys.stderr)
    for b in args.betas:
        k = 'b%.1f' % b
        print('%-12s %8.3f %+8.3f   (mean m %.3f)'
              % ('medroute', g(k), g(k) - base, g('m%.1f' % b)), file=sys.stderr)


if __name__ == '__main__':
    main()
