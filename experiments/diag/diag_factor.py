"""Factor-space temporal fusion -- the constructive test.

Theory being tested, in falsifiable form:

  P1  max is a convex operator and warping is linear, so
        F(T) - T(F) = 1/2[ (1-t)|d0| + t|dN| - |(1-t)d0 + t dN| ] >= 0
      i.e. max-in-image-domain is systematically biased, and the bias
      measures the set of pixels where the two anchors pick different
      modalities.  Prediction: fusing in the factor domain (on J, not on Y)
      removes that term without any tuning.

  P2  The object layer obeys a group action phi_tau (invertible); the
      medium obeys a semigroup (scattering + dissipation).  Prediction:
      dehazing BEFORE interpolation beats dehazing AFTER.  These two
      orders differ exactly by the semigroup part.

  P3  t = exp(-od) and od is additive along a path, so the correct
      interpolation of t is multiplicative (log domain), not linear.
      Prediction: t0^(1-t) * tN^t beats (1-t)t0 + t tN.

Rows (all luma, all on the same tau):
  maxY(avg)     the official baseline, each modality on its own flow
  maxY(irflow)  both modalities warped by the INFRARED flow (P2: ir has
                no medium response, so its flow is the clean geometric
                estimate) -- isolates the effect of geometry alone
  dh_before     dehaze each anchor, then interpolate in J (P2)
  dh_after      interpolate raw luma, then dehaze the result (P2 control)
  od_lin        dh_before + recompose with linearly interpolated t
  od_exp        dh_before + recompose with t0^(1-t)*tN^t  (P3)

GT is reported twice: vs maxY (the training target, what the leaderboard
uses) and vs vis (the physically correct middle frame).  A method can win
one and lose the other; that difference IS the Jensen bias of P1, so
reporting only one number would hide the whole point.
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
from scipy.ndimage import minimum_filter, uniform_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

GF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, GF)
from models.gaussian_fusion import flow_warp              # noqa: E402
from demo_fusion import load_model                        # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()
C_BAD = '#ff5a5a'
C_ACC = '#00e07a'


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def y_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def psnr(a, b, m=None):
    if m is not None and m.sum() > 16:
        a, b = a[m], b[m]
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-12))


# ---------------------------------------------------------------- dehazing
def airlight(y, win=15, frac=0.001):
    """Brightest 0.1% of the dark channel: the standard DCP airlight, and the
    one quantity here that is a scalar per image rather than a field, so a
    wrong A shifts every pixel the same way and is easy to spot in the maps."""
    dc = minimum_filter(y, size=win)
    thr = np.quantile(dc, 1.0 - frac)
    sel = dc >= thr
    if sel.sum() < 32:
        return float(np.quantile(y, 0.999))
    return float(np.quantile(y[sel], 0.9))


def trans(y, A, win=15, omega=0.95, smooth=7):
    dc = uniform_filter(minimum_filter(y, size=win), size=smooth)
    return np.clip(1.0 - omega * dc / max(A, 1e-3), 0.05, 1.0)


def dehaze(y, A, t, tmin=0.15):
    j = (y - A * (1.0 - t)) / np.maximum(t, tmin)
    return np.clip(j, 0.0, 1.0)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/factor')
    ap.add_argument('--viz', type=int, default=1, help='pairs drawn per scene')
    ap.add_argument('--gain', type=float, default=5.0)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))
    os.makedirs(args.out, exist_ok=True)

    names = ['maxY(avg)', 'maxY(irflow)', 'dh_before', 'dh_after',
             'od_lin', 'od_exp']
    acc = {n: {'m': [], 'v': [], 's': []} for n in names}
    rows_csv = []

    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for pi, a0 in enumerate(starts):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            t1 = torch.full((1,), tau, device=dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)

            with torch.inference_mode():
                f01v, f10v = model.rife(v0, v1, t1)
                f01i, f10i = model.rife(i0, i1, t1)

                def w(x, f, far):
                    return flow_warp(x, -far * f)

                # --- geometry: two candidates, kept separate on purpose
                yv0 = w(y_t(v0), f01v, tt)
                yv1 = w(y_t(v1), f10v, 1 - tt)
                yi0 = w(y_t(i0), f01i, tt)
                yi1 = w(y_t(i1), f10i, 1 - tt)
                yv0g = w(y_t(v0), f01i, tt)      # visible carried by ir flow
                yv1g = w(y_t(v1), f10i, 1 - tt)

                def npd(x):
                    return x[0, 0].cpu().numpy()

                YV = 0.5 * (npd(yv0) + npd(yv1))      # visible warped, own flow
                YVg = 0.5 * (npd(yv0g) + npd(yv1g))   # visible warped, ir flow
                YI = 0.5 * (npd(yi0) + npd(yi1))      # infrared warped

                # --- anchors in factor space (dehaze BEFORE interpolation)
                Yv0 = y_np(arr(path(s, 'vis', a0)))
                Yv1 = y_np(arr(path(s, 'vis', a1)))
                A0, A1 = airlight(Yv0), airlight(Yv1)
                t0 = trans(Yv0, A0)
                tN = trans(Yv1, A1)
                Jv0 = dehaze(Yv0, A0, t0)
                Jv1 = dehaze(Yv1, A1, tN)

                # J anchors warped to tau by the ir flow (P2: clean geometry)
                Jv0t = npd(flow_warp(torch.from_numpy(Jv0)[None, None].to(dev),
                                     -tt * f01i))
                Jv1t = npd(flow_warp(torch.from_numpy(Jv1)[None, None].to(dev),
                                     -((1 - tt) * f10i)))
                Jv_t = 0.5 * (Jv0t + Jv1t)
                t0t = npd(flow_warp(torch.from_numpy(t0)[None, None].to(dev),
                                    -tt * f01i))
                tNt = npd(flow_warp(torch.from_numpy(tN)[None, None].to(dev),
                                    -((1 - tt) * f10i)))

            # --- dehaze AFTER interpolation: estimate t on the interpolated frame
            A_t = 0.5 * (A0 + A1)
            t_after = trans(YVg, A_t)
            J_after = dehaze(YVg, A_t, t_after)

            # --- P3: t interpolated in log domain vs linearly
            t_lin = 0.5 * (t0t + tNt)
            t_exp = np.exp(0.5 * np.log(np.maximum(t0t, 1e-3)) +
                           0.5 * np.log(np.maximum(tNt, 1e-3)))

            pred = dict()
            pred['maxY(avg)'] = np.maximum(YV, YI)          # official baseline
            pred['maxY(irflow)'] = np.maximum(YVg, YI)      # geometry fixed
            pred['dh_before'] = np.maximum(Jv_t, YI)
            pred['dh_after'] = np.maximum(J_after, YI)
            pred['od_lin'] = np.maximum(Jv_t, YI) * t_lin + A_t * (1 - t_lin)
            pred['od_exp'] = np.maximum(Jv_t, YI) * t_exp + A_t * (1 - t_exp)

            vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
            g_m = np.maximum(y_np(vis_gt), y_np(ir_gt))     # training target
            g_v = y_np(vis_gt)                              # physical middle frame
            g_i = y_np(ir_gt)
            # smoke region: the lowest quartile of the anchor transmission
            thr_sm = float(np.quantile(t0, 0.25))
            msk_sm = t0 <= thr_sm

            rec = {'scene': s, 'a0': a0, 'tau': tau}
            for k in names:
                rm, rv, rs = (psnr(pred[k], g_m), psnr(pred[k], g_v),
                              psnr(pred[k], g_m, msk_sm))
                acc[k]['m'].append(rm)
                acc[k]['v'].append(rv)
                acc[k]['s'].append(rs)
                rec[k + '_m'] = rm
                rec[k + '_v'] = rv
                rec[k + '_s'] = rs
            rows_csv.append(rec)

            if pi < args.viz:
                draw(s, a0, args, pred, g_m, g_v, g_i, t0)

    print('%-14s %8s %8s %8s' % ('row', 'vs maxY', 'vs vis', 'smoke'))
    for k in names:
        print('%-14s %8.3f %8.3f %8.3f'
              % (k, np.mean(acc[k]['m']), np.mean(acc[k]['v']),
                 np.mean(acc[k]['s'])))
    if rows_csv:
        with open(os.path.join(args.out, 'factor.csv'), 'w', newline='') as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows_csv)
        print('-> %s/factor.csv  (%d pairs)' % (args.out, len(rows_csv)))


def draw(s, a0, args, pred, g_m, g_v, g_i, t0):
    cols = [('vis_gt', g_v, None), ('maxY(avg)', pred['maxY(avg)'], None),
            ('maxY(irflow)', pred['maxY(irflow)'], None),
            ('dh_before', pred['dh_before'], None),
            ('od_exp', pred['od_exp'], None), ('ir_gt', g_i, None)]
    fig, ax = plt.subplots(2, 6, figsize=(19.5, 7.4))
    for c, (nm, img, _) in enumerate(cols):
        a = ax[0, c]
        a.imshow(np.clip(img, 0, 1), cmap='gray', vmin=0, vmax=1,
                 interpolation='nearest')
        a.set_xticks([])
        a.set_yticks([])
        sub = ''
        if nm not in ('vis_gt', 'ir_gt'):
            sub = 'PSNR %.2f / vis %.2f' % (psnr(img, g_m), psnr(img, g_v))
        a.set_title(nm, fontsize=9)
        if sub:
            a.set_xlabel(sub, fontsize=7.5)
        b = ax[1, c]
        if nm not in ('vis_gt', 'ir_gt'):
            e = np.abs(img - g_m) * args.gain
            b.imshow(np.clip(e, 0, 0.5), cmap='inferno', vmin=0, vmax=0.5,
                     interpolation='nearest')
            b.set_xlabel('mean |err| %.4f' % np.abs(img - g_m).mean(), fontsize=7.5)
        else:
            b.imshow(np.clip(t0, 0, 1), cmap='viridis', vmin=0, vmax=1,
                     interpolation='nearest')
            b.set_xlabel('transmission t (anchor)', fontsize=7.5)
        b.set_xticks([])
        b.set_yticks([])
    fig.suptitle('%s  a0=%d   top: fused luma   bottom: |err| vs maxY x%.0f'
                 % (s, a0, args.gain), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = os.path.join(args.out, '%s_%04d.png' % (s, a0))
    fig.savefig(p, dpi=118)
    plt.close(fig)
    print('   viz ->', p)


if __name__ == '__main__':
    main()
