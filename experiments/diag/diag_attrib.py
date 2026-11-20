#!/usr/bin/env python
"""Split interpolation error into a geometry part and an appearance part.

The design question this answers
------------------------------
Proposition: the medium layer obeys a transport-diffusion semigroup and does
NOT follow the object's geometric flow.  Therefore warping the visible frame
necessarily warps the medium with it, and no amount of flow accuracy fixes
that.  If that is true, then after warping, the residual must be dominated by
a LOCAL APPEARANCE mismatch -- a per-pixel gain and offset -- rather than by
residual displacement.

Test
----
Take the warped visible frame w = warp(v0, f).  Fit, per pixel and per local
window, the affine map that turns w into the true middle frame:

    ref(x) ~ a(x) * w(x) + b(x)

If the residual after this fit collapses, the error was appearance (medium).
If it survives, the error is geometric displacement that no gain can undo.

This uses the ground truth frame to FIT the coefficients, so the result is an
upper bound, not a method.  It is reported only to attribute error, never as a
score.  Four variants isolate the terms:

    raw      no correction                      (baseline)
    +mean    local offset only                  (global brightness)
    +gain    local contrast only                (medium attenuation)
    +both    local affine                       (full appearance)

The comparison that matters is +mean versus +gain: a medium that absorbs
contrast shows up in +gain, a fusion that picks the wrong source brightness
shows up in +mean.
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


def psnr(a, b, m=None):
    if m is not None:
        a, b = a[m], b[m]
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def local_moments(x, win):
    mu = uniform_filter(x, win)
    var = uniform_filter(x * x, win) - mu * mu
    return mu, np.sqrt(np.maximum(var, 1e-8))


def fit_appearance(src, ref, win, mode):
    """Per-pixel local affine src -> ref.  mode picks which terms are fitted."""
    mu_s, sd_s = local_moments(src, win)
    mu_r, sd_r = local_moments(ref, win)
    if mode == 'raw':
        return src
    # detail term, zero-mean
    d = src - mu_s
    if mode in ('gain', 'both'):
        # Regularise then clamp: in a flat window sd_s -> 0 and the ratio
        # explodes, which turns the measurement into noise amplification.
        g = sd_r / np.sqrt(sd_s * sd_s + 0.01 ** 2)
        d = d * np.clip(g, 0.5, 3.0)
    # the offset term: keep the source mean for 'gain', take the reference
    # mean for 'mean' and 'both'
    base = mu_s if mode == 'gain' else mu_r
    out = base + d
    return np.clip(out, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--win', type=int, default=25)
    ap.add_argument('--out', default='results_viz/attrib/attrib.csv')
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, args.config, dev).eval()

    root = os.path.join(D, 'visible_Enhance')
    scenes = args.scenes or sorted(os.listdir(root))
    MODES = ['raw', 'mean', 'gain', 'both']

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
                mag = (tt * f01).norm(dim=1)[0].cpu().numpy()

            ref = y_np(arr(path(s, 'vis', tm)))
            src = y_np(w0)
            thr = float(np.quantile(mag, 0.75))
            mov = mag >= thr

            base = psnr(src, ref)
            rec = dict(scene=s, a0=a0, raw=base, mov_raw=psnr(src, ref, mov))
            for m in MODES[1:]:
                out = fit_appearance(src, ref, args.win, m)
                rec[m] = psnr(out, ref) - base
                rec[m + '_mov'] = psnr(out, ref, mov) - psnr(src, ref, mov)
            # how much of the residual a gain can remove, on its own
            rec['gain_share'] = rec['gain'] / max(
                1e-6, rec['mean'] + rec['gain'])
            rows.append(rec)
            print('%-10s %4d  raw %.2f | mean %+.2f | gain %+.2f | both %+.2f '
                  '|| motion-only: mean %+.2f gain %+.2f'
                  % (s, a0, base, rec['mean'], rec['gain'], rec['both'],
                     rec['mean_mov'], rec['gain_mov']), file=sys.stderr)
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
    print('\n=== %d pairs, window %d' % (len(rows), args.win), file=sys.stderr)
    print('raw PSNR against the true middle frame   %.3f dB' % g('raw'),
          file=sys.stderr)
    print('  + local offset (brightness)           %+.3f dB' % g('mean'),
          file=sys.stderr)
    print('  + local gain (contrast)               %+.3f dB' % g('gain'),
          file=sys.stderr)
    print('  + both (full local affine)            %+.3f dB' % g('both'),
          file=sys.stderr)
    print('  gain share of the recoverable part    %.1f%%'
          % (100 * g('gain_share')), file=sys.stderr)
    print('motion region only: offset %+.3f, gain %+.3f'
          % (g('mean_mov'), g('gain_mov')), file=sys.stderr)


if __name__ == '__main__':
    main()
