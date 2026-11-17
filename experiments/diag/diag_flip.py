"""Is the 2.94% decidable?

diag_route showed that ranking by luma instead of by accuracy costs 0.86 dB,
and that the damage is concentrated in 2.94% of the pixels -- the ones where
the brighter modality is not the closer one.  Softening the max cannot reach
those pixels, because their correct answer lies on the far side of max.

So everything rests on one question: at run time, WITHOUT the ground truth,
can we tell which side to take?  The earlier reading suggested no, but it used
Spearman against the continuous oracle weight, and with 97% of the pixels
carrying the same label that statistic is diluted to noise by construction.
A discrete flip rate of 2.9% needs a ranking metric, not a correlation.

Features (all available at inference, none needs GT):
    u_v      |warp(v0) - warp(vN)|   cross-anchor disagreement of the vis
                                     estimate: a direct measure of how
                                     uncertain that modality's interpolation is
    u_i      the same for infrared
    u_d      u_v - u_i               the comparative form, which is what a
                                     router would actually consume
    fd       |f01_vis - f01_ir|      disagreement between the two flows
    g_v,g_i  local gradient energy   the texture-availability prior
    mk       RIFE's forward-backward consistency mask

Metric: AUC against the flip label, plus precision in the top 5% of each
score, which is the operating regime that matters -- a router can only afford
to move a small fraction of pixels.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import uniform_filter

GF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, GF)
from models.gaussian_fusion import flow_warp              # noqa: E402
from demo_fusion import load_model                        # noqa: E402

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


def y_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def grad_energy(y, win=9):
    gy, gx = np.gradient(y)
    return uniform_filter(np.hypot(gx, gy), size=win)


def auc(score, label):
    """Rank-based AUC, ties handled by average ranks. Label 1 = flip."""
    n = score.size
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1)
    # average ranks within ties
    s = score[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    pos = label == 1
    npos, nneg = pos.sum(), (~pos).sum()
    if npos == 0 or nneg == 0:
        return 0.5
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def precision_at(score, label, frac=0.05):
    k = max(int(frac * score.size), 32)
    idx = np.argpartition(-score, k - 1)[:k]
    return float(label[idx].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    names = ['u_d', 'u_v', 'u_i', 'fd', 'g_v', 'g_i', 'mk', 'u_d*g_v', 'rand']
    pool = {k: [] for k in names}
    lab = []
    base = 0.0

    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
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
                f01v, f10v, mk = model.rife(v0, v1, t1, return_mask=True)
                f01i, f10i = model.rife(i0, i1, t1)

                def n1(z):
                    return z[0, 0].cpu().numpy()
                av0, av1 = n1(flow_warp(y_t(v0), -tt * f01v)), n1(flow_warp(y_t(v1), -((1 - tt) * f10v)))
                ai0, ai1 = n1(flow_warp(y_t(i0), -tt * f01i)), n1(flow_warp(y_t(i1), -((1 - tt) * f10i)))
                fd = (f01v - f01i).norm(dim=1)[0].cpu().numpy()

            Yv, Yi = 0.5 * (av0 + av1), 0.5 * (ai0 + ai1)
            g = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))
            ev, ei = np.abs(Yv - g), np.abs(Yi - g)
            wb, wn = Yv >= Yi, ev <= ei
            flip = wb != wn                      # max picked the worse side
            if flip.sum() < 16:
                continue
            base += flip.mean()

            u_v, u_i = np.abs(av0 - av1), np.abs(ai0 - ai1)
            gv, gi = grad_energy(Yv), grad_energy(Yi)
            F = dict(u_d=u_v - u_i, u_v=u_v, u_i=u_i, fd=fd, g_v=gv, g_i=gi,
                     mk=mk[0, 0].cpu().numpy() if mk.dim() == 4 else mk.cpu().numpy())
            F['u_d*g_v'] = (u_v - u_i) * gv
            F['rand'] = np.random.rand(*Yv.shape)
            for k in names:
                pool[k].append(F[k].ravel())
            lab.append(flip.ravel())

    L = np.concatenate(lab).astype(np.int8)
    print('flip rate %.3f%%  over %d pixels' % (100 * L.mean(), L.size))
    print()
    print('%-10s %7s %7s %7s %8s' % ('feature', 'AUC', 'P@5%', 'P@1%', 'sign'))
    for k in names:
        x = np.concatenate(pool[k])
        a1_ = auc(x, L)
        # a router consumes the direction; report the better of the two so the
        # table says "this much information is there", not "we picked a sign"
        xb = -x if a1_ < 0.5 else x
        ab = max(a1_, 1 - a1_)
        print('%-10s %7.3f %7.3f %7.3f %8s'
              % (k, ab, precision_at(xb, L, 0.05), precision_at(xb, L, 0.01),
                 '+' if a1_ >= 0.5 else '-'))


if __name__ == '__main__':
    main()
