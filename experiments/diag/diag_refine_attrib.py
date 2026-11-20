"""Does the refiner add information, or does it pull the output back toward
the warped-anchor reference?

Two competing explanations for the same +0.199 dB:

  (a) it estimates a real residual and removes it  -> gain should be unrelated
      to how far the model had already travelled from the floor
  (b) it acts as a pull toward maxY(avg)            -> gain should be negative
      in (v2 - floor): large where the model was far above the floor (it gets
      dragged down, losing) and large positive where the model was far below
      (it gets rescued)

Both are computable from the same 90 pairs.  If (b) holds, the aggregate gain
is a regression toward the mean of the reference, not a better estimate of the
middle frame, and that changes what the module is allowed to claim.
"""
import glob
import os

import numpy as np
import torch

from eval_tau import path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr, D
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def one(model, v0, i0, v1, i1, tau):
    t1 = torch.full((1,), tau, device='cuda')
    tt = torch.full((1, 1, 1, 1), tau, device='cuda', dtype=v0.dtype)
    with torch.inference_mode():
        model.arm_flow_selfsup()
        pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                          model._flow_cache[2])
        w0 = flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype)))
        wn = flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype)))
        if01, if10 = model.rife(i0, i1, t1)
        ia0 = np_img(flow_warp(i0, -tt * if01))
        ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
        d = model._res_pred[0].norm(dim=0).cpu().numpy() if \
            getattr(model, '_res_pred', None) is not None else None
    return (np_img(pred),
            maxy(0.5 * (np_img(w0) + np_img(wn)), 0.5 * (ia0 + ia1)), d)


def main():
    m2 = load_model('save/run_tri_v2/best.pth',
                    'configs/train/train-m3svd-tri-v2.yaml', 'cuda').eval()
    mr = load_model('save/run_tri_refine/best.pth',
                    'configs/train/train-m3svd-tri-refine.yaml', 'cuda').eval()
    rows = []
    for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 10:
            continue
        room = n - 9
        for k in range(3):
            a0 = min(1 + int(round(k * room / 3)), n - 9)
            a1, tm = a0 + 8, a0 + 4
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
            i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
            p2, f2, _ = one(m2, v0, i0, v1, i1, tau)
            pr, fr, d = one(mr, v0, i0, v1, i1, tau)
            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            rows.append((s, a0, psnr(y_np(p2), g), psnr(y_np(f2), g),
                         psnr(y_np(pr), g), float(np.median(d))))
    r = np.array([[x[2], x[3], x[4], x[5]] for x in rows])
    p2, pf, pr, dm = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    gain = pr - p2
    dist = p2 - pf                       # how far the model sat above the floor
    print('pairs %d' % len(r))
    print('mean  v2 %.3f  floor %.3f  refiner %.3f' % (p2.mean(), pf.mean(), pr.mean()))
    print('gain %+.3f   corr(gain, v2-floor) %+.3f'
          % (gain.mean(), np.corrcoef(gain, dist)[0, 1]))
    above, below = dist > 0, dist <= 0
    print('pairs where v2 was ABOVE the floor (%d): mean dist %+.2f, mean gain %+.3f'
          % (above.sum(), dist[above].mean(), gain[above].mean()))
    print('pairs where v2 was BELOW the floor (%d): mean dist %+.2f, mean gain %+.3f'
          % (below.sum(), dist[below].mean(), gain[below].mean()))
    # does the refiner move the pair toward its floor?
    toward = np.abs(pr - pf) < np.abs(p2 - pf)
    print('refiner moved the pair CLOSER to the floor in %d/%d pairs'
          % (toward.sum(), len(r)))
    print('corr(gain, |d|) %+.3f' % np.corrcoef(gain, dm)[0, 1])
    import csv
    with open('results_viz/refine/pairs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scene', 'a0', 'v2', 'floor', 'refiner', 'gain', 'dist', 'dmed'])
        for (s_, a0_, *_), p2_, pf_, pr_, g_, d_ in zip(rows, p2, pf, pr, gain, dm):
            w.writerow([s_, a0_, '%.4f' % p2_, '%.4f' % pf_, '%.4f' % pr_,
                        '%+.4f' % g_, '%+.4f' % (p2_ - pf_), '%.4f' % d_])
    print('wrote results_viz/refine/pairs.csv')
    o = np.argsort(dist)
    print('--- 5 most below the floor ---')
    for i in o[:5]:
        print('  %-10s a0=%-4d dist %+.2f  gain %+.3f' % (rows[i][0], rows[i][1], dist[i], gain[i]))
    print('--- 5 most above the floor ---')
    for i in o[-5:]:
        print('  %-10s a0=%-4d dist %+.2f  gain %+.3f' % (rows[i][0], rows[i][1], dist[i], gain[i]))


if __name__ == '__main__':
    main()
