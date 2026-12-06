"""The output path of one checkpoint, read off a single forward pass.

Every row of the ablation ladder is a stage of the same network, so no row
differs in training budget:

    naive      max-Y of the two frozen-flow warps (no learned quantity at all)
    + geometry fused warp plus the three gated corrections   (model._warp_base)
    + flow res the same, shifted once by the residual head    (model._base_f)
    + res head the residual image head                        (model._pre_refine)
    + refine   the gated sub-pixel displacement               (final output)

`naive_fres` is the same baseline built from the model's own flows including
the learned residual, i.e. what the evaluation script prints by default; it is
reported so the two definitions can be compared rather than confused.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import D, arr, maxy_y, metrics, path, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_fresfused/epoch_30.pth')
    ap.add_argument('--cfg',
                    default='configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--out', default='results_viz/paper/ladder.csv')
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()

    rows = []
    clips = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))
    for s in clips:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            tau = (tm - a0) / float(a1 - a0)
            ld = lambda mod, i: to_t(Image.open(path(s, mod, i)).convert('RGB'))\
                .unsqueeze(0).to(dev)
            v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
            with torch.inference_mode():
                m.arm_flow_selfsup()
                pred = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                f01, f10, fres = m._flow_cache[0], m._flow_cache[1], m._flow_cache[2]
                base = np_img(m._warp_base.float().clamp(0, 1))
                base_f = np_img(m._base_f.float().clamp(0, 1))
                pre = np_img(m._pre_refine.float().clamp(0, 1))
                final = np_img(pred)

                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                t1 = torch.full((1,), tau, device=dev)
                if01, if10 = m.rife(i0, i1, t1)
                iavg = 0.5 * (np_img(flow_warp(i0, -tt * if01))
                              + np_img(flow_warp(i1, -((1 - tt) * if10))))
                w0f = np_img(flow_warp(v0, -(tt * f01)))
                w1f = np_img(flow_warp(v1, -((1 - tt) * f10)))
                w0r = np_img(flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype))))
                w1r = np_img(flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype))))
                # same mask as the scoring script: the flow of a fresh call, so
                # the motion column here is the one in Table 1
                f01m, f10m, _mk, _im = m.rife(v0, v1, t1, return_mask=True,
                                              return_image=True)
                mag = (tt * f01m).norm(dim=1)[0].cpu().numpy()

            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            msk = mag >= float(np.quantile(mag, 0.75))
            stages = dict(naive=0.5 * (w0f + w1f), naive_fres=0.5 * (w0r + w1r),
                          base=base, base_f=base_f, pre=pre, final=final)
            row = dict(scene=s, a0=a0, mag=float(mag.mean()))
            for k, v in stages.items():
                y = np.maximum(y_np(v), y_np(iavg)) if k.startswith('naive') else y_np(v)
                r = metrics(y, g, msk)
                row[k + '_psnr'] = r['psnr']
                row[k + '_ssim'] = r['ssim']
                row[k + '_mot'] = r['psnr_m']
                row[k + '_lap'] = r['lap']
            rows.append(row)
        print('done', s, len(rows), flush=True)

    if args.out:
        import csv
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('saved', args.out, len(rows))

    print('\n%-10s %8s %8s %8s %8s %8s' % ('stage', 'PSNR', 'SSIM', 'motion', 'lap', ''))
    prev = None
    for k in ('naive', 'naive_fres', 'base', 'base_f', 'pre', 'final'):
        p = np.mean([r[k + '_psnr'] for r in rows])
        ss = np.mean([r[k + '_ssim'] for r in rows])
        mo = np.mean([r[k + '_mot'] for r in rows])
        la = np.mean([r[k + '_lap'] for r in rows])
        d = '' if prev is None else '%+0.3f' % (p - prev)
        print('%-10s %8.3f %8.4f %8.3f %8.5f %8s' % (k, p, ss, mo, la, d))
        prev = p


if __name__ == '__main__':
    main()
