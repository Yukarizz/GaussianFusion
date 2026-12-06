"""Is "fuse at the anchors, then interpolate" the same as what Table 1 does?

Table 1 comes from eval_baselines.py, whose P2 condition fuses *after*
interpolation: RIFE synthesises a visible frame at t from the raw anchors, the
infrared is warped and averaged, and the single-image fusor is applied to that
pair.  The figure instead fuses each anchor pair first and interpolates the two
fused frames.  Same method, two different compromises; this measures both on
the same pairs so the paper can say which one it is quoting.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/probe_p3.py \
        --clips 6 --pairs 3
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

WITH_OURS = True
import torchvision.transforms as T
from PIL import Image

from baselines_m3svd import build
from demo_fusion import load_model
from eval_tau import arr, maxy_y, metrics, path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()


def lsq_fit(y, g):
    shp = np.shape(g)
    yv = np.asarray(y, np.float64).reshape(-1)
    gv = np.asarray(g, np.float64).reshape(-1)
    A = np.stack([yv, np.ones_like(yv)], 1)
    coef, *_ = np.linalg.lstsq(A, gv, rcond=None)
    return (A @ coef).reshape(shp), coef


def to3(y, dev):
    t = torch.from_numpy(np.ascontiguousarray(y))[None, None].float().to(dev)
    return t.repeat(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--clips', type=int, default=6)
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--out', default='')
    ap.add_argument('--ours', type=int, default=1)
    args = ap.parse_args()

    global WITH_OURS
    WITH_OURS = bool(args.ours)
    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()
    bl = {n: build(n, dev) for n in args.methods.split(',') if n}
    D = 'data/M3SVD/test/visible_Enhance'
    allc = sorted(os.path.basename(p) for p in glob.glob(D + '/*'))
    clips = allc if args.clips <= 0 else allc[:args.clips]

    rows = []
    acc = {}
    for s in clips:
        n = len(glob.glob(os.path.join(D, s, '*.png')))
        room = n - args.gap - 1
        starts = [min(1 + int(round(k * room / args.pairs)), room) for k in range(args.pairs)]
        for a0 in sorted(set(starts)):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not os.path.exists(dpath(s, 'vis', a1)):
                continue
            tau = (tm - a0) / float(a1 - a0)
            t1 = torch.full((1,), tau, device=dev)
            v0 = to_t(Image.open(dpath(s, 'vis', a0)).convert('RGB')).unsqueeze(0).to(dev)
            v1 = to_t(Image.open(dpath(s, 'vis', a1)).convert('RGB')).unsqueeze(0).to(dev)
            i0 = to_t(Image.open(dpath(s, 'ir', a0)).convert('RGB')).unsqueeze(0).to(dev)
            i1 = to_t(Image.open(dpath(s, 'ir', a1)).convert('RGB')).unsqueeze(0).to(dev)
            with torch.inference_mode():
                f01, f10, im = m.rife(v0, v1, t1, return_image=True)
                if01, if10 = m.rife(i0, i1, t1)
                tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
                ia0 = y_np(flow_warp(i0, -tt * if01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                ia1 = y_np(flow_warp(i1, -((1 - tt) * if10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())

            g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
            mag = (tt * f01).norm(dim=1)[0].cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))

            yv0 = y_np(arr(dpath(s, 'vis', a0)))
            yv1 = y_np(arr(dpath(s, 'vis', a1)))
            yi0 = y_np(arr(dpath(s, 'ir', a0)))
            yi1 = y_np(arr(dpath(s, 'ir', a1)))
            # eval_baselines feeds luma of RIFE's 3-channel frame, not channel 0
            wa0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            wa1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            p2_pair = (y_np(im[0].permute(1, 2, 0).float().cpu().numpy()),
                       0.5 * (ia0 + ia1))
            # P4: the pair our own baseline fuses -- each modality warped with its
            # own flow and averaged -- so only the fusion rule can differ
            p4_pair = (0.5 * (wa0 + wa1), 0.5 * (ia0 + ia1))

            for name, fn in bl.items():
                # P2 (what Table 1 quotes): interpolate the inputs, then fuse
                y2 = fn(*p2_pair)
                # P3 (what the figure does): fuse each anchor, then interpolate
                Fa, Fb = fn(yv0, yi0), fn(yv1, yi1)
                with torch.inference_mode():
                    _, _, mid = m.rife(to3(Fa, dev), to3(Fb, dev), t1, return_image=True)
                y3 = mid[0, 0].float().cpu().numpy()
                y4 = fn(*p4_pair)
                for tag, y in (('P2', y2), ('P3', y3), ('P4', y4)):
                    yl, _ = lsq_fit(np.clip(y, 0, 1), g)
                    r = metrics(np.clip(yl, 0, 1), g, msk)
                    acc.setdefault((name, tag), []).append((r['psnr'], r['psnr_m']))
                    rows.append(dict(scene=s, a0=a0, method=name, protocol=tag,
                                     psnr=r['psnr'], ssim=r['ssim'],
                                     lap=r['lap'], psnr_m=r['psnr_m'],
                                     l1_m=r['l1_m']))
            if WITH_OURS:
                with torch.inference_mode():
                    m.arm_flow_selfsup()
                    pred = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                r = metrics(y_np(pred[0].permute(1, 2, 0).cpu().numpy()), g, msk)
                rows.append(dict(scene=s, a0=a0, method='ours', protocol='-',
                                 psnr=r['psnr'], ssim=r['ssim'], lap=r['lap'],
                                 psnr_m=r['psnr_m'], l1_m=r['l1_m']))
            print('%-6s a0=%3d done' % (s, a0), flush=True)

    if args.out:
        import csv
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('saved', args.out, len(rows))
    print('\n%-8s %-4s %8s %8s' % ('method', 'proto', 'PSNR', 'motion'))
    for k in sorted(acc):
        a = np.array(acc[k])
        print('%-8s %-4s %8.3f %8.3f   (n=%d)'
              % (k[0], k[1], a[:, 0].mean(), a[:, 1].mean(), len(a)))


if __name__ == '__main__':
    main()
