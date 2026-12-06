"""What does the per-endpoint learned residual cost us?

`_warp_base` warps the two anchors with -(tau*f01 + r0) and -((1-tau)*f10 + rn),
where r0 and rn are predicted independently.  Measured, the pair is pushed apart
by |r0-rn| ~ 0.41 px (p90 4.1, and 3.2 px in the bus text crop) while the part
they share -- the only part that moves the fused frame in time -- is 0.18 px.

This A/B turns that residual off and reports base and the final output on the
same pairs, so the trade is explicit.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_warppres_ab.py
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import arr, maxy_y, metrics, path as dpath, y_np

to_t = T.ToTensor()
D = 'data/M3SVD/test/visible_Enhance'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--starts', type=int, default=1)
    ap.add_argument('--clips', type=int, default=0)
    args = ap.parse_args()
    dev = 'cuda'
    y0, x0, h, w = 292, 125, 62, 178
    m = load_model(args.ckpt, args.cfg, dev).eval()
    clips = sorted(os.path.basename(p) for p in glob.glob(D + '/*'))
    if args.clips:
        clips = clips[:args.clips]

    acc = {}
    lapb = {}
    for s in clips:
        n = len(glob.glob(os.path.join(D, s, '*.png')))
        room = n - args.gap - 1
        starts = sorted({min(1 + int(round(k * room / max(args.starts, 1))), room)
                         for k in range(args.starts)})
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not os.path.exists(dpath(s, 'vis', a1)):
                continue
            ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)
            v0, i0 = ld('vis', a0), ld('ir', a0)
            v1, i1 = ld('vis', a1), ld('ir', a1)
            tau = (tm - a0) / float(a1 - a0)
            g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
            with torch.inference_mode():
                f01 = m.rife(v0, v1, torch.full((1,), tau, device=dev))[0]
            mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))

            for tag, on in (('residual on', True), ('residual off', False)):
                m.residual_flow = on          # the head that predicts r0/rn
                m.warp_residual = on
                m.arm_flow_selfsup()
                with torch.inference_mode():
                    out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                    base = m._warp_base.float().clamp(0, 1)
                for nm, ten in (('base', base), ('ours', out)):
                    y = y_np(ten[0].permute(1, 2, 0).float().cpu().numpy())
                    r = metrics(y, g, msk)
                    acc.setdefault((nm, tag), []).append((r['psnr'], r['psnr_m'],
                                                         r['ssim'], r['lap']))
                if s == '1230_1154' and a0 == 330:
                    y = y_np(base[0].permute(1, 2, 0).float().cpu().numpy())
                    c = y[y0:y0 + h, x0:x0 + w]
                    lapb[tag] = (4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1]
                                 - c[1:-1, :-2] - c[1:-1, 2:]).var()
        print('%-10s done' % s, flush=True)

    print('\n%-8s %-14s %8s %8s %8s %8s  n' % ('model', 'variant', 'PSNR', 'motion', 'SSIM', 'lap'))
    for nm in ('base', 'ours'):
        for tag in ('residual on', 'residual off'):
            a = np.array(acc[(nm, tag)])
            print('%-8s %-14s %8.3f %8.3f %8.4f %8.5f  %d'
                  % (nm, tag, *a.mean(0), len(a)))
    print('\nbus text crop, base lap-var:', {k: round(v, 5) for k, v in lapb.items()})


if __name__ == '__main__':
    main()
