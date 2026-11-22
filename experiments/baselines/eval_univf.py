"""Put UniVF into the comparison table on the same 90 pairs.

UniVF cannot enter the anchor-only group: to emit frame t it must be given frame
t.  So it is scored on the identical 90 windows, with the identical metric code
and the identical motion mask, and reported in the "sees the true frame" block
of the main table -- the group that exists to price what synthesis costs.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/eval_univf.py
"""
import argparse
import csv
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
from univf_m3svd import UniVF, luma


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--out', default='results_viz/baselines/univf_pairs.csv')
    args = ap.parse_args()
    dev = 'cuda'
    to_t = T.ToTensor()

    ours = load_model(args.ckpt, args.cfg, dev).eval()
    uv = UniVF(dev)

    def tp(s, mod, i):
        sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
        return to_t(Image.open(path(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

    rows = []
    for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 12:
            continue
        # exactly eval_tau.py's sampling: room/3, room*2/3, not quartiles
        room = n - 8 - 1
        starts = sorted(set(min(1 + int(round(k * room / 3)), n - 9)
                            for k in range(3)))
        for a0 in starts:
            a1, tm = a0 + 8, a0 + 4
            ours.arm_flow_selfsup()
            with torch.inference_mode():
                pred = ours(tp(s, 'vis', a0), tp(s, 'ir', a0),
                            tp(s, 'vis', a1), tp(s, 'ir', a1),
                            scale=(1.0, 1.0), tau=0.5)
                # the mask eval_tau.py uses: the frozen interpolator's own f01,
                # not the model's internal (BFEC-adjusted) flow
                f01m, _ = ours.rife(tp(s, 'vis', a0), tp(s, 'vis', a1),
                                    torch.full((1,), 0.5, device=dev))
                mag = (0.5 * f01m).norm(dim=1)[0].float().cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))     # same mask for both rows
            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            ro = metrics(y_np(np_img(pred)), g, msk)
            ru = metrics(luma(uv.window(s, tm)), g, msk)
            row = dict(scene=s, a0=a0, t=tm)
            row.update({'ours_' + k: v for k, v in ro.items()})
            row.update({'univf_' + k: v for k, v in ru.items()})
            row['d_psnr'] = ru['psnr'] - ro['psnr']
            row['d_mot'] = ru['psnr_m'] - ro['psnr_m']
            rows.append(row)
            print('%-12s t=%3d  ours %.3f  univf %.3f  (%+.3f)'
                  % (s, tm, ro['psnr'], ru['psnr'], row['d_psnr']))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    d = np.array([r['d_psnr'] for r in rows])
    dm = np.array([r['d_mot'] for r in rows])
    tval = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    for tag in ('univf', 'ours'):
        print('%-6s %.4f / %.4f / %.4f / %.5f' % (
            tag,
            np.mean([r[tag + '_psnr'] for r in rows]),
            np.mean([r[tag + '_ssim'] for r in rows]),
            np.mean([r[tag + '_psnr_m'] for r in rows]),
            np.mean([r[tag + '_lap'] for r in rows])))
    print('n=%d  paired univf - ours: PSNR %+.4f (t=%+.2f, %d/%d wins)  motion %+.4f'
          % (len(rows), d.mean(), tval, int((d > 0).sum()), len(d), dm.mean()))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
