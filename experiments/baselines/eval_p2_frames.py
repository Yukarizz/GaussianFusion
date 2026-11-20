"""P2: video-fusion models, evaluated on every interior frame.

UniVF takes 5 consecutive frames per modality and emits 3 fused frames, the
middle of which corresponds to the centre input frame.  So for frame i we hand
it [i-2 .. i+2] and keep output slot 1.  That is the model's own definition of
the task, not something bent to our advantage: it sees frame i and is asked to
fuse it, which makes P2 a same-instant comparison and puts it in a different
group from P1 by construction.

GT is max(Y_vis_i, Y_ir_i) at the frame that exists, and the metric functions
and motion-region mask are the same ones eval_tau uses, so rows here are
comparable to the P1 table and to each other -- but not to the gap-8 tables.

Range: i needs i-2 >= 1 and i+2 <= n, so a clip of n frames yields n-4 rows.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

import eval_tau as E
from eval_tau import arr, y_np, maxy_y, metrics, path

VF = '/home/athena/code/baselines/VF-Bench'
GF = '/home/athena/code/GaussianFusion'
D = os.path.join(GF, 'data/M3SVD/test')


def load_univf(ckpt, dev):
    """UniVF resolves its flow weights relative to the repo, so the import and
    the load have to happen with that as cwd; the rest of the script does not."""
    here = os.getcwd()
    sys.path.insert(0, VF)
    os.chdir(VF)
    try:
        from omegaconf import OmegaConf
        from src.model.net import VideoFusion
        cfg = OmegaConf.load(os.path.join(VF, 'config/train/ivf-train.yaml'))
        m = VideoFusion(model_config=cfg).to(dev).eval()
        sd = torch.load(os.path.join(VF, ckpt), map_location=dev)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print('[univf] missing=%d unexpected=%d' % (len(missing), len(unexpected)))
    finally:
        os.chdir(here)
    return m


def load5(scene, mod, frames, dev):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    xs = []
    for f in frames:
        p = os.path.join(D, sub, scene, '%06d.png' % f)
        a = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
        xs.append(torch.from_numpy(a).permute(2, 0, 1))
    return torch.stack(xs, dim=0).unsqueeze(0).to(dev)      # [1,5,3,H,W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/UniVF-IVF/checkpoint/latest/model.pth')
    ap.add_argument('--scenes', default='')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--out', default='results_viz/baselines/p2_frames.csv')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_univf(args.ckpt, dev)

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows = []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 6:
            continue
        idx = list(range(3, n - 1))[::args.stride]     # i-2 >= 1, i+2 <= n
        if args.max_frames:
            idx = idx[:args.max_frames]
        for i in idx:
            frames = list(range(i - 2, i + 3))
            vis = load5(s, 'vis', frames, dev)
            ir = load5(s, 'ir', frames, dev)
            with torch.inference_mode():
                pred, _ = model(ir, vis)
            fused = pred[0, 1].float().cpu().numpy().transpose(1, 2, 0)

            # motion region from the same rule as everything else: top-quartile
            # |flow|, here the flow RIFE estimates between i-1 and i+1
            from eval_tau import tensor
            from models.gaussian_fusion import flow_warp        # noqa: F401
            g_vis, i_vis = tensor(path(s, 'vis', i - 1), dev), tensor(path(s, 'vis', i + 1), dev)
            with torch.inference_mode():
                f01, f10 = model_flow(g_vis, i_vis, dev)
            mag = (0.5 * f01).norm(dim=1)[0].cpu().numpy()

            vis_gt, ir_gt = arr(path(s, 'vis', i)), arr(path(s, 'ir', i))
            g = maxy_y(vis_gt, ir_gt)
            msk = mag >= float(np.quantile(mag, 0.75))
            r = metrics(y_np(fused), g, msk)
            rows.append(dict(scene=s, i=i, method='univf', protocol='P2', **r))
        print('%-10s %d frames' % (s, len(idx)))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\nsaved %s (%d rows)' % (args.out, len(rows)))
    v = rows
    print('%-10s %8s %8s %9s %8s %7s' % ('method', 'PSNR', 'SSIM', 'PSNR_mot',
                                         'lap', 'n'))
    print('%-10s %8.3f %8.4f %9.3f %8.5f %7d' % (
        'univf', np.mean([x['psnr'] for x in v]),
        np.mean([x['ssim'] for x in v]),
        np.mean([x['psnr_m'] for x in v]),
        np.mean([x['lap'] for x in v]), len(v)))


_model_flow = None


def model_flow(v0, v1, dev):
    global _model_flow
    if _model_flow is None:
        from models.rife_flow import RifeFlow
        _model_flow = RifeFlow('/home/athena/vfi/rife49.onnx', scale=1.0).to(dev).eval()
    t = torch.full((1,), 0.5, device=dev)
    return _model_flow(v0, v1, t)


if __name__ == '__main__':
    main()
