"""Naive alpha-blend baseline scored with the same metric stack.

Fused frame at time t is the midpoint of the two anchors: 0.5*(vis[t-1]+vis[t+1]).
This is the degenerate reference we need for two reasons:

  * it is what a "no temporal model" solution looks like, and
  * BiSWE is *known* to be minimised by linear blending, so without this row a
    low BiSWE on our model proves nothing.

Usage:
    python experiments/eval/eval_blend.py --videos 0111_1716 --max_frames 12
    python experiments/eval/eval_blend.py --output save/eval_blend.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import metrics as M
from demo_fusion import load_rgb, common_frames, select_videos, parse_scale
from evaluate_metrics import evaluate_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='data/M3SVD/test')
    ap.add_argument('--metrics', default='ssim,mef_ssim,vif,mi,qabf,biswe,ms2r')
    ap.add_argument('--output', default='save/eval_blend.json')
    ap.add_argument('--videos', default=None)
    ap.add_argument('--max_videos', type=int, default=None)
    ap.add_argument('--max_frames', type=int, default=None)
    ap.add_argument('--scale', default='1.0')
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--occ_threshold', type=float, default=1.0)
    ap.add_argument('--no_occlusion', action='store_true')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    metric_set = {m.strip().lower() for m in args.metrics.split(',') if m.strip()}
    scale_h, scale_w = parse_scale(args.scale)
    scale = (scale_h, scale_w)
    to_tensor = transforms.ToTensor()

    flow_eval = None
    if metric_set & set(M.FLOW_METRICS):
        flow_eval = M.build_flow_metrics(device, occ_threshold=args.occ_threshold)

    videos = select_videos(args.data_root, args.videos, args.max_videos)
    all_results, global_acc = {}, defaultdict(list)

    for video in tqdm(videos, desc='videos'):
        frame_pairs = common_frames(args.data_root, video)
        n = len(frame_pairs)
        if args.max_frames:
            n = min(n, args.max_frames)
            frame_pairs = frame_pairs[:n]
        if n < 5:
            print('skip', video, 'frames', n)
            continue

        # Keep everything on CPU: evaluate_metrics moves single frames/clips to the
        # device on demand, which is what keeps parallel workers inside 11 GB.
        vis = [to_tensor(load_rgb(frame_pairs[i][0])) for i in range(n)]
        fused = [None] * n
        for t in range(1, n - 1):
            fused[t] = (0.5 * (vis[t - 1] + vis[t + 1])).clamp(0, 1)

        per_metric = evaluate_video(
            None, flow_eval, frame_pairs, metric_set, device, scale,
            to_tensor, max_frames=args.max_frames,
            biswe_occ=not args.no_occlusion,
            preloaded_fused=(fused, n))

        video_mean = {k: (sum(v) / len(v) if v else float('nan'))
                      for k, v in per_metric.items()}
        all_results[video] = video_mean
        for k, v in per_metric.items():
            global_acc[k].extend(v)
        print('[' + video + '] ' + '  '.join(
            '%s=%.4f' % (k, video_mean[k]) for k in sorted(video_mean)))

    overall = {k: (sum(v) / len(v) if v else float('nan'))
               for k, v in global_acc.items()}
    print('\n================ Overall (blend) ================')
    for k in sorted(overall):
        print('  %9s: %.6f' % (k, overall[k]))

    out = {'overall': overall, 'per_video': all_results,
           'config': {'baseline': 'alpha-blend midpoint', 'data_root': args.data_root,
                      'metrics': sorted(metric_set),
                      'occ_threshold': args.occ_threshold,
                      'use_occlusion': not args.no_occlusion}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print('saved', args.output)


if __name__ == '__main__':
    main()
