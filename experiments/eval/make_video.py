"""Encode a fused frame directory to MP4 (and optionally GIF) for a fair look.

GIF cannot carry a 60 fps timeline: PIL stores frame delays in centiseconds, so
1000/60 = 16.7 ms becomes 20 ms, and browsers clamp short delays further.  The
result is judder that reads as flicker and has nothing to do with the model.

Usage:
  python make_video.py --dir save/x/0114_1551/fused_frames --fps 60 --out save/x_clip
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--fps', type=float, default=60)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gif', action='store_true')
    ap.add_argument('--scale', type=float, default=1.0)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.dir) / '*.png')))
    if not files:
        raise SystemExit(f'no png in {args.dir}')
    print(f'{len(files)} frames at {args.fps} fps -> {len(files) / args.fps:.2f} s')

    frames = [Image.open(f).convert('RGB') for f in files]
    if args.scale != 1.0:
        w = int(frames[0].width * args.scale)
        h = int(frames[0].height * args.scale)
        frames = [f.resize((w, h), Image.LANCZOS) for f in frames]
    w, h = frames[0].size
    # h264 wants even dimensions
    w2, h2 = w - w % 2, h - h % 2
    if (w2, h2) != (w, h):
        frames = [f.crop((0, 0, w2, h2)) for f in frames]

    mp4 = f'{args.out}.mp4'
    vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w2, h2))
    for f in frames:
        vw.write(cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR))
    vw.release()
    print(f'wrote {mp4}')

    if args.gif:
        gp = f'{args.out}.gif'
        dur = max(1, round(1000.0 / args.fps))
        frames[0].save(gp, save_all=True, append_images=frames[1:],
                       duration=dur, loop=0, optimize=False)
        print(f'wrote {gp}  (frame delay {dur} ms -> {1000.0 / dur:.1f} fps effective)')


if __name__ == '__main__':
    main()
