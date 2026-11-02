"""Is the flicker the model, or the GIF encoder?

PIL writes GIFs in 8-bit paletted mode and quantises every frame independently,
so an RGB sequence that is temporally smooth can still shimmer once encoded.
This compares the flicker of the raw fused PNG frames against the same frames
after round-tripping through the saved GIF.

Usage: python diag_gif_palette.py --dir save/flicker_chk/0114_1551/fused_frames \
                                  --gif save/flicker_chk/0114_1551_fused_interp_x1_N4_f2.gif
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

to_t = transforms.ToTensor()


def d1(seq):
    return float(np.mean([(seq[i] - seq[i - 1]).abs().mean().item()
                          for i in range(1, len(seq))]))


def flick(seq):
    return float(np.mean([(seq[i] - 0.5 * (seq[i - 1] + seq[i + 1])).abs().mean().item()
                          for i in range(1, len(seq) - 1)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--gif', required=True)
    args = ap.parse_args()

    pngs = sorted(glob.glob(str(Path(args.dir) / '*.png')))
    raw = [to_t(Image.open(p).convert('RGB')) for p in pngs]

    g = Image.open(args.gif)
    gif = []
    for i in range(getattr(g, 'n_frames', 1)):
        g.seek(i)
        gif.append(to_t(g.convert('RGB')))
    n = min(len(raw), len(gif))
    raw, gif = raw[:n], gif[:n]

    print(f'frames: {n}')
    print(f'{"":<22} {"d1":>9} {"flick":>9}')
    print('-' * 42)
    print(f'{"raw fused PNG":<22} {d1(raw):>9.5f} {flick(raw):>9.5f}')
    print(f'{"after GIF encode":<22} {d1(gif):>9.5f} {flick(gif):>9.5f}')
    print(f'{"inflation":<22} {d1(gif) / d1(raw):>8.2f}x {flick(gif) / flick(raw):>8.2f}x')

    # palette size actually used
    g2 = Image.open(args.gif)
    pal = np.array(g2.convert('P').getpalette()).reshape(-1, 3) if g2.mode == 'P' else None
    if pal is not None:
        used = np.array(g2.convert('P'))
        ncolors = len(np.unique(used))
        print(f'\nGIF palette: {len(pal)} entries allocated, {ncolors} actually used in frame 0')

    # how much does quantisation cost in absolute terms
    diff = [(a - b).abs().mean().item() for a, b in zip(raw, gif)]
    print(f'mean |raw - gif| = {np.mean(diff):.5f}  (per pixel, 0..1 scale)')
    print(f'max  |raw - gif| = {np.max(diff):.5f}')

    # does the palette change between frames?
    if g2.mode == 'P':
        pals = []
        for i in range(min(n, 8)):
            g2.seek(i)
            pals.append(np.array(g2.convert('P').getpalette()[:768]))
        changes = sum(1 for i in range(1, len(pals)) if not np.array_equal(pals[i], pals[i - 1]))
        print(f'palette identical across first 8 frames: '
              f'{"no (" + str(changes) + " changes)" if changes else "yes"}')


if __name__ == '__main__':
    main()
