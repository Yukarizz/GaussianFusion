"""Add MP4 output to demo_fusion.py.

GIF stores frame delays in centiseconds, so 1000/60 = 16.7 ms is written as
10 ms -> a 60 fps fused clip actually plays at 100 fps, i.e. 1.67x too fast and
with irregular frame drops in most viewers. That reads as severe flicker.
MP4 carries an exact timebase, so add --save_mp4 and write one next to the GIF.
"""
import io
import re

P = '/home/zeyang/code/GaussianFusion/demo_fusion.py'
s = io.open(P, encoding='utf-8').read()

if '--save_mp4' in s:
    print('already patched')
    raise SystemExit(0)

# 1) import cv2 lazily inside the writer helper
helper = '''

def save_mp4(frames, path, fps):
    """Write frames to MP4 with an exact timebase (GIF cannot do 60 fps).

    GIF frame delays are stored in centiseconds, so 16.7 ms becomes 10 ms and the
    clip plays 1.67x too fast; that is the main source of perceived flicker.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        print('[demo] cv2 not available, skipping MP4')
        return
    if not frames:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2          # h264 needs even dimensions
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(np.array(f.crop((0, 0, w, h))), cv2.COLOR_RGB2BGR))
    vw.release()
    print(f'[demo] wrote {path} ({len(frames)} frames @ {fps:g} fps)')


def save_gif(frames, path, fps=30, loop=0):'''

s = s.replace('\n\ndef save_gif(frames, path, fps=30, loop=0):', helper, 1)

# 2) call it right after save_gif in the M3SVD test loop
old = """        save_gif(
            fused_frames,
            output_dir / f'{video}_fused_interp_x{scale_h:g}_N{args.anchor_interval}_f{interp_factor}.gif',
            fps=fused_fps,
        )"""
new = """        save_gif(
            fused_frames,
            output_dir / f'{video}_fused_interp_x{scale_h:g}_N{args.anchor_interval}_f{interp_factor}.gif',
            fps=fused_fps,
        )
        if args.save_mp4:
            save_mp4(
                fused_frames,
                output_dir / f'{video}_fused_interp_x{scale_h:g}_N{args.anchor_interval}_f{interp_factor}.mp4',
                fps=fused_fps,
            )"""
assert old in s, 'save_gif call not found'
s = s.replace(old, new, 1)

# 3) CLI flag
anchor = "    parser.add_argument('--save_frames', action='store_true',"
assert anchor in s
s = s.replace(anchor, "    parser.add_argument('--save_mp4', action='store_true',\n"
                      "                        help='Also write MP4 (exact fps; GIF cannot represent 60fps)')\n"
                      + anchor, 1)

io.open(P, 'w', encoding='utf-8').write(s)
print('patched demo_fusion.py')
