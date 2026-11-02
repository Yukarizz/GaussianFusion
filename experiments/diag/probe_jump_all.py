"""Scan every test video for brightness discontinuities, using cheap grayscale
thumbnails (9.4 GB of PNG cannot be decoded at full resolution in reasonable time).
Also report, per video, which candidate windows are clean.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('data/M3SVD/test/visible_Enhance')
G = 8


def frame_means(vd):
    fs = sorted(vd.glob('*.png'))
    out = []
    for p in fs:
        im = Image.open(p).convert('L')
        im.thumbnail((64, 64))
        out.append(float(np.asarray(im, dtype=np.float32).mean()) / 255.0)
    return vd.name, [p.name for p in fs], out


def main():
    vids = sorted([d for d in ROOT.iterdir() if d.is_dir()])
    res = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for name, names, means in ex.map(frame_means, vids):
            res[name] = {'names': names, 'means': means}
            print('scanned', name, len(means), flush=True)

    report = {}
    tot_win = tot_bad = 0
    print()
    print('%-11s %6s %9s %9s %8s %8s' %
          ('clip', 'frames', 'median dL', 'max dL', 'jumps', 'bad win'))
    print('-' * 58)
    for name, d in res.items():
        m = np.array(d['means'])
        dl = np.abs(np.diff(m))
        med = float(np.median(dl)) if len(dl) else 0.0
        thr = max(8 * med, 0.02)
        jumps = [int(i) + 1 for i in range(len(dl)) if dl[i] > thr]
        starts = list(range(0, len(m) - G, 4))
        bad = [L for L in starts if any(L < j <= L + G for j in jumps)]
        tot_win += len(starts)
        tot_bad += len(bad)
        report[name] = {'median': med, 'jumps': jumps, 'bad_windows': bad,
                        'n_frames': len(m)}
        if jumps:
            print('%-11s %6d %9.4f %9.4f %8d %8d/%d'
                  % (name, len(m), med, float(dl.max()), len(jumps),
                     len(bad), len(starts)))
    Path('save/jump_report.json').write_text(json.dumps(report, indent=1))
    print()
    print('TOTAL windows %d  straddling a jump %d (%.1f%%)'
          % (tot_win, tot_bad, 100.0 * tot_bad / max(tot_win, 1)))
    print('videos with no jump: %d / %d'
          % (sum(1 for r in report.values() if not r['jumps']), len(report)))


if __name__ == '__main__':
    main()
