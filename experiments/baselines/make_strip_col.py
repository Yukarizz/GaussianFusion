"""Build the 'strip' column's two images per scene row and stash them in a copy
of the figure cache.

Full-frame row: our tau=1/2 output with the slit band highlighted, so the reader
can see WHERE the column comes from (a window 20 px wide inside the boxed
region).
Enlarged row: the slit scan itself -- the same 20 px window cut out of the frame
at tau = 0.1 ... 0.9 and laid side by side.  Nothing is averaged, so the figure
adds no blur; what changes from tile to tile is the displacement the model
actually synthesised.
"""
import argparse
import pickle

import numpy as np

import sys
sys.path.insert(0, '.')

CITIES = {'bus': '1230_1154', 'smoke': '0118_1803', 'night crowd': '0115_1834'}
SW = 20          # tile width in pixels
BAND = (1.00, 0.82, 0.20)


def best_x(F, y0, h, x0, w):
    """The slit sits on the column that changes most across tau, inside the box.

    Chosen from the model's own nine outputs, not from the visible frame, so the
    window lands on whatever the model actually moved -- for the bus that is the
    wheel, for the crowd the legs.
    """
    Y = np.stack([0.299 * F[k][..., 0] + 0.587 * F[k][..., 1] + 0.114 * F[k][..., 2]
                  for k in range(F.shape[0])])
    sd = Y[:, y0:y0 + h, :].std(0).mean(0)          # per column, over the window
    lo = int(x0 + 0.15 * w)
    hi = int(x0 + 0.85 * w)
    return int(np.clip(lo + np.argmax(sd[lo:hi]), 0, F.shape[2] - 1))


def scan(F, y0, xc, h, sw=SW):
    H, W = F.shape[1:3]
    xs = int(np.clip(xc - sw // 2, 0, W - sw))
    tiles = [F[k][y0:y0 + h, xs:xs + sw] for k in range(F.shape[0])]
    out = np.concatenate([np.pad(t, ((0, 0), (0, 1), (0, 0)), constant_values=1.0)
                          for t in tiles[:-1]] + [tiles[-1]], axis=1)
    return out, xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results_viz/paper/lc_final.pkl')
    ap.add_argument('--pkl', default='results_viz/paper/blend_tau.pkl')
    ap.add_argument('--out', default='results_viz/paper/lc_final_strip.pkl')
    args = ap.parse_args()

    rows = pickle.load(open(args.cache, 'rb'))
    res = pickle.load(open(args.pkl, 'rb'))
    for d in rows:
        F = res[d['note']]['frames']
        y0, x0, h, w = d['box']
        xc = best_x(F, y0, h, x0, w)
        sc, xs = scan(F, y0, xc, h)
        full = np.asarray(d['rgb']['ours']).astype(np.float32) / 255.0
        band = full.copy()
        band[y0:y0 + h, xs:xs + SW] = (0.35 * full[y0:y0 + h, xs:xs + SW]
                                       + 0.65 * np.array(BAND, dtype=np.float32))
        d['strip_full'] = band
        d['strip_crop'] = sc
        print('%-12s  slit x=%d..%d  scan %s' % (d['note'], xs, xs + SW, sc.shape))
    with open(args.out, 'wb') as f:
        pickle.dump(rows, f)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
