"""Paired comparison of our row against any other row in a baselines csv.

Same clip, same anchor start, same tau -- the only thing that changes is the
method.  A 0.05 dB gap on a 90-sample set with a 4.5 dB spread across clips is
invisible in a mean, so the mean is not the test; the per-pair difference is.

  wins    how many pairs we are better on
  t       mean(diff) / stderr(diff); sign is ours - theirs
"""
import argparse
import csv
import collections

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results_viz/baselines/rows_lsq.csv')
    ap.add_argument('--ours', default='ours')
    ap.add_argument('--metric', default='psnr')
    ap.add_argument('--vs', default='')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    key = {}
    for r in rows:
        key[(r['method'], r['protocol'], r['scene'], r['a0'])] = float(r[args.metric])
    ours = {(r['scene'], r['a0']): float(r[args.metric])
            for r in rows if r['method'] == args.ours}

    targets = []
    for r in rows:
        t = (r['method'], r['protocol'])
        if r['method'] == args.ours or t in targets:
            continue
        targets.append(t)

    if args.vs:
        want = args.vs.split(',')
        targets = [t for t in targets if t[0] in want]

    print('metric = %s   ours vs the rest   (%d pairs)\n' % (args.metric, len(ours)))
    print('%-22s %9s %8s %7s %8s' % ('vs', 'mean diff', 'stderr', 'wins', 't'))
    for t in targets:
        d = []
        for (s, a0), v in ours.items():
            k = (t[0], t[1], s, a0)
            if k in key:
                d.append(v - key[k])
        if len(d) < 5:
            continue
        d = np.array(d)
        se = d.std(ddof=1) / np.sqrt(len(d))
        tval = d.mean() / se if se > 0 else 0.0
        print('%-22s %+9.3f %8.3f %6d/%d %+8.2f' % (
            t[0] + ('' if t[1] == '-' else ' [%s]' % t[1]),
            d.mean(), se, int((d > 0).sum()), len(d), tval))


if __name__ == '__main__':
    main()
