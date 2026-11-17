"""Merge chunked evaluation JSONs and print the comparison table.

    python experiments/eval/merge_chunks.py tc base blend

Reads save/chunk_<tag>_*.json (produced by run_eval_parallel.sh), averages at the
video level (each chunk scores the same ~147 frames per video, so a macro average
over videos is within rounding of the frame-level mean), and writes
save/eval_merged_<tag>.json.
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAVE = ROOT / 'save'

ORDER = ['mi', 'vif', 'qabf', 'ssim', 'mef_ssim', 'biswe', 'ms2r']
LOWER_BETTER = {'biswe', 'ms2r'}


def load_tag(tag):
    vids = {}
    for p in sorted(glob.glob(str(SAVE / ('chunk_%s_*.json' % tag)))):
        d = json.load(open(p))
        vids.update(d['per_video'])
    if not vids:
        return None
    overall = {}
    for k in ORDER:
        vals = [v[k] for v in vids.values() if k in v]
        if vals:
            overall[k] = sum(vals) / len(vals)
    return {'overall': overall, 'per_video': vids}


def fmt(tag, res):
    cells = []
    for k in ORDER:
        if k not in res['overall']:
            continue
        v = res['overall'][k]
        cells.append('%s=%.4f' % (k, v))
    return '%-6s n=%2d  %s' % (tag, len(res['per_video']), '  '.join(cells))


def main():
    tags = sys.argv[1:] or ['tc', 'base', 'blend']
    results = {}
    for t in tags:
        r = load_tag(t)
        if r is None:
            print('missing chunks for', t)
            continue
        results[t] = r
        out = SAVE / ('eval_merged_%s.json' % t)
        json.dump(r, out, indent=2)
        print(fmt(t, r))
        print('  ->', out)

    if len(results) < 2:
        return
    print('\n---- per-video deltas (reference = first tag) ----')
    ref_tag = tags[0]
    ref = results[ref_tag]['per_video']
    for t in tags[1:]:
        if t not in results:
            continue
        cur = results[t]['per_video']
        common = sorted(set(ref) & set(cur))
        deltas = {}
        for k in ORDER:
            d = [ref[v][k] - cur[v][k] for v in common if k in ref[v] and k in cur[v]]
            if d:
                deltas[k] = sum(d) / len(d)
        cells = []
        for k in ORDER:
            if k not in deltas:
                continue
            sign = '↓' if k in LOWER_BETTER else '↑'
            cells.append('%s%s=%+.4f' % (k, sign, deltas[k]))
        print('%-6s (n=%d)  %s' % (t + '-' + ref_tag, len(common), '  '.join(cells)))
    print('\n(↓ lower is better for biswe/ms2r, ↑ higher is better otherwise; '
          'deltas are ref - other, so positive means the reference is better)')


if __name__ == '__main__':
    main()
