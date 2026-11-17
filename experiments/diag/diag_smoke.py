"""Find the smoke/haze clips and turn "smoke region" into a computable mask.

Criterion, per frame, no absolute threshold:
  low  = the 20% of pixels with the lowest dark-channel transmission
         (dark channel prior: a scattering medium lifts min-over-channels,
          so low t means "airlight dominated", i.e. contrast washed out)
  high = the rest

A real smoke region must show BOTH:
  vis_ratio  = hf_vis(low) / hf_vis(high)   << 1   visible contrast is lost
  ir_ratio   = hf_ir(low)  / hf_ir(high)    ~  1   infrared contrast survives
If a dark region were merely flat by nature, both ratios would drop together.
That joint test is what separates smoke from shadow and from plain dark areas.
"""
import os
import glob
import csv
import numpy as np
from scipy.ndimage import minimum_filter, laplace, uniform_filter
from PIL import Image

D = '/home/athena/code/GaussianFusion/data/M3SVD/test'
NF = 8
EPS = 1e-6


def load(p):
    return np.asarray(Image.open(p).convert('RGB')).astype(np.float32) / 255.


def y(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def main():
    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))
    rows = []
    for s in scenes:
        fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if len(fs) < 12:
            continue
        idx = np.linspace(3, len(fs) - 4, NF).astype(int)
        vr, irr, rl, rh, fr, tp = [], [], [], [], [], []
        for i in idx:
            vp = fs[i]
            ip = vp.replace('visible_Enhance', 'infrared_Enhance')
            if not os.path.exists(ip):
                continue
            v, ir = load(vp), load(ip)
            t = 1.0 - 0.95 * minimum_filter(v.min(axis=2), size=15)
            hv = uniform_filter(np.abs(laplace(y(v))), 5)
            hi = uniform_filter(np.abs(laplace(y(ir))), 5)
            tp.append(np.median(t))
            m = t <= np.percentile(t, 20)
            m = uniform_filter(m.astype(np.float32), 9) > 0.5
            if m.sum() < 0.02 * m.size:
                continue
            nm = ~m
            vr.append((hv[m].mean() + EPS) / (hv[nm].mean() + EPS))
            irr.append((hi[m].mean() + EPS) / (hi[nm].mean() + EPS))
            rl.append(hv[m].mean() / (hv[m].mean() + hi[m].mean() + EPS))
            rh.append(hv[nm].mean() / (hv[nm].mean() + hi[nm].mean() + EPS))
            fr.append(m.mean())
        if not vr:
            continue
        rows.append(dict(scene=s, t_p50=float(np.mean(tp)),
                         vis_ratio=float(np.mean(vr)),
                         ir_ratio=float(np.mean(irr)),
                         R_low=float(np.mean(rl)), R_high=float(np.mean(rh)),
                         frac=float(np.mean(fr))))

    for r in rows:
        r['score'] = max(0.0, 1.0 - r['vis_ratio']) * max(0.0, r['R_high'] - r['R_low'])
    rows.sort(key=lambda r: -r['score'])

    out = '/home/athena/code/GaussianFusion/results_viz/smoke'
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'smoke_scan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('%-10s %6s %9s %8s %7s %7s %6s' %
          ('scene', 'score', 'vis_ratio', 'ir_ratio', 'R_low', 'R_high', 'frac'))
    for r in rows:
        print('%-10s %6.3f %9.3f %8.3f %7.3f %7.3f %6.3f' %
              (r['scene'], r['score'], r['vis_ratio'], r['ir_ratio'],
               r['R_low'], r['R_high'], r['frac']))
    print('\nsaved', os.path.join(out, 'smoke_scan.csv'))


if __name__ == '__main__':
    main()
