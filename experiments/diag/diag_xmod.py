"""Score each modality's flow against the REAL middle frame, per pixel.

The dataset ships the true tau frame for both modalities, so no heuristic prior is
needed to decide where visible-light motion is unusable:

    ev(x) = |warp(v0, -tau*f01_vis) - v_mid| / std(v_mid)
    ei(x) = |warp(i0, -tau*f01_ir)  - i_mid| / std(i_mid)

Dividing by each frame's own std makes the two comparable despite infrared being
roughly 3x darker.  A pixel counts as "visible flow broken" when ev > 1.5*ei.

This is also the correct definition of the target region for the paper: not
"smoke", but "where one modality's correspondence is unusable while the other's
is not" -- it covers smoke, rain, low light and overexposure with one rule.
"""
import os
import sys
import glob
import csv
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                     # noqa: E402
from models.gaussian_fusion import flow_warp           # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
GAP = 8
NP = 4
to_t = T.ToTensor()
EPS = 1e-6


def p(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def tensor(pt, dev):
    return to_t(Image.open(pt).convert('RGB')).unsqueeze(0).to(dev)


def arr(pt):
    return np.asarray(Image.open(pt).convert('RGB'), dtype=np.float32) / 255.


def yy(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def npi(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def run(ckpt, cfg, out_dir):
    dev = 'cuda'
    model = load_model(ckpt, cfg, dev).eval()
    model.arm_flow_selfsup()
    os.makedirs(out_dir, exist_ok=True)

    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))
    rows = []
    for s in scenes:
        fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if len(fs) < GAP + 2:
            continue
        room = len(fs) - GAP - 1
        starts = sorted(set(min(1 + int(round(k * room / NP)), len(fs) - GAP - 1)
                            for k in range(NP)))
        acc = []
        for a0 in starts:
            a1, tm = a0 + GAP, a0 + GAP // 2
            if not (os.path.exists(p(s, 'vis', a1)) and
                    os.path.exists(p(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(p(s, 'vis', a0), dev), tensor(p(s, 'vis', a1), dev)
            i0, i1 = tensor(p(s, 'ir', a0), dev), tensor(p(s, 'ir', a1), dev)
            with torch.inference_mode():
                t1 = torch.full((1,), tau, device=dev)
                f01v, f10v, mkv, imv = model.rife(v0, v1, t1,
                                                  return_mask=True,
                                                  return_image=True)
                f01i, f10i = model.rife(i0, i1, t1)
                tt = torch.full((1, 1, 1, 1), tau, device=dev)
                wv = flow_warp(v0, -(tt * f01v))
                wi = flow_warp(i0, -(tt * f01i))
                d = (tt * f01v - tt * f01i).norm(dim=1)[0].cpu().numpy()
                mv = (tt * f01v).norm(dim=1)[0].cpu().numpy()

            vmid, imid = arr(p(s, 'vis', tm)), arr(p(s, 'ir', tm))
            yv, yi = yy(vmid), yy(imid)
            ev = np.abs(yy(npi(wv)) - yv) / (yv.std() + EPS)
            ei = np.abs(yy(npi(wi)) - yi) / (yi.std() + EPS)
            acc.append(dict(
                ev=float(ev.mean()), ei=float(ei.mean()),
                med_d=float(np.median(d)),
                fv=float((ev > 1.5 * ei).mean()),
                fi=float((ei > 1.5 * ev).mean()),
                # restricted to genuinely moving pixels, where flow error means something
                fv_mot=float((ev > 1.5 * ei)[mv >= np.quantile(mv, 0.75)].mean())
                if (mv >= np.quantile(mv, 0.75)).any() else float('nan'),
                mv=float(mv.mean())))
        if not acc:
            continue
        r = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        r['scene'] = s
        r['n'] = len(acc)
        rows.append(r)

    rows.sort(key=lambda r: -r['fv'])
    with open(os.path.join(out_dir, 'xmod.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    hdr = ('scene', 'fv', 'fi', 'ev', 'ei', 'med_d', 'fv_mot', 'mv')
    print('%-10s %6s %6s %6s %6s %6s %7s %6s' % hdr)
    for r in rows:
        print('%-10s %6.3f %6.3f %6.3f %6.3f %6.2f %7.3f %6.2f' %
              (r['scene'], r['fv'], r['fi'], r['ev'], r['ei'],
               r['med_d'], r['fv_mot'], r['mv']))
    print('\nlegend fv=frac pixels where visible flow is worse (ev>1.5*ei)')
    print('saved', os.path.join(out_dir, 'xmod.csv'))
    return rows


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'save/run_base2/epoch_3.pth'
    cfg = (sys.argv[2] if len(sys.argv) > 2
           else 'configs/train/train-m3svd-base2.yaml')
    run(ckpt, cfg, os.path.join(GF, 'results_viz/xmod'))
