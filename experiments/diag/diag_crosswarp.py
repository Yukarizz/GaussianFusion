"""Cross-warp matrix: whose flow explains whose frames?

Four combinations, all scored against the REAL tau frame of the modality being warped:

               flow from vis        flow from ir
    warp vis   ev_vv (own)           ev_iv (borrowed)
    warp ir    ei_vi (borrowed)      ei_ii (own)

If ev_iv < ev_vv inside the smoke region, infrared geometry is transferable to the
visible frame, and "share one flow field" becomes a measurable claim rather than a
slogan.  Each error is normalised by the std of the target frame it is compared to,
because infrared is roughly 3x darker than visible.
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
EPS = 1e-6
to_t = T.ToTensor()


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


def main():
    dev = 'cuda'
    model = load_model('save/run_base2/epoch_3.pth',
                       'configs/train/train-m3svd-base2.yaml', dev).eval()
    model.arm_flow_selfsup()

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
            if not os.path.exists(p(s, 'vis', a1)):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(p(s, 'vis', a0), dev), tensor(p(s, 'vis', a1), dev)
            i0, i1 = tensor(p(s, 'ir', a0), dev), tensor(p(s, 'ir', a1), dev)
            with torch.inference_mode():
                t1 = torch.full((1,), tau, device=dev)
                f01v, _, _, _ = model.rife(v0, v1, t1,
                                           return_mask=True, return_image=True)
                f01i, _ = model.rife(i0, i1, t1)
                tt = torch.full((1, 1, 1, 1), tau, device=dev)
                wvv = npi(flow_warp(v0, -(tt * f01v)))
                wiv = npi(flow_warp(v0, -(tt * f01i)))
                wvi = npi(flow_warp(i0, -(tt * f01v)))
                wii = npi(flow_warp(i0, -(tt * f01i)))
            vmid, imid = arr(p(s, 'vis', tm)), arr(p(s, 'ir', tm))
            yv, yi = yy(vmid), yy(imid)
            sv, si = yv.std() + EPS, yi.std() + EPS
            ev_vv = np.abs(yy(wvv) - yv) / sv
            ev_iv = np.abs(yy(wiv) - yv) / sv
            ei_vi = np.abs(yy(wvi) - yi) / si
            ei_ii = np.abs(yy(wii) - yi) / si
            m = ev_vv > 1.5 * ei_ii
            if m.mean() < 0.02:
                m = ev_vv > np.quantile(ev_vv, 0.75)
            acc.append(dict(
                ev_vv=ev_vv.mean(), ev_iv=ev_iv.mean(),
                ei_vi=ei_vi.mean(), ei_ii=ei_ii.mean(),
                m_ev_vv=ev_vv[m].mean(), m_ev_iv=ev_iv[m].mean(),
                m_ei_ii=ei_ii[m].mean(), m_frac=m.mean()))
        if not acc:
            continue
        r = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        r['scene'] = s
        rows.append(r)

    rows.sort(key=lambda r: -(r['m_ev_vv'] - r['m_ev_iv']))
    with open(os.path.join(GF, 'results_viz/xmod/crosswarp.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('=== ALL PIXELS (normalised by target std)')
    print('%-10s %7s %7s %7s %7s %8s' %
          ('scene', 'ev_vv', 'ev_iv', 'ei_vi', 'ei_ii', 'gain_vis'))
    for r in rows:
        print('%-10s %7.3f %7.3f %7.3f %7.3f %+8.3f' %
              (r['scene'], r['ev_vv'], r['ev_iv'], r['ei_vi'], r['ei_ii'],
               r['ev_vv'] - r['ev_iv']))

    print('\n=== INSIDE THE VISIBLE-FAIL REGION (ev_vv > 1.5*ei_ii)')
    print('%-10s %6s %8s %8s %8s %8s' %
          ('scene', 'frac', 'own_vis', 'borrow_ir', 'own_ir', 'relief'))
    for r in rows:
        print('%-10s %6.2f %8.3f %8.3f %8.3f %+8.1f%%' %
              (r['scene'], r['m_frac'], r['m_ev_vv'], r['m_ev_iv'],
               r['m_ei_ii'],
               100 * (r['m_ev_vv'] - r['m_ev_iv']) / (r['m_ev_vv'] + EPS)))

    print('\n=== mean over all scenes')
    for k in ('ev_vv', 'ev_iv', 'ei_vi', 'ei_ii', 'm_ev_vv', 'm_ev_iv', 'm_ei_ii'):
        print('  %-8s %.4f' % (k, np.mean([r[k] for r in rows])))
    print('saved', os.path.join(GF, 'results_viz/xmod/crosswarp.csv'))


if __name__ == '__main__':
    main()
