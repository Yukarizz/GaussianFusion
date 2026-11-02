"""Layer map, attempt 2: compensate ego-motion, then segment.

probe_layermask.py showed the camera is MOVING (median |f01| = 11.6 px), so
"large flow = vehicle" is meaningless -- the whole image moves. But a moving
camera does not break the idea, it only changes the estimator:

  the background follows ONE coherent global motion; a vehicle does not.
  so: fit the global motion, subtract it, and the residual is the vehicle.

This also explains why the raw-magnitude mask still helped a little: the band
where the two warped masks disagree is exactly the disocclusion band, and the
"vehicle side wins" tie-break is right there more often than averaging.

Reported: residual statistics after global-motion removal (does a translation
suffice, or is there rotation/zoom?), mask coverage, and the full metric set.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
import torch.nn.functional as F
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-fres.yaml')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(args.cfg))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.ckpt, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()


def close(x, k):
    x = F.max_pool2d(x, k, 1, k // 2)
    return -F.max_pool2d(-x, k, 1, k // 2)


def rule(w0, w1, m0, m1):
    out = 0.5 * (w0 + w1)
    out = torch.where((m0 > 0.5) & (m1 <= 0.5), w0, out)
    out = torch.where((m1 > 0.5) & (m0 <= 0.5), w1, out)
    return out


def ego_resid(flow):
    """robust global translation = spatial median; residual = independent motion"""
    H, W = flow.shape[-2:]
    fy = flow[0, 1].reshape(-1)
    fx = flow[0, 0].reshape(-1)
    ty = fy.median()
    tx = fx.median()
    r = ((flow[0, 1] - ty) ** 2 + (flow[0, 0] - tx) ** 2).sqrt()[None, None]
    return r, float(tx), float(ty)


THR = [1.0, 2.0, 3.0, 5.0]
rows = {k: [] for k in ['avg'] + ['ego@%.0f' % t for t in THR] + ['ego@%.0f+gt' % 2.0, 'oracle_layer']}
st = {'res': [], 'bgp90': [], 'cov': {}, 'dis': []}

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)

    with torch.inference_mode():
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        wa, wia = flow_warp(a, -0.5 * f01), flow_warp(ia, -0.5 * f01)
        wb, wib = flow_warp(b, -0.5 * f10), flow_warp(ib, -0.5 * f10)
        outs = {'avg': ftgt(0.5 * wa + 0.5 * wb, 0.5 * wia + 0.5 * wib)}

        r0, tx, ty = ego_resid(f01)
        r1, tx1, ty1 = ego_resid(f10)
        st['res'].append([float(r0.median()), float(torch.quantile(r0.flatten(), 0.5)),
                          float(torch.quantile(r0.flatten(), 0.99))])
        st['bgp90'].append([float(torch.quantile(r0.flatten(), 0.80)),
                            float(torch.quantile(r0.flatten(), 0.90))])
        st.setdefault('glob', []).append([tx, ty, tx1, ty1])

        for t in THR:
            ma = close((r0 > t).float(), 7)
            mb = close((r1 > t).float(), 7)
            ma_w = (flow_warp(ma, -0.5 * f01) > 0.5).float()
            mb_w = (flow_warp(mb, -0.5 * f10) > 0.5).float()
            st['cov'].setdefault(t, []).append(float(ma.mean()))
            if t == 2.0:
                st['dis'].append(float((ma_w != mb_w).float().mean()))
            outs['ego@%.0f' % t] = ftgt(rule(wa, wb, ma_w, mb_w), rule(wia, wib, ma_w, mb_w))

        # dilate the mask so the whole silhouette band is covered (the interior
        # of the car is already "agreed" by both masks; what matters is coverage)
        ma = close((r0 > 2.0).float(), 9)
        mb = close((r1 > 2.0).float(), 9)
        ma_w = F.max_pool2d(flow_warp(ma, -0.5 * f01), 5, 1, 2)
        mb_w = F.max_pool2d(flow_warp(mb, -0.5 * f10), 5, 1, 2)
        outs['ego@2+gt'] = ftgt(rule(wa, wb, ma_w, mb_w), rule(wia, wib, ma_w, mb_w))

        d0 = (wa - g).abs().mean(dim=1, keepdim=True)
        d1 = (wb - g).abs().mean(dim=1, keepdim=True)
        take0 = d0 <= d1
        outs['oracle_layer'] = ftgt(torch.where(take0, wa, wb), torch.where(take0, wia, wib))

    for k, o in outs.items():
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        rows[k].append(((eb < eg)[mot].float().mean().item() * 100,
                        gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                        gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
                        (-10 * torch.log10(((o - g) ** 2).mean())).item(),
                        (-10 * torch.log10(((o - T) ** 2).mean())).item()))

print('===== ego-motion estimate (global translation, spatial median) =====')
gl = np.array(st['glob'])
print('  f01 global (tx,ty) per clip:')
for i, (v_, _) in enumerate(SEGS):
    print('    %-11s (%6.2f, %6.2f)   f10 (%6.2f, %6.2f)' % (v_, gl[i, 0], gl[i, 1], gl[i, 2], gl[i, 3]))
print('  residual after removal: median %.2f px, p80 %.2f, p90 %.2f, p99 %.2f'
      % (np.mean([x[0] for x in st['res']]), np.mean([x[0] for x in st['bgp90']]),
         np.mean([x[1] for x in st['bgp90']]), np.mean([x[2] for x in st['res']])))
print()
print('===== ego-compensated vehicle mask =====')
for t in THR:
    print('  residual > %3.1f px : covers %5.1f%% of frame' % (t, np.mean(st['cov'][t]) * 100))
print('  warped masks disagree on %5.2f%% of frame' % (np.mean(st['dis']) * 100))
print()
print('===== outcome =====')
print('  %-14s %8s %10s %10s %8s %8s' % ('variant', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('  ' + '-' * 62)
for k, r in rows.items():
    rr = np.array(r).mean(axis=0)
    print('  %-14s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (k, *rr))
print()
print('  reference: fres_v1 (trained) = 42.1 / 0.733 / 0.965 / 19.312 / 21.967')
