"""Can the layer assignment be obtained WITHOUT learning it?

The failed route: treat it as "which endpoint value is right at this pixel" and
regress it from features. Measured accuracy 47.8-55.5% -- a coin flip, because
at a silhouette the two candidates differ by a photometric blend whose direction
carries no cue.

The route tested here: layer assignment is a REGION property, and the layer
ORDER is a physical prior, not something to estimate.

  * The only things that move are vehicles; the road/sky/pavement behind them do
    not. Flow magnitude therefore separates "vehicle" from "background" with
    huge contrast -- a region-level segmentation, not a per-pixel guess.
  * A vehicle in a traffic scene occludes whatever is behind it. So the order is
    known a priori: vehicle in front. That removes the "who is in front"
    question entirely.
  * Therefore the only remaining question is "is this pixel vehicle or
    background", which is answerable from the endpoints alone.

Rule: warp both endpoint masks to t=0.5. Where they agree (both vehicle or both
background) just average -- averaging two samples of the SAME surface is good.
Where they disagree, the vehicle candidate wins.

Reported alongside: an ORACLE layer map (argmin |warp - GT|), which is the best
any 2-layer selection rule could do with a perfect mask. Comparing the two says
whether the rule family is sound and how much the mask costs.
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
    """agree -> average (same surface, denoise); disagree -> vehicle wins."""
    out = 0.5 * (w0 + w1)
    only0 = (m0 > 0.5) & (m1 <= 0.5)
    only1 = (m1 > 0.5) & (m0 <= 0.5)
    out = torch.where(only0, w0, out)
    out = torch.where(only1, w1, out)
    return out


THR = [1.0, 2.0, 4.0, 8.0]
rows = {k: [] for k in ['avg'] + ['mask@%.0f' % t for t in THR] + ['oracle_layer']}
stats = {'mag': [], 'cov': {}, 'disagree': [], 'n_two': []}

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
        base = ftgt(0.5 * wa + 0.5 * wb, 0.5 * wia + 0.5 * wib)
        mag = f01.norm(dim=1, keepdim=True)
        stats['mag'].append([float(mag.median()), float(torch.quantile(mag.flatten(), 0.9)),
                             float(torch.quantile(mag.flatten(), 0.99))])

        outs = {'avg': base}
        for t in THR:
            ma = close((mag > t).float(), 5)
            mb = close((f10.norm(dim=1, keepdim=True) > t).float(), 5)
            ma_w = (flow_warp(ma, -0.5 * f01) > 0.5).float()
            mb_w = (flow_warp(mb, -0.5 * f10) > 0.5).float()
            stats['cov'].setdefault(t, []).append(float(ma.mean()))
            if t == 2.0:
                stats['disagree'].append(float((ma_w != mb_w).float().mean()))
            outs['mask@%.0f' % t] = ftgt(rule(wa, wb, ma_w, mb_w), rule(wia, wib, ma_w, mb_w))

        d0 = (wa - g).abs().mean(dim=1, keepdim=True)
        d1 = (wb - g).abs().mean(dim=1, keepdim=True)
        take0 = d0 <= d1
        outs['oracle_layer'] = ftgt(torch.where(take0, wa, wb), torch.where(take0, wia, wib))

    e_two = None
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
    # how large is the band where the rule is actually allowed to decide?
    ma = close((f01.norm(dim=1, keepdim=True) > 2.0).float(), 5)
    mb = close((f10.norm(dim=1, keepdim=True) > 2.0).float(), 5)
    ma_w = (flow_warp(ma, -0.5 * f01) > 0.5).float()
    mb_w = (flow_warp(mb, -0.5 * f10) > 0.5).float()
    two = (mot & ((ma_w != mb_w) > 0))[0, 0]
    stats['n_two'].append(float(two.float().mean()))

print('===== flow magnitude on the endpoints (px over 8 frames) =====')
mg = np.array(stats['mag'])
print('  median |f01| = %.2f px   p90 = %.2f   p99 = %.2f'
      % tuple(mg.mean(axis=0)))
print('  -> background sits at ~%.2f px, so a static-camera prior holds' % mg[:, 0].mean())
print()
print('===== vehicle mask coverage vs threshold =====')
for t in THR:
    print('  |f| > %4.1f px : mask covers %5.1f%% of frame' % (t, np.mean(stats['cov'][t]) * 100))
print('  warped masks disagree on %5.2f%% of the frame = the band the rule decides'
      % (np.mean(stats['disagree']) * 100))
print()
print('===== outcome (same protocol as probe_compare) =====')
print('  %-14s %8s %10s %10s %8s %8s' % ('variant', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('  ' + '-' * 62)
for k, r in rows.items():
    rr = np.array(r).mean(axis=0)
    print('  %-14s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (k, *rr))
print()
print('  reference: fres_v1 (trained) = ghost 42.1 / mot 0.733 / sta 0.965 / GT 19.312 / tgt 21.967')
