"""How much of the layer map can be labelled at all, and what is it worth?

oracle_layer (perfect per-pixel layer map) is the ceiling. A trained segmenter
cannot be perfect, but it does not need to be: the layer assignment is only
ambiguous where the two candidates are photometrically close, and there the
choice does not matter. This measures the ABSTAINING version:

    conf  = |e0 - e1|            (how sure the two layers disagree)
    label = argmin(e0, e1)       (which layer wins)
    out   = where(conf > tau, argmin_layer, average)

That is the realistic target for a segmentation head: it says how much of the
payoff survives when the layer map is trusted only where it is decidable, and
it also gives the label coverage a partially-supervised segmenter would get.
"""
import sys, torch, yaml, numpy as np, kornia
import torch.nn.functional as F
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

dev = "cuda"; to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance"); IR = Path("data/M3SVD/test/infrared_Enhance")

def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)

def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)

cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
d = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

TAUS = [0.01, 0.02, 0.05, 0.10]
rows = {t: [] for t in TAUS}
cov = {t: [] for t in TAUS}
rej = []

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1); T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)
    with torch.inference_mode():
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        wa, wia = flow_warp(a, -0.5 * f01), flow_warp(ia, -0.5 * f01)
        wb, wib = flow_warp(b, -0.5 * f10), flow_warp(ib, -0.5 * f10)
        avg = ftgt(0.5 * wa + 0.5 * wb, 0.5 * wia + 0.5 * wib)
        e0 = (wa - g).abs().mean(dim=1, keepdim=True)
        e1 = (wb - g).abs().mean(dim=1, keepdim=True)
        conf = (e0 - e1).abs()
        take0 = e0 <= e1
        # label coverage: how often is the decision actually decidable?
        rej.append(float((conf > 0.05).float().mean()))
        outs = {}
        for t in TAUS:
            sel = conf > t
            outs[t] = ftgt(torch.where(sel, torch.where(take0, wa, wb), 0.5 * wa + 0.5 * wb),
                           torch.where(sel, torch.where(take0, wia, wib), 0.5 * wia + 0.5 * wib))
            cov[t].append(float(sel.float().mean()))
        # pure oracle and pure average as bookends
        outs['orc'] = ftgt(torch.where(take0, wa, wb), torch.where(take0, wia, wib))
        outs['avg'] = avg
    for k, o in outs.items():
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o)); ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        rows.setdefault(k, []).append(((eb < eg)[mot].float().mean().item() * 100,
            gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
            gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
            (-10 * torch.log10(((o - g) ** 2).mean())).item(),
            (-10 * torch.log10(((o - T) ** 2).mean())).item()))

print('===== decisiveness of a GT-derived layer label =====')
for t in TAUS:
    print('  |e0-e1| > %.2f : label exists for %5.1f%% of the frame' % (t, np.mean(cov[t]) * 100))
print()
print('  %-10s %8s %10s %10s %8s %8s' % ('variant', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('  ' + '-' * 58)
for k in ['avg'] + TAUS + ['orc']:
    lab = 'avg' if k == 'avg' else ('oracle' if k == 'orc' else 'abstain %.2f' % k)
    rr = np.array(rows[k]).mean(axis=0)
    print('  %-10s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (lab, *rr))
