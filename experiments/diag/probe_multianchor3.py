"""Same as probe_multianchor2, but every anchor is warped with ORACLE flow.

probe_multianchor2 warped far anchors with constant-velocity extrapolation of
f01 (-(m+0.5)*f01), which is only valid if velocity is constant over 2-4G
frames. Real traffic accelerates and turns, so that proxy can make far anchors
look useless for reasons that have nothing to do with information.

Here the correspondence is exact: flow = spynet(mid_GT, anchor), i.e. for each
mid-frame pixel, where it lives in that anchor. This is not usable at test time
(it needs the answer) but it isolates the question "if correspondence were
perfect, would more anchors help the fusion?" from "can we estimate it?".
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--kmax', type=int, default=4)
ap.add_argument('--device', default='cpu')
args = ap.parse_args()

dev = args.device
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
G = 8


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()


def score(o, g, T, blend, mot, sta):
    eg = (o - g).abs().mean(1, keepdim=True)
    eb = (o - blend).abs().mean(1, keepdim=True)
    mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
    ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
    return ((eb < eg)[mot].float().mean().item() * 100,
            gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
            gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
            (-10 * torch.log10(((o - g) ** 2).mean())).item(),
            (-10 * torch.log10(((o - T) ** 2).mean())).item())


agg = {K: {'mean': [], 'med': [], 'orc': []} for K in range(1, args.kmax + 1)}

for v, L in SEGS:
    fs = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(fs[L]), ld(fs[L + G]), ld(fs[L + G // 2])
    ia, ib, ig = ld(IR / v / fs[L].name), ld(IR / v / fs[L + G].name), ld(IR / v / fs[L + G // 2].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)

    # anchor list in the order a model would receive them
    pals = [(a, ia), (b, ib)]
    for k in range(2, args.kmax + 1):
        mm = k - 1
        iL, iR = L - mm * G, L + (mm + 1) * G
        if iL >= 0:
            pals.append((ld(fs[iL]), ld(IR / v / fs[iL].name)))
        if iR < len(fs):
            pals.append((ld(fs[iR]), ld(IR / v / fs[iR].name)))

    with torch.inference_mode():
        cs, errs = [], []
        for (vk, ik) in pals:
            fl = m.spynet(g, vk)          # oracle: mid -> anchor
            it = m.spynet(ig, ik)
            cv, ci = flow_warp(vk, fl), flow_warp(ik, it)
            c = ftgt(cv, ci).clamp(0, 1)
            cs.append(c)
            errs.append((c - T).abs().mean(1, keepdim=True))

        for K in range(1, args.kmax + 1):
            sub = cs[:2 * K]
            es = torch.cat(errs[:2 * K], 0)
            mo = torch.cat(sub, 0).mean(0, keepdim=True)
            md = torch.cat(sub, 0).quantile(0.5, dim=0, keepdim=True)
            st = torch.cat(sub, 0)
            idx = es.argmin(0)
            best = torch.gather(st, 0, idx.unsqueeze(1).expand(1, 3, *st.shape[-2:]))
            agg[K]['mean'].append(score(mo, g, T, blend, mot, sta))
            agg[K]['med'].append(score(md, g, T, blend, mot, sta))
            agg[K]['orc'].append(score(best, g, T, blend, mot, sta))

print('oracle flow for every anchor (upper bound on correspondence)')
print('%-4s %-9s %8s %10s %10s %8s %8s' % ('K', 'fusion', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
for K in range(1, args.kmax + 1):
    for key, name in (('mean', 'mean(K)'), ('med', 'median(K)'), ('orc', 'oracle(K)')):
        r = np.array(agg[K][key]).mean(0)
        print('%-4d %-9s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (K, name, *r))
