"""Multi-anchor fusion, measured with the exact probe_compare protocol.

probe_multianchor answered "is there information in far anchors" using
min-over-candidates, which is an oracle. A trained model does not pick a
candidate, it fuses them -- so this probe evaluates the two fusions a model
could realistically approximate:

    mean   uniform average of all warped candidates (K=1 is the warpt baseline)
    med    per-pixel median (robust to a single bad anchor)

and reports the same four numbers as probe_compare (ghost% / sharp_mot /
->GT / ->tgt) plus the privileged oracle-select row, so the ladder stays
consistent with probe_floor2.

Blend reference is fixed at 0.5*(a+b) for every K: adding anchors does not
change the two observed endpoints, which is what the ghosting complaint is
about. Motion band = top 5% of |g - blend|, exactly as in probe_compare.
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
coh = []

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

    with torch.inference_mode():
        f01 = m.spynet(a, b)
        f10 = m.spynet(b, a)

        def cand(vk, ik, flow):
            cv, ci = flow_warp(vk, flow), flow_warp(ik, flow)
            if cv.shape[-2:] != T.shape[-2:]:
                cv = F.interpolate(cv, size=T.shape[-2:], mode='bilinear', align_corners=False)
                ci = F.interpolate(ci, size=T.shape[-2:], mode='bilinear', align_corners=False)
            return ftgt(cv, ci).clamp(0, 1)

        cs = [cand(a, ia, -0.5 * f01), cand(b, ib, -0.5 * f10)]
        errs = [(c - T).abs().mean(1, keepdim=True) for c in cs]
        for k in range(2, args.kmax + 1):
            mm = k - 1
            iL, iR = L - mm * G, L + (mm + 1) * G
            if iL >= 0:
                c = cand(ld(fs[iL]), ld(IR / v / fs[iL].name), -(mm + 0.5) * f01)
                cs.append(c)
                errs.append((c - T).abs().mean(1, keepdim=True))
            if iR < len(fs):
                c = cand(ld(fs[iR]), ld(IR / v / fs[iR].name), (mm + 0.5) * f01)
                cs.append(c)
                errs.append((c - T).abs().mean(1, keepdim=True))

        for K in range(1, args.kmax + 1):
            sub = cs[:2 * K]
            mo = torch.cat(sub, 0).mean(0, keepdim=True)
            md = torch.cat(sub, 0).quantile(0.5, dim=0, keepdim=True)
            es = torch.cat(errs[:2 * K], 0)
            st = torch.cat(sub, 0)
            idx = es.argmin(0)                                  # (1,H,W)
            best = torch.gather(st, 0, idx.unsqueeze(1).expand(1, 3, *st.shape[-2:]))
            agg[K]['mean'].append(score(mo, g, T, blend, mot, sta))
            agg[K]['med'].append(score(md, g, T, blend, mot, sta))
            agg[K]['orc'].append(score(best, g, T, blend, mot, sta))
            if K == 1:
                fail = es.min(0, keepdim=True)[0] > 0.16
                fl = fail.float()
                k5 = torch.ones(1, 1, 5, 5, device=fl.device, dtype=fl.dtype)
                nb = F.conv2d(fl, k5, padding=2)
                coh.append(('fail', (nb[fail] >= 13).float().mean().item()))
                rnd = torch.zeros_like(fl)
                idx = torch.randperm(fl.numel(), device=fl.device)[:int(fail.sum())]
                rnd.flatten()[idx] = 1
                nb2 = F.conv2d(rnd, k5, padding=2)
                coh.append(('rand', (nb2 >= 13).float().mean().item()))

print('%-4s %-9s %8s %10s %10s %8s %8s' % ('K', 'fusion', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
for K in range(1, args.kmax + 1):
    for key, name in (('mean', 'mean(K)'), ('med', 'median(K)'), ('orc', 'oracle(K)')):
        r = np.array(agg[K][key]).mean(0)
        print('%-4d %-9s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (K, name, *r))
print()
c = {}
for k, v in coh:
    c.setdefault(k, []).append(v)
print('coherence@5px of the 2-anchor failure map: %.1f%%   random-size control: %.1f%%'
      % (np.mean(c['fail']) * 100, np.mean(c['rand']) * 100))
