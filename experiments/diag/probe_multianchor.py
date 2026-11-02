"""Does more temporal context actually carry information about the mid frame?

Current setting: two anchors, f[L] and f[L+G], predict f[L+G/2]. The question is
whether adding anchors before/after helps. Extra anchors must lie OUTSIDE
[L, L+G] or they would simply be the answer.

Under constant velocity an anchor at L - mG maps to the mid frame with
displacement -(m+0.5)*f01, and one at L+(n+1)G with +(n+0.5)*f01, where
f01 = flow(f[L], f[L+G]). No extra flow estimation is needed, and the far
anchors pay exactly the extra displacement they imply.

The confound: with more candidates, min_k |c_k - T| drops MECHANICALLY -- even
noise candidates raise the chance that one lands within tau. So each real set is
paired with a NULL of the SAME SIZE that warps the same extra frames with the
WRONG (near-anchor) displacement. Identical images, identical count, no valid
correspondence. real - null is the information, not the candidate count.

Also reported:
  rescue        of pixels failing with 2 anchors, the share the far anchors fix
  coherence@5px how spatially coherent those rescues are -- a router can only
                exploit what is coherent at the scale it can see (the oracle
                layer map itself is only 74% coherent at 5 px)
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
ap.add_argument('--gaps', default='8')
ap.add_argument('--kmax', type=int, default=4, help='anchors per side (1 = current setting)')
ap.add_argument('--device', default='cpu')
args = ap.parse_args()

dev = args.device
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
GAPS = [int(g) for g in args.gaps.split(',')]
TAUS = [0.08, 0.16]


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

real = {t: {K: [] for K in range(1, args.kmax + 1)} for t in TAUS}
null = {t: {K: [] for K in range(1, args.kmax + 1)} for t in TAUS}
emin_r = {K: [] for K in range(1, args.kmax + 1)}
emin_n = {K: [] for K in range(1, args.kmax + 1)}
rescue = {K: [] for K in range(1, args.kmax + 1)}
rescue_coh = {K: [] for K in range(1, args.kmax + 1)}
per_clip = {}
npx = 0

for v, L in SEGS:
    fs = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    for G in GAPS:
        h = G // 2
        a, b, g = ld(fs[L]), ld(fs[L + G]), ld(fs[L + h])
        ia, ib, ig = ld(IR / v / fs[L].name), ld(IR / v / fs[L + G].name), ld(IR / v / fs[L + h].name)
        with torch.inference_mode():
            f01 = m.spynet(a, b)
            f10 = m.spynet(b, a)
            T = ftgt(g, ig)

            def cand(vk, ik, flow):
                cv, ci = flow_warp(vk, flow), flow_warp(ik, flow)
                if cv.shape[-2:] != T.shape[-2:]:
                    cv = F.interpolate(cv, size=T.shape[-2:], mode='bilinear', align_corners=False)
                    ci = F.interpolate(ci, size=T.shape[-2:], mode='bilinear', align_corners=False)
                return ftgt(cv, ci)

            # near pair (the current setting) first, then one new anchor per side
            ek_r, ek_n = {}, {}
            ek_r[1] = torch.stack([
                (cand(a, ia, -0.5 * f01) - T).abs().mean(1, keepdim=True),
                (cand(b, ib, -0.5 * f10) - T).abs().mean(1, keepdim=True)], 0)
            ek_n[1] = ek_r[1]
            for k in range(2, args.kmax + 1):
                mm = k - 1
                iL, iR = L - mm * G, L + (mm + 1) * G
                rows_r, rows_n = [], []
                if iL >= 0:
                    vk, ik = ld(fs[iL]), ld(IR / v / fs[iL].name)
                    rows_r.append((cand(vk, ik, -(mm + 0.5) * f01) - T).abs().mean(1, keepdim=True))
                    rows_n.append((cand(vk, ik, -0.5 * f01) - T).abs().mean(1, keepdim=True))
                if iR < len(fs):
                    vk, ik = ld(fs[iR]), ld(IR / v / fs[iR].name)
                    rows_r.append((cand(vk, ik, (mm + 0.5) * f01) - T).abs().mean(1, keepdim=True))
                    rows_n.append((cand(vk, ik, 0.5 * f01) - T).abs().mean(1, keepdim=True))
                ek_r[k] = torch.stack(rows_r, 0)
                ek_n[k] = torch.stack(rows_n, 0)

            prev_r = None
            for K in range(1, args.kmax + 1):
                ER = torch.cat([x for kk in range(1, K + 1) for x in ek_r[kk]], 0).min(0, keepdim=True)[0]
                if K == 1:
                    EN = ER
                else:
                    EN = torch.cat([x for kk in range(1, K + 1)
                                    for x in (ek_r[kk] if kk == 1 else ek_n[kk])], 0
                                   ).min(0, keepdim=True)[0]
                for t in TAUS:
                    real[t][K].append((ER > t).float().mean().item())
                    null[t][K].append((EN > t).float().mean().item())
                emin_r[K].append(ER.mean().item())
                emin_n[K].append(EN.mean().item())
                if K == 1:
                    fail = ER > TAUS[-1]
                    npx += ER.numel()
                    per_clip.setdefault(v, {})[1] = (ER > 0.16).float().mean().item()
                else:
                    fixed = fail & (ER <= TAUS[-1])
                    denom = max(fail.float().mean().item(), 1e-9)
                    rescue[K].append(fixed.float().mean().item() / denom)
                    fl = fixed.float()
                    k5 = torch.ones(1, 1, 5, 5, device=fl.device, dtype=fl.dtype)
                    nb = F.conv2d(F.pad(fl, (2,) * 4, mode='reflect'), k5)
                    rescue_coh[K].append((nb[fixed] >= 13).float().mean().item() if fixed.any() else 0.0)
                    per_clip.setdefault(v, {})[K] = (ER > 0.16).float().mean().item()

print('pooled over %d (clip,gap) pairs, %.2f M px each' % (len(GAPS) * len(SEGS), npx / 1e6))
print()
print('  K  anchors   unobs@.08 real / null     unobs@.16 real / null     e_min real / null')
for K in range(1, args.kmax + 1):
    print('  %d    %2d      %6.2f%% / %6.2f%%         %6.2f%% / %6.2f%%         %7.4f / %7.4f'
          % (K, 2 * K, np.mean(real[0.08][K]) * 100, np.mean(null[0.08][K]) * 100,
             np.mean(real[0.16][K]) * 100, np.mean(null[0.16][K]) * 100,
             np.mean(emin_r[K]), np.mean(emin_n[K])))
print()
print('  rescue of the 2-anchor failures (tau=0.16) and its spatial coherence @5px')
for K in range(2, args.kmax + 1):
    print('    K=%d  %6.2f%% of failing px fixed   coherence %5.1f%%'
          % (K, np.mean(rescue[K]) * 100, np.mean(rescue_coh[K]) * 100))
print()
print('  per-clip unobs@0.16   K=1 -> K=%d' % args.kmax)
for v, _ in SEGS:
    dd = per_clip.get(v, {})
    print('    %-12s %5.2f%% -> %5.2f%%'
          % (v, dd.get(1, float('nan')) * 100, dd.get(args.kmax, float('nan')) * 100))
print()
print('  unobs is a min over candidates, so it falls with count even for noise.')
print('  Only the real-vs-null gap is information.')
