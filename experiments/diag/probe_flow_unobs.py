"""Is the unobserved region a function of DISPLACEMENT, not of frame index?

probe_gap showed the hole fraction collapsing as the anchor interval shrinks,
but |flow| also collapsed, and the two are confounded. This probe removes the
confound: pool every pixel from every (clip, gap) pair, bucket by measured
displacement |flow|, and report inside each bucket

    unobs  share of pixels where NEITHER warped endpoint is within tau of the
           true middle frame -- content that must be invented
    frac   how much of the image sits in that bucket

If unobs rises steeply with |flow| inside the pooled buckets, then the hole is
a displacement problem: any change that lowers displacement (a smaller anchor
interval, a higher capture frame rate) buys it back at a predictable rate.
That is a causal statement about the mechanism, not a correlation with gap.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--gaps', default='2,4,6,8')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
GAPS = [int(g) for g in args.gaps.split(',')]
TAUS = [0.04, 0.08, 0.16]
BINS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1e9]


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
tau = torch.tensor([0.5], device=dev)

flows, errs = [], []

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    for G in GAPS:
        h = G // 2
        a, b, g = ld(f[L]), ld(f[L + G]), ld(f[L + h])
        ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + G].name), ld(IR / v / f[L + h].name)
        with torch.inference_mode():
            f01 = m.spynet(a, b); f10 = m.spynet(b, a)
            W0 = flow_warp(a, -0.5 * f01); WN = flow_warp(b, -0.5 * f10)
            I0 = flow_warp(ia, -0.5 * f01); IN = flow_warp(ib, -0.5 * f10)
        c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
        T = ftgt(g, ig)
        mn = torch.minimum((c0 - T).abs().mean(1, keepdim=True),
                           (c1 - T).abs().mean(1, keepdim=True))
        mag = f01.norm(dim=1, keepdim=True)
        flows.append(mag.flatten().cpu())
        errs.append(mn.flatten().cpu())

fl = torch.cat(flows).numpy()
er = torch.cat(errs).numpy()
print('pooled pixels: %d  (5 clips x %d gaps)' % (fl.size, len(GAPS)))
print()
print('  |flow| px      pixels%   ' + ''.join('%9s' % ('unobs@%.2f' % t) for t in TAUS))
tot = fl.size
for i in range(len(BINS) - 1):
    sel = (fl >= BINS[i]) & (fl < BINS[i + 1])
    if sel.sum() < 1000:
        continue
    row = '  %4.0f - %-5s %7.1f%%   ' % (BINS[i],
                                        ('inf' if BINS[i + 1] > 1e8 else '%.0f' % BINS[i + 1]),
                                        sel.sum() / tot * 100)
    for t in TAUS:
        row += '%9.1f%%' % ((er[sel] > t).mean() * 100)
    print(row)
print()
print('  A pixel counts as UNOBSERVED when both warped endpoints are off by more')
print('  than tau. If this rises steeply with |flow|, the hole is a displacement')
print('  effect and a smaller anchor interval buys it back at a fixed rate.')
