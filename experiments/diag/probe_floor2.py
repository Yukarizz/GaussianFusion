"""Ghost floor under EXACTLY the probe_compare protocol.

probe_compare defines
    blend  = 0.5*vis0 + 0.5*visN                (raw double exposure)
    T      = max-Y fusion of the GT middle frame
    mot    = top 5% of |g - blend| within the frame
    ghost% = P(|o - blend| < |o - g|)  on mot
so a PERFECT prediction scores 0%. Every number below uses that same definition,
which makes them directly comparable to the 42.1% reported for fres_v1.

Variants:
    perfect     the GT middle frame g           (ghost = 0 by construction)
    layer_orc   the perfect layer map result    (privileged, from probe_layermask)
    pick_orc    per-pixel oracle between warped c0/c1 (privileged)
    warpt       maxY(0.5 warp(V0)+0.5 warp(VN), ...) with no parameters
    model       fres_v1
    rawblend    the double exposure itself      (sanity: should be ~100%)
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--gpu', default='0')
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
    return gx + gy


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
luma = lambda x: kornia.color.rgb_to_ycbcr(x)[:, 0:1]

NAMES = ['rawblend', 'warpt', 'pick_orc', 'model', 'perfect']
rows = {k: [] for k in NAMES}

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)

    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        f01 = m.spynet(a, b); f10 = m.spynet(b, a)
        W0 = flow_warp(a, -0.5 * f01)
        WN = flow_warp(b, -0.5 * f10)
        I0 = flow_warp(ia, -0.5 * f01)
        IN = flow_warp(ib, -0.5 * f10)

    c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
    warpt = ftgt(0.5 * W0 + 0.5 * WN, 0.5 * I0 + 0.5 * IN)
    # oracle pick on luma, but take the full colour of the better endpoint
    e0 = (luma(c0) - luma(T)).abs(); e1 = (luma(c1) - luma(T)).abs()
    pick = torch.where(e0 <= e1, c0, c1)

    for k, y in [('rawblend', blend), ('warpt', warpt), ('pick_orc', pick),
                 ('model', o), ('perfect', g)]:
        eg = (y - g).abs().mean(dim=1, keepdim=True)
        eb = (y - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(y))
        rows[k].append(((eb < eg)[mot].float().mean().item(),
                        gmap(y)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                        (-10 * torch.log10(((y - g) ** 2).mean())).item()))

print('===== ghost floor, probe_compare protocol (perfect = 0%%) =====')
print('  %-10s %8s %10s %9s' % ('variant', 'ghost%', 'sharp_mot', '->gt'))
for k in NAMES:
    r = np.array(rows[k]).mean(axis=0)
    print('  %-10s %7.1f%% %10.3f %9.3f' % (k, r[0] * 100, r[1], r[2]))
print()
print('  rawblend ~100%% confirms the definition; perfect = 0%% is the floor by')
print('  definition. Read ghost%% together with sharp_mot: a blurrier output can')
print('  lower ghost%% without gaining anything real.')
