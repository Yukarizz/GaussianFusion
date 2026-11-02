"""Can the cheap cue pick be fused with the model to get both wins?

probe_mix showed the parameter-free cue pick beats fres_v1 on the user's own
objective (ghost 38.2% vs 42.1%, sharp_mot 0.753 vs 0.733) while losing 0.76 dB
of ->gt. The model and the pick are therefore complementary: the model carries
photometric fidelity, the pick carries the layer decision.

Sweep  out = mu * model + (1 - mu) * pick  over mu in [0,1] and also over the
cue that defines the pick. Report ghost / sharp_mot / ->gt for every setting so
a Pareto point can be picked explicitly instead of traded blindly.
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
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
MU = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
CUES = [('render@5', 5), ('render@9', 9), ('render@17', 17),
        ('xmodal@5', 5), ('grad@9', 9)]


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return gx + gy


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmag(x):
    gy = torch.zeros_like(x); gx = torch.zeros_like(x)
    gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
    gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
    return gy + gx


cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()
tau = torch.tensor([0.5], device=dev)
luma = lambda x: kornia.color.rgb_to_ycbcr(x)[:, 0:1]
box = lambda x, sc: F.conv2d(F.pad(x, (sc // 2,) * 4, mode='reflect'),
                            torch.ones(1, 1, sc, sc, device=dev))

rows = {(c, u): [] for c, _ in CUES for u in MU}
rows['model'] = []
rows['warpt'] = []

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
        W0 = flow_warp(a, -0.5 * f01); WN = flow_warp(b, -0.5 * f10)
        I0 = flow_warp(ia, -0.5 * f01); IN = flow_warp(ib, -0.5 * f10)

    c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
    warpt = ftgt(0.5 * W0 + 0.5 * WN, 0.5 * I0 + 0.5 * IN)

    def score(y):
        eg = (y - g).abs().mean(dim=1, keepdim=True)
        eb = (y - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(y))
        return ((eb < eg)[mot].float().mean().item(),
                gmap(y)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                (-10 * torch.log10(((y - g) ** 2).mean())).item())

    rows['model'].append(score(o))
    rows['warpt'].append(score(warpt))

    so = (c1 - o).abs().mean(1, keepdim=True) - (c0 - o).abs().mean(1, keepdim=True)
    cues = {
        ('render', 5): box(so, 5), ('render', 9): box(so, 9), ('render', 17): box(so, 17),
        ('xmodal', 5): box(torch.abs(luma(WN) - IN[:, 0:1])
                           - torch.abs(luma(W0) - I0[:, 0:1]), 5),
        ('grad', 9): box(gmag(luma(c0)) - gmag(luma(c1)), 9),
    }
    for key, s in cues.items():
        pick = torch.where(s >= 0, c0, c1)
        for u in MU:
            rows[('%s@%d' % key, u)].append(score(u * o + (1 - u) * pick))

print('===== mu = weight on the MODEL, (1-mu) on the cue pick =====')
print('  %-13s %8s %10s %8s' % ('setting', 'ghost%', 'sharp_mot', '->gt'))
for name, _ in CUES:
    for u in MU:
        r = np.array(rows[(name, u)]).mean(axis=0)
        mark = ''
        if r[0] * 100 < 42.1 and r[1] >= 0.733:
            mark = '  <== beats model on both'
        print('  %-13s %7.1f%% %10.3f %8.3f%s'
              % ('%s %.1f' % (name, u), r[0] * 100, r[1], r[2], mark))
    print('  ---')
for k in ['warpt', 'model']:
    r = np.array(rows[k]).mean(axis=0)
    print('  %-13s %7.1f%% %10.3f %8.3f' % (k, r[0] * 100, r[1], r[2]))
print()
print('  baseline model: ghost 42.1%% / sharp 0.733 / 19.312 dB')
print('  oracle pick   : ghost 29.9%% / sharp 0.899 / 19.124 dB  (privileged)')
