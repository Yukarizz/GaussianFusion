"""alpha_pow sweep at inference time, using EXACTLY the probe_compare protocol.

Motivation: the rasterizer normalizes by the weight sum, so a pixel covered by
5-9 Gaussians elsewhere gets their equal-weight average = the semi-transparent
smear. alpha_pow=K replaces w_i with opacity_i**K. K=1 is the current blurry
behaviour; large K turns that average into an argmax over contributors, i.e.
"this pixel listens to one Gaussian". No training needed to test the ceiling.

Protocol copied verbatim from probe_compare.py so the numbers are comparable:
ghost%/sharp_* on the top-5% motion mask, ->GT and ->tgt as PSNR from MSE.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_op_v1/epoch_1.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-op.yaml')
ap.add_argument('--pows', default='1,4,16,64,256')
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

tau = torch.tensor([0.5], device=dev)
POWS = [float(x) for x in args.pows.split(',')]
res = {k: [] for k in POWS}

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
    for K in POWS:
        m.alpha_pow = float(K)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        res[K].append(((eb < eg)[mot].float().mean().item() * 100,
                       gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                       gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
                       (-10 * torch.log10(((o - g) ** 2).mean())).item(),
                       (-10 * torch.log10(((o - T) ** 2).mean())).item()))
    m.alpha_pow = float(cfg['model'].get('alpha_pow', 1.0))

print('%-8s %8s %10s %10s %8s %8s' % ('alpha^K', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('-' * 60)
for K in POWS:
    r = np.array(res[K]).mean(axis=0)
    print('%-8g %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (K, *r))
print()
print('reference fres_v1 (same protocol): ghost 42.1%%  sharp_mot 0.733  sharp_sta 0.965  ->GT 19.312  ->tgt 21.967')
