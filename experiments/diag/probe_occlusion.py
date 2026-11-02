"""Does occlusion-aware rendering (alpha compositing) fix the ghost?

The old renderer is out = sum(w*c)/sum(w): a normalised average with no
transmittance, so a car Gaussian and the road Gaussian behind it always blend.
The new path uses gsplat's front-to-back compositing and divides by the
accumulated alpha, i.e. out = sum(a*T*c)/sum(a*T): with large alpha the
front-most Gaussian wins outright.

This script measures, with the fres_v1 weights and an UNTRAINED opacity head
(uniform alpha = sigmoid(alpha_bias)), whether the transmittance ordering alone
already helps. It also runs a random-depth variant, which is the control: if
random ordering is as good as the natural one, the ordering carries no signal
and a learned depth head is pointless.

Protocol identical to probe_compare.py.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--biases', default='4.0,-1.0,0.0,1.0,2.0')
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


def build(composite, bias, opacity_head, depth_head):
    cfg = yaml.safe_load(open(args.cfg))
    cfg['model']['args']['alpha_composite'] = composite
    cfg['model']['args']['alpha_bias'] = bias
    cfg['model']['args']['opacity_head'] = opacity_head
    cfg['model']['args']['depth_head'] = depth_head
    m = models.make(cfg['model']).to(dev)
    d = torch.load(args.ckpt, map_location='cpu')
    sd = d['model'] if isinstance(d, dict) and 'model' in d else d
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def run(m, rng_depth=None, block_size=None):
    rows = []
    tau = torch.tensor([0.5], device=dev)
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
        if rng_depth is not None:
            # random per-Gaussian ordering = control condition
            m._depth_override = rng_depth
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        rows.append(((eb < eg)[mot].float().mean().item() * 100,
                     gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                     gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
                     (-10 * torch.log10(((o - g) ** 2).mean())).item(),
                     (-10 * torch.log10(((o - T) ** 2).mean())).item()))
    return np.array(rows).mean(axis=0)


print('%-34s %8s %10s %10s %8s %8s' % ('setting', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('-' * 84)
m = build(False, 4.0, False, False)
r = run(m)
print('%-34s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % ('baseline (avg, alpha=1)', *r))
del m; torch.cuda.empty_cache()

for bias in [float(x) for x in args.biases.split(',')]:
    m = build(True, bias, True, False)
    r = run(m)
    print('%-34s %7.1f%% %10.3f %10.3f %8.3f %8.3f'
          % ('composite, alpha=%.3f' % (1 / (1 + np.exp(-bias))), *r))
    del m; torch.cuda.empty_cache()
