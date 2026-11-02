"""Does monocular depth carry LAYER-ASSIGNMENT information?

Go/no-go for the Softmax-Splatting path. Softmax Splatting is only a weighting
mechanism: `out = sum exp(Z) c / sum exp(Z)` picks a winner among overlapping
splats instead of averaging them. It cannot invent a cue. Our own alpha /
opacity / mask routers all collapsed to 0.5 because every cue derived from the
two endpoints alone tops out at ~58%. Depth is the one cue NOT derived from the
endpoints -- DAIN used exactly this (w=1/D from MegaDepth) and it is legal at
test time.

  Q1  Does "nearer wins" predict the oracle pick (min |c - T|) on decidable
      pixels? Chance 50%; endpoint-only cues gave 47.8-55.5%.

  Q2  Privileged ceiling: use the GT middle frame's own depth as reference and
      pick the candidate whose warped depth is closer to it. Says whether depth
      at least knows WHICH SURFACE sits at each pixel.

  Q3  The real thing: softmax-splatting weights straight from depth,
          w_i = exp(alpha * z_i),   z_i = standardised warped depth
      sweep alpha and measure ghost% / sharp_mot / ->gt with the probe_compare
      protocol. alpha=0 is the plain average, alpha->inf is a z-buffer.

Depth is monocular and RELATIVE, so the endpoints do not share a scale; the
warped near map is affinely aligned to the far one on the STATIC region (low
flow), which is the standard remedy.
"""
import sys, torch, numpy as np, kornia, yaml
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation
import models
from warp_utils import flow_warp

torch.set_num_threads(8)
dev = 'cpu'
DM = '/home/zeyang/models/depth-anything/Depth-Anything-V2-Small-hf'
proc = AutoImageProcessor.from_pretrained(DM)
dep = DepthAnythingForDepthEstimation.from_pretrained(DM).to(dev).eval()

to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
TAU = 0.01
ALPHAS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]


@torch.inference_mode()
def depth_of(x):
    u8 = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    o = dep(**proc(images=u8, return_tensors='pt')).predicted_depth
    if o.dim() == 3:
        o = o.unsqueeze(1)
    return F.interpolate(o, size=x.shape[-2:], mode='bilinear',
                         align_corners=False)


luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap(x):
    g = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    h = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return g + h


cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

rows = []
print('%-11s %6s %9s %9s' % ('clip', 'cov%', 'Q1 near', 'Q2 priv'))
for v, L in SEGS:
    f = sorted((VR / v).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
    A, B, G = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    IG = ld(IR / v / f[L + 4].name)

    with torch.inference_mode():
        f01 = m.spynet(A, B)
        f10 = m.spynet(B, A)
        W0 = flow_warp(A, -0.5 * f01); WN = flow_warp(B, -0.5 * f10)
        I0 = flow_warp(IA, -0.5 * f01); IN = flow_warp(IB, -0.5 * f10)
        D0 = depth_of(A); DN = depth_of(B); DG = depth_of(G)
        D0w = flow_warp(D0, -0.5 * f01)
        DNw = flow_warp(DN, -0.5 * f10)
        DGw = flow_warp(DG, -0.5 * f01)   # reference only (needs the answer)

        R0 = ftgt(W0, I0)          # RGB max-Y fused candidate per endpoint
        RN = ftgt(WN, IN)
        T = ftgt(G, IG)
        c0 = torch.max(luma(W0), I0[:, 0:1])
        c1 = torch.max(luma(WN), IN[:, 0:1])
        Ty = torch.max(luma(G), IG[:, 0:1])
        e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
        lab = (e0 <= e1); conf = (e0 - e1).abs(); sel = conf > TAU

        mag = f01.norm(dim=1, keepdim=True)
        stat = mag < torch.quantile(mag.flatten(), 0.30)
        x = DNw[stat]; y = D0w[stat]
        sol = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1),
                                 y.unsqueeze(1)).solution
        DNwa = DNw * sol[0, 0] + sol[1, 0]
        mu = 0.5 * (D0w[stat].mean() + DNwa[stat].mean())
        s_ = 0.5 * (D0w[stat].std() + DNwa[stat].std()) + 1e-6
        z0 = (D0w - mu) / s_; zN = (DNwa - mu) / s_
        zg = (DGw - mu) / s_

        q1 = ((z0 > zN) == lab)[sel].float().mean().item() * 100
        q2 = (((z0 - zg).abs() < (zN - zg).abs()) == lab)[sel].float().mean().item() * 100

        blend = 0.5 * (A + B)   # raw double exposure, RGB as probe_compare
        dd = (A - B).abs().mean(1, keepdim=True)
        mot = dd > torch.quantile(dd.flatten(), 0.95)
        gt_sharp = gmap(T)

        rec = {'clip': v, 'cov': sel.float().mean().item() * 100, 'q1': q1, 'q2': q2,
               'wa': ((0.5*(R0+RN) - blend).abs().mean(1, keepdim=True)
                      < (0.5*(R0+RN) - T).abs().mean(1, keepdim=True))[mot].float().mean().item()*100}
        for al in ALPHAS:
            if al == 0:
                w0 = torch.ones_like(z0); wN = torch.ones_like(zN)
            else:
                w0 = torch.exp(al * z0.clamp(-8, 8))
                wN = torch.exp(al * zN.clamp(-8, 8))
            ww = w0 + wN + 1e-8
            out = (w0 * R0 + wN * RN) / ww      # RGB, same operator as before
            rec[al] = dict(
                ghost=((out - blend).abs().mean(1, keepdim=True)
                       < (out - T).abs().mean(1, keepdim=True))[mot].float().mean().item() * 100,
                sharp=gmap(out) / (gt_sharp + 1e-8),
                psnr=float(-10 * torch.log10(((out - T) ** 2).mean() + 1e-12)))
        rows.append(rec)
    print('%-11s %5.1f%% %8.1f%% %8.1f%%' % (v, sel.float().mean().item() * 100, q1, q2))

print()
print('MEAN  Q1 nearer-wins : %.1f%%   (endpoint-only cues: 47.8-55.5%%)'
      % np.mean([r['q1'] for r in rows]))
print('MEAN  Q2 privileged  : %.1f%%   (uses GT depth; ceiling only)'
      % np.mean([r['q2'] for r in rows]))
print()
print('%-7s %8s %10s' % ('alpha', 'ghost%', 'sharp_mot'))
for al in ALPHAS:
    print('%-7.2f %7.1f%% %9.3f'
          % (al, np.mean([r[al]['ghost'] for r in rows]),
             np.mean([r[al]['sharp'] for r in rows])))
print()
print('reference  warped-average ghost%%: %.1f%%   (model carries residual on top)' % np.mean([r['wa'] for r in rows]))
