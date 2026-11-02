"""Depth as the Z of Softmax Splatting -- measured with the EXACT protocol of
probe_compare, so the numbers sit next to the model's 42.1% / 0.733 / 19.312.

Operator (Niklaus & Liu CVPR20, reduced to the two-endpoint case):
    out = sum_i exp(alpha * z_i) * c_i / sum_i exp(alpha * z_i)
with z_i the standardised warped depth of endpoint i. alpha -> 0 is the plain
average; alpha -> inf is a z-buffer. Numerically stabilised by subtracting the
per-pixel max before exp, which leaves the ratio unchanged.

Metric definitions copied verbatim from probe_compare:
    blend    = 0.5*a + 0.5*b                      (raw double exposure)
    dd       = |g - blend|.mean(1)                mot = dd > q95 ; sta = dd < q50
    ghost%   = P(|out-blend| < |out-g|) on mot
    sharp_x  = gmap(out)[x] / gmap(T)[x]
    ->gt     = PSNR(out, g)   ->tgt = PSNR(out, T)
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
ALPHAS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
TAU = 0.01


@torch.inference_mode()
def depth_of(x):
    u8 = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    o = dep(**proc(images=u8, return_tensors='pt')).predicted_depth
    if o.dim() == 3:
        o = o.unsqueeze(1)
    return F.interpolate(o, size=x.shape[-2:], mode='bilinear', align_corners=False)


luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap(x):
    return ((x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
            + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean())


def gmap_map(x):
    # probe_compare crops to (H-1, W-1) so mot[:, :, :-1, :-1] can expand onto it
    g = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[:, :, :, :-1]
    h = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[:, :, :-1, :]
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
        f01 = m.spynet(A, B); f10 = m.spynet(B, A)
        W0 = flow_warp(A, -0.5 * f01); WN = flow_warp(B, -0.5 * f10)
        I0 = flow_warp(IA, -0.5 * f01); IN = flow_warp(IB, -0.5 * f10)
        D0 = depth_of(A); DN = depth_of(B); DG = depth_of(G)
        D0w = flow_warp(D0, -0.5 * f01)
        DNw = flow_warp(DN, -0.5 * f10)
        DGw = flow_warp(DG, -0.5 * f01)      # reference only (needs the answer)

    R0 = ftgt(W0, I0)
    RN = ftgt(WN, IN)
    T = ftgt(G, IG)
    blend = (0.5 * A + 0.5 * B).clamp(0, 1)
    dd = (G - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)

    c0 = torch.max(luma(W0), I0[:, 0:1]); c1 = torch.max(luma(WN), IN[:, 0:1])
    Ty = torch.max(luma(G), IG[:, 0:1])
    e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
    lab = (e0 <= e1); sel = (e0 - e1).abs() > TAU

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

    gm = gmap_map(T)
    mm = mot[:, :, :-1, :-1].expand_as(gm)
    ss = sta[:, :, :-1, :-1].expand_as(gm)

    rec = {'clip': v, 'q1': q1, 'q2': q2}
    for al in ALPHAS:
        if al == 0:
            w0 = torch.ones_like(z0); wN = torch.ones_like(zN)
        else:
            l0, lN = al * z0, al * zN
            mx = torch.maximum(l0, lN)
            w0 = torch.exp(l0 - mx); wN = torch.exp(lN - mx)
        out = ((w0 * R0 + wN * RN) / (w0 + wN + 1e-9)).clamp(0, 1)
        go = gmap_map(out)
        rec[al] = dict(
            ghost=((out - blend).abs().mean(1, keepdim=True)
                   < (out - G).abs().mean(1, keepdim=True))[mot].float().mean().item() * 100,
            sm=go[mm].mean().item() / max(gm[mm].mean().item(), 1e-8),
            ss=go[ss].mean().item() / max(gm[ss].mean().item(), 1e-8),
            gt=float(-10 * torch.log10(((out - G) ** 2).mean() + 1e-12)),
            tgt=float(-10 * torch.log10(((out - T) ** 2).mean() + 1e-12)))
    rows.append(rec)
    print('%-11s %5.1f%% %8.1f%% %8.1f%%' % (v, sel.float().mean().item() * 100, q1, q2))

print()
print('MEAN Q1 nearer-wins : %.1f%%  (endpoint-only cues 47.8-55.5%%)'
      % np.mean([r['q1'] for r in rows]))
print('MEAN Q2 privileged  : %.1f%%  (uses GT depth; ceiling only)'
      % np.mean([r['q2'] for r in rows]))
print()
print('%-6s %8s %8s %8s %8s %8s' % ('alpha', 'ghost%', 'shp_mot', 'shp_sta', '->gt', '->tgt'))
for al in ALPHAS:
    print('%-6.0f %7.1f%% %8.3f %8.3f %8.3f %8.3f'
          % (al, np.mean([r[al]['ghost'] for r in rows]),
             np.mean([r[al]['sm'] for r in rows]),
             np.mean([r[al]['ss'] for r in rows]),
             np.mean([r[al]['gt'] for r in rows]),
             np.mean([r[al]['tgt'] for r in rows])))
print()
print('reference  fres_v1 model : 42.1%%  0.733  0.965  19.312  21.967')
print('reference  oracle pick   : 29.9%%  0.899    ---  19.124     ---')
