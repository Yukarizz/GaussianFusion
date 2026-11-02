"""Per-clip: is the sign of the model's perceptual gain set by observability?

The mean LPIPS of the pipeline over the 5 large-motion segments is 0.2090 vs
0.2106 for raw double exposure -- a 0.8% gain that is easy to dismiss as noise.
But the per-clip deltas run from -0.093 (clear win) to +0.150 (clear loss).
This probe asks whether that spread is explained by the same quantity that
explains the ghost: the share of the middle frame that neither warped endpoint
can see.

For each clip, at gap 8, we report
  unobs@.16 (all px)     share of pixels where BOTH warped endpoints are off by
                         more than 0.16 in RGB
  unobs@.16 (top5% px)   same restricted to the top 5% of |flow|
  dLPIPS                 LPIPS(model) - LPIPS(0.5*(A+B)); negative = model wins
  win%                   share of pixels where the model beats the blend in
                         absolute error (a local, unsigned view of the same thing)

If dLPIPS tracks unobs, then observability is the single control variable and
the pipeline's ceiling is set by the data, not by the routing.
"""
import sys, torch, numpy as np, kornia, yaml, lpips
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from models.gaussian_fusion import flow_warp

dev = 'cuda:0'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval().to(dev)
CK = sys.argv[1] if len(sys.argv) > 1 else 'save/run_ml2_v1/epoch_3.pth'
CF = sys.argv[2] if len(sys.argv) > 2 else 'configs/train/train-m3svd-ml2.yaml'
G = 8
TAU = 0.16


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(CF))
m = models.make(cfg['model']).to(dev)
sd = torch.load(CK, map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()
tau = torch.tensor([0.5], device=dev)

rows = []
for v, L in SEGS:
    f = sorted((VR / v).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + G]), ld(f[L + G // 2])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + G].name), ld(IR / v / f[L + G // 2].name)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        f01 = m.spynet(a, b); f10 = m.spynet(b, a)
        W0 = flow_warp(a, -0.5 * f01); WN = flow_warp(b, -0.5 * f10)
        I0 = flow_warp(ia, -0.5 * f01); IN = flow_warp(ib, -0.5 * f10)
        c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
        T = ftgt(g, ig)
        e0 = (c0 - T).abs().mean(1)
        e1 = (c1 - T).abs().mean(1)
        unobs = torch.minimum(e0, e1) > TAU
        mag2 = f01.norm(dim=1, keepdim=True)
        thr = torch.quantile(mag2.flatten(), 0.95)
        band = mag2 >= thr
        u_all = float(unobs.float().mean().item())
        u_band = float((unobs & band).float().sum().item() / band.float().sum().item())
        lp = float(LP(o * 2 - 1, g * 2 - 1).item())
        lpb = float(LP(blend * 2 - 1, g * 2 - 1).item())
        win = float(((o - g).abs() < (blend - g).abs()).float().mean().item())
        gt = float(-10 * torch.log10(((o - g) ** 2).mean() + 1e-12))
        gtb = float(-10 * torch.log10(((blend - g) ** 2).mean() + 1e-12))
        mv = float(f01.norm(dim=1).mean().item())
    rows.append((v, u_all, u_band, lp, lpb, lp - lpb, win, gt, gtb, mv))
    print('%-11s unobs_all %5.2f%%  unobs_band %5.2f%%  |flow| %5.1f  '
          'LPIPS %.4f/%.4f d=%+.4f  win %5.1f%%  ->gt %.2f/%.2f'
          % (v, u_all * 100, u_band * 100, mv, lp, lpb, lp - lpb, win * 100, gt, gtb), flush=True)

print()
ua = np.array([r[1] for r in rows]); ub = np.array([r[2] for r in rows])
dl = np.array([r[5] for r in rows]); wn = np.array([r[6] for r in rows])
dgt = np.array([r[7] - r[8] for r in rows])
n = len(rows)
for nm, x in (('unobs_all', ua), ('unobs_band', ub)):
    r = np.corrcoef(x, dl)[0, 1]
    print('corr(%s, dLPIPS) = %+.3f   (n=%d)' % (nm, r, n))
print('corr(dLPIPS, d->gt) = %+.3f' % np.corrcoef(dl, dgt)[0, 1])
print('mean dLPIPS %+.4f  mean win%% %.1f%%  mean d->gt %+.3f'
      % (dl.mean(), wn.mean() * 100, dgt.mean()))
print()
print('reference gaps: model 0.2090 vs blend 0.2106 vs oracle 0.1813')
