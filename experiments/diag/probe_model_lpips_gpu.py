"""Model LPIPS on GPU.

The CPU variant of this probe is invalid: gsplat's rasteriser has no CPU kernel,
so on CPU the model's gaussian render silently degrades and the ->gt number
collapses (11.65 vs 19.31 on GPU). Perceptual numbers are only trustworthy when
the forward pass runs on the same device as training.

Reference points measured on the same 5 segments (gap 8, tau=0.5):
  raw double exposure  0.2106     <- the "do not interpolate" baseline
  constant pick (per-pixel pick nearest-of-two, oracle-free heuristic) 0.2111
  depth16 soft splat   0.2141
  warp average         0.2207
  random pick          0.2946
  oracle routing       0.1813     <- perfect side selection with real pixels

If the model lands >= 0.2106 the warp-and-fuse path is perceptually worse than
not interpolating at all. If it lands well below, the model is genuinely
recovering content and the residual gap to oracle is the ghost.
"""
import sys, torch, numpy as np, yaml, lpips
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

to_t = transforms.ToTensor()
dev = sys.argv[3] if len(sys.argv) > 3 else 'cuda:0'
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval().to(dev)
CK = sys.argv[1] if len(sys.argv) > 1 else 'save/run_fres_v1/epoch_3.pth'
CF = sys.argv[2] if len(sys.argv) > 2 else 'configs/train/train-m3svd-fres.yaml'

cfg = yaml.safe_load(open(CF))
m = models.make(cfg['model']).to(dev)
sd = torch.load(CK, map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

rs = []
for v, L in SEGS:
    f = sorted((VR / v).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    A, B, G = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    with torch.inference_mode():
        o = m(A, IA, B, IB, scale=(1.0, 1.0),
              tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        lp = float(LP(o * 2 - 1, G * 2 - 1).item())
        blend = (0.5 * A + 0.5 * B).clamp(0, 1)
        lp_blend = float(LP(blend * 2 - 1, G * 2 - 1).item())
        gt = float(-10 * torch.log10(((o - G) ** 2).mean() + 1e-12))
        gt_blend = float(-10 * torch.log10(((blend - G) ** 2).mean() + 1e-12))
    rs.append((lp, lp_blend, gt, gt_blend))
    print('%-11s model LPIPS %.4f   blend LPIPS %.4f   ->gt %.3f (blend %.3f)'
          % (v, lp, lp_blend, gt, gt_blend), flush=True)

print()
print('MEAN model LPIPS %.4f   blend %.4f   ->gt %.3f (blend %.3f)'
      % (np.mean([r[0] for r in rs]), np.mean([r[1] for r in rs]),
         np.mean([r[2] for r in rs]), np.mean([r[3] for r in rs])))
print('reference: warp_avg 0.2207  const_pick 0.2111  depth16 0.2141  blend 0.2106  oracle 0.1813')
print('VERDICT: ' + ('model WORSE than not interpolating'
                     if np.mean([r[0] for r in rs]) >= 0.2106
                     else 'model better than not interpolating'))
