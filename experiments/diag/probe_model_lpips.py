"""LPIPS of the trained model, against the operators measured in probe_final_rank.

The decisive comparison: warp_avg scores 0.2207 and raw double exposure 0.2106.
If the model lands above 0.2106 the whole warp-and-fuse path is making the image
perceptually worse than not interpolating at all, and only oracle-class routing
(0.1813) would help. If it lands well below, the model is genuinely recovering
content and the remaining gap is the ghost.
"""
import sys, torch, numpy as np, kornia, yaml, lpips
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

torch.set_num_threads(8)
dev = 'cpu'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval()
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
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
    A, B, G = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    IG = ld(IR / v / f[L + 4].name)
    with torch.inference_mode():
        o = m(A, IA, B, IB, scale=(1.0, 1.0),
              tau=torch.tensor([0.5])).clamp(0, 1)
    lp = float(LP(o * 2 - 1, G * 2 - 1).item())
    lp_blend = float(LP((0.5 * A + 0.5 * B).clamp(0, 1) * 2 - 1, G * 2 - 1).item())
    gt = float(-10 * torch.log10(((o - G) ** 2).mean() + 1e-12))
    rs.append((lp, lp_blend, gt))
    print('%-11s model LPIPS %.4f   blend LPIPS %.4f   ->gt %.3f'
          % (v, lp, lp_blend, gt))
print()
print('MEAN model LPIPS %.4f   blend %.4f   ->gt %.3f'
      % (np.mean([r[0] for r in rs]), np.mean([r[1] for r in rs]),
         np.mean([r[2] for r in rs])))
print('reference: warp_avg 0.2207  const_pick 0.2111  depth16 0.2141  oracle 0.1813')
