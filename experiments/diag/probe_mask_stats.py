"""State of the layer mask after training: did it commit, and is it right?

The whole point of the mask is to stop averaging. That only happens if it
saturates toward 0/1 (mask_ext high, |m-0.5| large). If it sits near 0.5 it has
collapsed to the average solution and the run is void regardless of loss.

Accuracy is measured against the GT-derived label, but only on the decidable
pixels (conf > tau) -- the same pixels the loss supervises. Accuracy on the
undecidable ones is meaningless by construction.
"""
import sys, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

dev = "cuda"; to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance"); IR = Path("data/M3SVD/test/infrared_Enhance")
CK, CFG = sys.argv[1], sys.argv[2]

def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)

cfg = yaml.safe_load(open(CFG))
m = models.make(cfg['model']).to(dev)
d = torch.load(CK, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

print('%-11s %7s %7s %7s %8s %8s %8s' % ('clip', 'm_mean', 'm_std', 'ext%', 'acc@tau', 'cov%', 'ghost_if_soft'))
agg = []
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    T = ftgt(g, ig)
    with torch.inference_mode():
        m.arm_warp_pair()
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        mm = m.get_mask_map()
        c0, c1 = m.get_warp_pair()
    e0 = (c0 - T[:, 0:1]).abs(); e1 = (c1 - T[:, 0:1]).abs()
    conf = (e0 - e1).abs(); lab = (e0 <= e1)
    sel = conf > 0.01
    acc = ((mm > 0.5) == lab)[sel].float().mean().item() * 100
    agg.append([mm.mean().item(), mm.std().item(),
                ((mm < 0.1) | (mm > 0.9)).float().mean().item() * 100,
                acc, sel.float().mean().item() * 100])
    print('%-11s %7.3f %7.3f %7.1f %7.1f%% %7.1f%%' %
          (v, agg[-1][0], agg[-1][1], agg[-1][2], acc, agg[-1][4]))
a_ = np.array(agg).mean(axis=0)
print('%-11s %7.3f %7.3f %7.1f %7.1f%% %7.1f%%' % ('MEAN', *a_))
print()
print('  m_mean 0.5 + m_std ~0  => collapsed to the average, run is void')
print('  ext% = fraction with m<0.1 or m>0.9: a real decision needs most mass here')
print('  acc  = agreement with the GT layer label on the decidable pixels')
print('  (coin flip = 50%; cues measured 47.8-55.5% and all lost to averaging)')
