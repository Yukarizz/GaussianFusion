"""How accurate must a layer map be before it buys anything?

I previously quoted "58.5% is enough for ghost 29.7". That conflated two
different quantities: 58.5% was a COVERAGE figure (fraction of pixels with a
decidable label), not an accuracy. The mask head reached 51.2% accuracy against
a ~50% chance level. So the pass criterion for this round needs to be an actual
curve, not a remembered number.

This measures it directly and cheaply: take the ORACLE layer map (100% correct
by construction), flip a fraction of its pixels to the wrong layer, and see what
ghost% results. That gives ghost as a function of layer-map accuracy, i.e. the
price list for any learned router.
"""
import sys, torch, numpy as np, kornia, yaml
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

torch.set_num_threads(8)
dev = 'cpu'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
ACCS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00]
TRIALS = 3


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap_map(x):
    g = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[:, :, :, :-1]
    h = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[:, :, :-1, :]
    return g + h


cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

g = torch.Generator().manual_seed(0)
res = {a: [] for a in ACCS}
res['chance'] = []
print('%-11s %8s %8s' % ('clip', 'chance%', 'p=1.0'))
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
    R0 = ftgt(W0, I0); RN = ftgt(WN, IN); T = ftgt(G, IG)
    blend = (0.5 * A + 0.5 * B).clamp(0, 1)
    dd = (G - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)

    # oracle layer map from the RGB candidates, matching how ghost is judged
    e0 = (R0 - T).abs().mean(1, keepdim=True)
    e1 = (RN - T).abs().mean(1, keepdim=True)
    lab = (e0 <= e1)                       # True => take endpoint 0

    def ghost_of(pick0):
        out = torch.where(pick0, R0, RN).clamp(0, 1)
        return ((out - blend).abs().mean(1, keepdim=True)
                < (out - G).abs().mean(1, keepdim=True))[mot].float().mean().item() * 100

    # chance level: always pick one side (the majority class)
    maj = bool(lab.float().mean() > 0.5)
    chance = ghost_of(torch.full_like(lab, maj))
    res['chance'].append(chance)

    for a in ACCS:
        vals = []
        for t in range(TRIALS):
            if a >= 1.0:
                pk = lab
            else:
                flip = torch.rand(lab.shape, generator=g) > a
                pk = torch.where(flip, ~lab, lab)
            vals.append(ghost_of(pk))
        res[a].append(np.mean(vals))
    print('%-11s %7.1f%% %7.1f%%' % (v, chance, res[1.0][-1]))

print()
print('%-8s %9s %10s' % ('acc', 'ghost%', 'shp? '))
base = np.mean(res[1.0])
for a in ACCS:
    gv = np.mean(res[a])
    print('%-8.2f %8.1f%%   %+6.1f pp vs perfect' % (a, gv, gv - base))
print()
print('chance (always one side) : %.1f%%' % np.mean(res['chance']))
print('reference model fres_v1  : 42.1%')
