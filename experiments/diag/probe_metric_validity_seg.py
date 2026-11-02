"""Is the ->gt axis even usable for a fusion method?

The project's supervision target is T = max(Y_vis, Y_ir) in YCbCr, i.e. the output
is *supposed* to be brighter than the visible middle frame g wherever the thermal
channel is brighter. Both ->gt and LPIPS-vs-g compare the output to g, so any
faithful fusion output carries an irreducible offset that has nothing to do with
temporal error. If dist(T, g) is large, then ->gt cannot rank methods at all: a
perfect solution sits at dist(T, g) and any method closer to g is simply ignoring
the infrared input.

This probe measures the floor directly, and puts the deployable baseline on the
same footing:

  T            = ftgt(g, ig)                      ground-truth fusion target
  model        = the network's output
  B_deploy     = ftgt(0.5a+0.5b, 0.5ia+0.5ib)     do not interpolate, just fuse
                                                   the double exposure (deployable)
  B_priv       = ftgt(0.5a+0.5b, ig)              same, but with the REAL middle
                                                   infrared frame (privileged)

All four are scored against T. That is the only symmetric comparison available.
The distance dist(T, g) is reported as the floor of the ->gt metric.
"""
import sys, os, numpy as np, torch, yaml, kornia, lpips
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
NP_VID, INT, SEED = 4, 4, 0
CK = sys.argv[1] if len(sys.argv) > 1 else 'save/run_ml2_v1/epoch_3.pth'
CF = sys.argv[2] if len(sys.argv) > 2 else 'configs/train/train-m3svd-ml2.yaml'
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval().to(dev)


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


SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
G = 8

acc = {k: [] for k in ('T_vs_g', 'o_vs_T', 'Bd_vs_T', 'Bp_vs_T',
                       'o_vs_g', 'Bd_vs_g', 'bvis_vs_g', 'o_vs_Bd')}
per = []
for video, L in SEGS:
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    tau = 0.5
    tt = torch.tensor([tau], device=dev)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
        bvis = (0.5 * a + 0.5 * b).clamp(0, 1)
        ibvis = (0.5 * ia + 0.5 * ib).clamp(0, 1)
        T = ftgt(g, ig)
        Bd = ftgt(bvis, ibvis)
        Bp = ftgt(bvis, ig)
        ps = lambda x, y: float(-10 * torch.log10(((x - y) ** 2).mean() + 1e-12))
        lp = lambda x, y: float(LP(x * 2 - 1, y * 2 - 1).item())
        v = {'T_vs_g': (ps(T, g), lp(T, g)), 'o_vs_T': (ps(o, T), lp(o, T)),
             'Bd_vs_T': (ps(Bd, T), lp(Bd, T)), 'Bp_vs_T': (ps(Bp, T), lp(Bp, T)),
             'o_vs_Bd': (ps(o, Bd), lp(o, Bd)), 'o_vs_g': (ps(o, g), lp(o, g)),
             'Bd_vs_g': (ps(Bd, g), lp(Bd, g)), 'bvis_vs_g': (ps(bvis, g), lp(bvis, g))}
    for k, x in v.items():
        acc[k].append(x)
    per.append((video, v['o_vs_T'][0], v['o_vs_T'][1], v['Bd_vs_T'][0], v['Bd_vs_T'][1]))
    print('%-11s model vs T %.2f/%.4f   B_deploy vs T %.2f/%.4f   diff %+.2f dB'
          % (video, v['o_vs_T'][0], v['o_vs_T'][1], v['Bd_vs_T'][0], v['Bd_vs_T'][1],
             v['o_vs_T'][0] - v['Bd_vs_T'][0]), flush=True)
print()
print('%-58s %8s %8s' % ('pair (5 large-motion clips, gap 8)', '-> (dB)', 'LPIPS'))
print('-' * 78)
label = {'T_vs_g': 'T vs g        (fusion floor of the ->gt metric)',
         'o_vs_T': 'model vs T    (fidelity to the task target)',
         'Bd_vs_T': 'B_deploy vs T (double exposure, fused)',
         'Bp_vs_T': 'B_priv vs T   (real middle IR, privileged)',
         'o_vs_Bd': 'model vs B_deploy (head to head)',
         'o_vs_g': 'model vs g    (the ->gt axis)',
         'Bd_vs_g': 'B_deploy vs g',
         'bvis_vs_g': 'vis blend vs g (raw double exposure)'}
for k in ('T_vs_g', 'o_vs_T', 'Bd_vs_T', 'Bp_vs_T', 'o_vs_Bd', 'o_vs_g', 'Bd_vs_g', 'bvis_vs_g'):
    p = np.array([x[0] for x in acc[k]]); l = np.array([x[1] for x in acc[k]])
    print('%-58s %8.3f %8.4f' % (label[k], p.mean(), l.mean()))
print()
w = sum(1 for r in per if r[1] > r[3])
print('clips where the model beats B_deploy on ->T : %d / %d' % (w, len(per)))
