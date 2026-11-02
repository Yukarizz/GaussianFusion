"""One table, every candidate operator, with a metric that favours nobody.

Round 16 showed ghost% rewards "not averaging" (a constant one-sided pick scores
36.8% with zero information). PSNR rewards averaging. So neither can rank these
operators. LPIPS is the tie-breaker: it penalises blur AND wrong structure, so a
smeared double exposure and a duplicated hard edge both cost.

Operators compared on the same 5 clips, gap 8:
  blend         raw two-endpoint double exposure           (what the eye complains about)
  warp_avg      what the model's base path computes        (0.5*w0 + 0.5*wN, maxY fused)
  const_pick    always take endpoint 0 -- ZERO information
  random_pick   correct half the time -- ZERO information
  oracle_pick   perfect per-pixel layer map                (privileged upper bound)
  depth16       soft splatting with monocular depth, alpha=16
"""
import sys, torch, numpy as np, kornia, yaml, lpips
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

from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation
DM = '/home/zeyang/models/depth-anything/Depth-Anything-V2-Small-hf'
dproc = AutoImageProcessor.from_pretrained(DM)
dep = DepthAnythingForDepthEstimation.from_pretrained(DM).eval()

LP = lpips.LPIPS(net='alex', verbose=False).eval()


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap_map(x):
    g = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[:, :, :, :-1]
    h = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[:, :, :-1, :]
    return g + h


@torch.inference_mode()
def depth_of(x):
    u8 = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    o = dep(**dproc(images=u8, return_tensors='pt')).predicted_depth
    if o.dim() == 3:
        o = o.unsqueeze(1)
    return torch.nn.functional.interpolate(o, size=x.shape[-2:], mode='bilinear',
                                           align_corners=False)


cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

NAMES = ['blend', 'warp_avg', 'const_pick', 'random_pick', 'oracle_pick', 'depth16']
acc = {n: dict(ghost=[], gt=[], tgt=[], lp=[], sm=[]) for n in NAMES}
g = torch.Generator().manual_seed(0)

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
        D0 = flow_warp(depth_of(A), -0.5 * f01)
        DN = flow_warp(depth_of(B), -0.5 * f10)
    R0 = ftgt(W0, I0); RN = ftgt(WN, IN); T = ftgt(G, IG)
    blend = (0.5 * A + 0.5 * B).clamp(0, 1)
    dd = (G - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    gm = gmap_map(T)
    mm = mot[:, :, :-1, :-1].expand_as(gm)

    e0 = (R0 - T).abs().mean(1, keepdim=True)
    e1 = (RN - T).abs().mean(1, keepdim=True)
    lab = (e0 <= e1)
    rnd = torch.rand(lab.shape, generator=g) > 0.5

    mag = f01.norm(dim=1, keepdim=True)
    stat = mag < torch.quantile(mag.flatten(), 0.30)
    x = DN[stat]; y = D0[stat]
    sol = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1),
                             y.unsqueeze(1)).solution
    DNa = DN * sol[0, 0] + sol[1, 0]
    mu = 0.5 * (D0[stat].mean() + DNa[stat].mean())
    s_ = 0.5 * (D0[stat].std() + DNa[stat].std()) + 1e-6
    l0 = 16.0 * (D0 - mu) / s_; lN = 16.0 * (DNa - mu) / s_
    mx = torch.maximum(l0, lN)
    w0 = torch.exp(l0 - mx); wN = torch.exp(lN - mx)

    outs = {
        'blend': blend,
        'warp_avg': (0.5 * R0 + 0.5 * RN).clamp(0, 1),
        'const_pick': R0,
        'random_pick': torch.where(rnd, R0, RN),
        'oracle_pick': torch.where(lab, R0, RN),
        'depth16': ((w0 * R0 + wN * RN) / (w0 + wN + 1e-9)).clamp(0, 1),
    }
    for n in NAMES:
        o = outs[n].clamp(0, 1)
        go = gmap_map(o)
        acc[n]['ghost'].append(((o - blend).abs().mean(1, keepdim=True)
                                < (o - G).abs().mean(1, keepdim=True))[mot].float().mean().item() * 100)
        acc[n]['gt'].append(float(-10 * torch.log10(((o - G) ** 2).mean() + 1e-12)))
        acc[n]['tgt'].append(float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12)))
        acc[n]['sm'].append(go[mm].mean().item() / max(gm[mm].mean().item(), 1e-8))
        acc[n]['lp'].append(float(LP(o * 2 - 1, G * 2 - 1).item()))

print('%-12s %8s %8s %8s %8s' % ('operator', 'ghost%', '->gt', 'LPIPS', 'shp_mot'))
for n in NAMES:
    print('%-12s %7.1f%% %8.3f %8.4f %8.3f'
          % (n, np.mean(acc[n]['ghost']), np.mean(acc[n]['gt']),
             np.mean(acc[n]['lp']), np.mean(acc[n]['sm'])))
print()
print('fres_v1 model  ghost 42.1  ->gt 19.312  shp_mot 0.733   (LPIPS measured separately)')
