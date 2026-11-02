"""Does the depth-softmax gain survive the eye test?

Round 11 taught that ghost% can be gained by swapping in a sharper candidate
while actually moving the artifact around (duplicated tree trunks, duplicated
shoes). The depth maps show the only crisp structures are STATIC foreground
(trees, the nearest pedestrian), while the moving object itself has no distinct
layer -- so depth weighting is expected to sharpen trees, not to separate the
car. This dumps [GT | warped average | alpha=8 | alpha=16] to check that.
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
DM = '/home/zeyang/models/depth-anything/Depth-Anything-V2-Small-hf'
proc = AutoImageProcessor.from_pretrained(DM)
dep = DepthAnythingForDepthEstimation.from_pretrained(DM).eval()
to_t = transforms.ToTensor()
SEGS = [("0114_1551", 381), ("1207_1712", 450)]
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/depth_splat_viz'); OUT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def depth_of(x):
    u8 = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    o = dep(**proc(images=u8, return_tensors='pt')).predicted_depth
    if o.dim() == 3:
        o = o.unsqueeze(1)
    return F.interpolate(o, size=x.shape[-2:], mode='bilinear', align_corners=False)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to('cpu')
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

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
        DG = flow_warp(depth_of(G), -0.5 * f01)
    R0 = ftgt(W0, I0); RN = ftgt(WN, IN); T = ftgt(G, IG)

    mag = f01.norm(dim=1, keepdim=True)
    stat = mag < torch.quantile(mag.flatten(), 0.30)
    x = DN[stat]; y = D0[stat]
    sol = torch.linalg.lstsq(torch.stack([x, torch.ones_like(x)], 1),
                             y.unsqueeze(1)).solution
    DNa = DN * sol[0, 0] + sol[1, 0]
    mu = 0.5 * (D0[stat].mean() + DNa[stat].mean())
    s_ = 0.5 * (D0[stat].std() + DNa[stat].std()) + 1e-6
    z0 = (D0 - mu) / s_; zN = (DNa - mu) / s_

    panels = [G, 0.5 * (R0 + RN)]
    for al in (8.0, 16.0):
        l0, lN = al * z0, al * zN
        mx = torch.maximum(l0, lN)
        w0 = torch.exp(l0 - mx); wN = torch.exp(lN - mx)
        panels.append((w0 * R0 + wN * RN) / (w0 + wN + 1e-9))
    row = torch.cat([p.clamp(0, 1) for p in panels], dim=3)[0]
    Image.fromarray((row.permute(1, 2, 0).numpy() * 255).astype('uint8')).save(
        OUT / ('%s_%d_splat.png' % (v, L)))

    # how much does depth weighting actually change the static foreground?
    sta = mag < torch.quantile(mag.flatten(), 0.50)
    d8 = ((panels[2] - panels[1]).abs().mean(1, keepdim=True))
    print('%-11s mean|a8-avg| static %.4f  motion %.4f  ratio %.2f'
          % (v, d8[sta].mean().item(), d8[~sta].mean().item(),
             d8[~sta].mean().item() / (d8[sta].mean().item() + 1e-9)))
print('saved', OUT)
