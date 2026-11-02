"""Sanity check: is the monocular depth actually layered on this data?

The depth-softmax numbers look like a win (ghost 45.0 -> 38.9), but a gain can
also come from an artifact -- e.g. depth correlating with MOGNITUDE OF MOTION
rather than with occlusion ORDER. If the car is not a distinct depth layer, the
right conclusion is that the gain is not what it claims to be.

Dumps, per clip: [visible endpoint | depth of endpoint | GT middle | depth of GT]
with depth shown turbo-colormapped, near = bright.
"""
import sys, torch, numpy as np
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

torch.set_num_threads(8)
DM = '/home/zeyang/models/depth-anything/Depth-Anything-V2-Small-hf'
proc = AutoImageProcessor.from_pretrained(DM)
dep = DepthAnythingForDepthEstimation.from_pretrained(DM).eval()
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0114_1551", 381), ("0112_1732", 212)]
VR = Path('data/M3SVD/test/visible_Enhance')
OUT = Path('save/depth_viz'); OUT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def depth_of(x):
    u8 = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    o = dep(**proc(images=u8, return_tensors='pt')).predicted_depth
    if o.dim() == 3:
        o = o.unsqueeze(1)
    return F.interpolate(o, size=x.shape[-2:], mode='bilinear', align_corners=False)


def colorize(d):
    d = d[0, 0].numpy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    try:
        import matplotlib.cm as cm
        return (cm.turbo(d)[..., :3] * 255).astype('uint8')
    except Exception:
        return (np.stack([d, d, d], -1) * 255).astype('uint8')


for v, L in SEGS:
    f = sorted((VR / v).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
    A, G = ld(f[L]), ld(f[L + 4])
    DA, DG = depth_of(A), depth_of(G)
    # is depth a LAYER on the moving object? measure depth contrast inside the
    # motion region vs the static region
    mo = (G - A).abs().mean(dim=1, keepdim=True)
    hot = mo > torch.quantile(mo.flatten(), 0.95)
    inside = DA[hot].mean().item()
    outside = DA[~hot].mean().item()
    spread = DA[hot].std().item()
    print('%-11s depth mean  motion %.3f  static %.3f  ratio %.2f  std_in_motion %.3f'
          % (v, inside, outside, inside / (outside + 1e-6), spread))
    rgb = (A[0].permute(1, 2, 0).numpy() * 255).astype('uint8')
    gt = (G[0].permute(1, 2, 0).numpy() * 255).astype('uint8')
    pan = np.concatenate([rgb, colorize(DA), gt, colorize(DG)], axis=1)
    Image.fromarray(pan).save(OUT / ('%s_depth.png' % v))
print('saved to', OUT)
