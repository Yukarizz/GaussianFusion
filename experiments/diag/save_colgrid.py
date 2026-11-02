"""Visualise the per-Gaussian colour grid vs the GT, to see whether the
colour regression produces a coherent image at all.

Usage: python save_colgrid.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

CKPT = sys.argv[1] if len(sys.argv) > 1 else 'ovf2_A_base/model_overfit.pth'
COV = sys.argv[2] if len(sys.argv) > 2 else '0'
CRA = sys.argv[3] if len(sys.argv) > 3 else '0'

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['OVERFIT_COV_TEMP'] = COV
os.environ['OVERFIT_CRA_TEMP'] = CRA
os.environ['OVERFIT_OFFSET_MAX'] = '16'
os.environ['OVERFIT_DENSE'] = 'none'

ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import models.gaussian_fusion as gf  # noqa: E402

CAP = {}
_orig_render = gf.GaussianFusion._render_gaussian_params


def patched_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw):
    out = _orig_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw)
    CAP['color'] = color_all.detach().float().cpu()
    return out


gf.GaussianFusion._render_gaussian_params = patched_render

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)

model = ovf.build_model().cuda().eval()
model.load_state_dict(torch.load(CKPT, map_location='cpu'), strict=False)

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()

with torch.no_grad():
    pred = model(b['vis_anchor0'], b['ir_anchor0'],
                 b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)
pred = pred.clamp(0, 1)

col = CAP['color'][0]
N = col.shape[0]
side = int(round(N ** 0.5))
grid = col.reshape(side, side, 3).permute(2, 0, 1).unsqueeze(0)
grid_up = F.interpolate(grid.cuda(), size=(224, 224), mode="nearest")

vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']
blend = (0.5 * vis_0 + 0.5 * vis_N).clamp(0, 1)
gt_ds = F.interpolate(vis_gt, size=(224, 224), mode='nearest')

strip = torch.cat([vis_0[0], vis_N[0], gt_ds[0], blend[0], grid_up[0], pred[0]], dim=2)
name = os.path.basename(os.path.dirname(CKPT))
save_image(strip, f'colgrid_{name}.png')
print(f'saved colgrid_{name}.png  (vis0 | visN | GT | blend | COLOUR-GRID | final render)')
