"""Bisect the render pipeline: is the error in the *colour regression* (the
per-Gaussian colours the net predicts) or in the *splatting* step?

We capture the Gaussian colours, reshape them onto their 112x112 grid, and
compare that grid directly against the downsampled GT.  If the colour grid is
already far from GT, splatting is not the culprit.

Usage: python diag_render_path.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch
import torch.nn.functional as F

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
    CAP['cov'] = cov_all.detach().float().cpu()
    CAP['xyz'] = xyz_all.detach().float().cpu()
    return out


gf.GaussianFusion._render_gaussian_params = patched_render

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


model = ovf.build_model().cuda().eval()
model.load_state_dict(torch.load(CKPT, map_location='cpu'), strict=False)

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()
vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']

with torch.no_grad():
    pred = model(b['vis_anchor0'], b['ir_anchor0'],
                 b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)
pred = pred.clamp(0, 1)

col = CAP['color']            # [B, N, 3]
xyz = CAP['xyz']
N = col.shape[1]
side = int(round(N ** 0.5))
print(f'checkpoint: {CKPT} | gaussians={N} ({side}x{side}) | output={tuple(pred.shape)}')

col_grid = col[0].reshape(side, side, 3).permute(2, 0, 1).unsqueeze(0).cuda()  # [1,3,S,S]
gt_ds = F.adaptive_avg_pool2d(vis_gt, (side, side))
v0_ds = F.adaptive_avg_pool2d(vis_0, (side, side))
vN_ds = F.adaptive_avg_pool2d(vis_N, (side, side))
blend_ds = 0.5 * v0_ds + 0.5 * vN_ds

print(f'colour grid : mean={col_grid.mean():.4f} std={col_grid.std():.4f} '
      f'min={col_grid.min():.4f} max={col_grid.max():.4f}')
print(f'GT (ds)     : mean={gt_ds.mean():.4f} std={gt_ds.std():.4f}')
print()
print(f'PSNR colour-grid -> GT(downsampled) : {psnr(col_grid, gt_ds):.2f} dB')
print(f'PSNR blend(downsampled) -> GT(ds)   : {psnr(blend_ds, gt_ds):.2f} dB')
print(f'PSNR colour-grid -> blend(ds)       : {psnr(col_grid, blend_ds):.2f} dB')
print(f'PSNR final render  -> GT(full res)  : {psnr(pred, vis_gt):.2f} dB')
print()

xyz = xyz[0]
print(f'xyz range: x[{xyz[:,0].min():+.3f},{xyz[:,0].max():+.3f}] '
      f'y[{xyz[:,1].min():+.3f},{xyz[:,1].max():+.3f}]  (normalised, expect ~[-1,1])')
# grid spacing check
g = xyz[:, 0].reshape(side, side)
print(f'adjacent-x spacing: mean={(g[:,1:]-g[:,:-1]).mean():.5f} '
      f'(expected ~{2.0/side:.5f})')
