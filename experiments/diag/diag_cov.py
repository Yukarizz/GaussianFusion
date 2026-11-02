"""Diagnose whether the covariance prior bank actually produces varying
Gaussian shapes, or whether the covariance collapses to a constant.

Usage: python diag_cov.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else 'ovf2_B_covtemp/model_overfit.pth'
COV = sys.argv[2] if len(sys.argv) > 2 else '10'
CRA = sys.argv[3] if len(sys.argv) > 3 else '10'

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['OVERFIT_COV_TEMP'] = COV
os.environ['OVERFIT_CRA_TEMP'] = CRA
os.environ['OVERFIT_OFFSET_MAX'] = '16'
os.environ['OVERFIT_DENSE'] = 'none'

ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import models.gaussian_fusion as gf          # noqa: E402

CAP = {}
_orig_project = gf.project_gaussians_2d     # noqa: E402  (bound before patching)


def patched_project(xyz, chol, H, W, tb):
    res = _orig_project(xyz, chol, H, W, tb)
    CAP.setdefault('chol', []).append(chol.detach().float().cpu())
    CAP.setdefault('radii', []).append(res[2].detach().float().cpu())
    return res


gf.project_gaussians_2d = patched_project

_orig_render = gf.GaussianFusion._render_gaussian_params


def patched_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw):
    CAP.setdefault('cov_all', []).append(cov_all.detach().float().cpu())
    return _orig_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw)


gf.GaussianFusion._render_gaussian_params = patched_render

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)

model = ovf.build_model().cuda().eval()
print('cov_temperature param:',
      float(model.cov_temperature) if hasattr(model, 'cov_temperature') else 'N/A',
      '| cra:', float(model.cra_temperature) if hasattr(model, 'cra_temperature') else 'N/A')

sd = torch.load(CKPT, map_location='cpu')
res = model.load_state_dict(sd, strict=False)
print(f'loaded {CKPT} | missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}')

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()

with torch.no_grad():
    out = model(b['vis_anchor0'], b['ir_anchor0'],
                b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)

print()
for k, lst in CAP.items():
    for i, t in enumerate(lst):
        f = t.reshape(-1, t.shape[-1]) if t.dim() > 1 else t.reshape(-1, 1)
        print(f'{k}[{i}] n={f.shape[0]}')
        # per-column stats: the 3 channels are [L11, L21, L22] / [cov0, cov1, cov2]
        for c in range(f.shape[1]):
            col = f[:, c]
            print(f'    col{c}: min={col.min():+.4f} max={col.max():+.4f} '
                  f'mean={col.mean():+.4f} std={col.std():.4f} '
                  f'unique={torch.unique(col).numel()}')
    print()

print('unique radii values:', torch.unique(CAP['radii'][-1]).tolist()[:12])
print('output mean:', out.mean().item())
