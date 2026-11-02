"""Is the feature map that feeds the colour head spatially coherent?

Captures: feat_ps (per-Gaussian latent), the conv_color logits (before the
sigmoid shift), and the resulting colours; reports spatial smoothness and
saves a PCA visualisation of feat_ps.

Usage: python diag_feat.py <checkpoint.pth> [cov_temp] [cra_temp]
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
_orig_predict = gf.GaussianFusion._predict_color_offset


def patched_predict(self, feat_ps, tau):
    CAP['feat_ps'] = feat_ps.detach().float().cpu()
    out = _orig_predict(self, feat_ps, tau)
    return out


gf.GaussianFusion._predict_color_offset = patched_predict

_orig_render = gf.GaussianFusion._render_gaussian_params


def patched_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw):
    CAP['color'] = color_all.detach().float().cpu()
    o = _orig_render(self, color_all, cov_all, xyz_all, opacity_all, *a, **kw)
    return o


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


def smoothness(x):
    """ratio of adjacent-pixel difference to overall std; ~0 = smooth image."""
    d = ((x[:, :, 1:, :] - x[:, :, :-1, :]) ** 2).mean() + \
        ((x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2).mean()
    return (d / 2 / (x.var() + 1e-8)).item()


feat = CAP['feat_ps']
col = CAP['color']
gt = b['vis_gt']
print(f'feat_ps {tuple(feat.shape)} : mean={feat.mean():.4f} std={feat.std():.4f} '
      f'smoothness={smoothness(feat):.3f}')
print(f'colour   {tuple(col.shape)} : mean={col.mean():.4f} std={col.std():.4f}')
print(f'vis_gt   {tuple(gt.shape)} : smoothness={smoothness(gt):.3f}  (reference)')

N = col.shape[1]
side = int(round(N ** 0.5))
cgrid = col[0].reshape(side, side, 3).permute(2, 0, 1).unsqueeze(0)
print(f'colour grid smoothness={smoothness(cgrid):.3f}')

# PCA of feat_ps -> 3 channels, as an image
f = feat[0].reshape(feat.shape[1], -1)          # [C, N]
f = f - f.mean(dim=1, keepdim=True)
u, s, v = torch.pca_lowrank(f.t(), q=3)
proj = f.t() @ u                                 # [N, 3]
proj = proj.reshape(side, side, 3).permute(2, 0, 1).unsqueeze(0)
proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)
print(f'feat PCA    smoothness={smoothness(proj):.3f}')
print(f'PCA sing.vals: {s.tolist()}')

save_image(torch.cat([
    b['vis_gt'][0],
    proj[0],
    F.interpolate(cgrid.cuda(), size=(224, 224), mode='nearest')[0],
    pred.clamp(0, 1)[0],
], dim=2), 'featpca.png')
print('saved featpca.png  (GT | feat_ps PCA | colour grid | final render)')
