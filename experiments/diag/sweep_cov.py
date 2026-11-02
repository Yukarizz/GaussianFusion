"""Free (no training) probe: how does output sharpness / PSNR respond to the
Gaussian radius?  Every Gaussian currently shares one covariance, giving a
radius of 6-7 px on a 2 px grid -> heavy overlap -> blur.

We reuse a trained checkpoint and simply rescale the Cholesky factor that is
fed to the rasterizer, then measure PSNR against both the visible GT and the
fusion target.

Usage: python sweep_cov.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch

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

_orig_project = gf.project_gaussians_2d
SCALE = {'v': 1.0}
CAP = {}


def patched_project(xyz, chol, H, W, tb):
    s = SCALE['v']
    if s != 1.0:
        chol = chol * s
    res = _orig_project(xyz, chol, H, W, tb)
    CAP['radii'] = res[2].detach().float()
    return res


gf.project_gaussians_2d = patched_project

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
tau_f = float(tau.item())
blend = ((1.0 - tau_f) * vis_0 + tau_f * vis_N).clamp(0, 1)
import kornia  # noqa: E402
_vy = kornia.color.rgb_to_ycbcr(vis_gt)
_iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
_tgt_y = torch.max(_vy[:, 0:1], _iy[:, 0:1])
fusion_target = kornia.color.ycbcr_to_rgb(torch.cat([_tgt_y, _vy[:, 1:]], dim=1)).clamp(0, 1)

print(f'checkpoint: {CKPT}')
print(f'reference  alpha-blend -> vis_gt : {psnr(blend, vis_gt):.2f} dB')
print(f'reference  alpha-blend -> target : {psnr(blend, fusion_target):.2f} dB')
print()
print(f'{"cov_scale":>9} | {"radii":>5} | {"PSNR->vis_gt":>12} | {"PSNR->target":>12} | {"vs blend":>8}')
print('-' * 62)

for s in [1.0, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]:
    SCALE['v'] = s
    with torch.no_grad():
        out = model(b['vis_anchor0'], b['ir_anchor0'],
                    b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)
    out_c = out.clamp(0, 1)
    r = CAP['radii']
    p_gt = psnr(out_c, vis_gt)
    p_tg = psnr(out_c, fusion_target)
    print(f'{s:>9.2f} | {r.max().item():>5.1f} | {p_gt:>12.2f} | {p_tg:>12.2f} | '
          f'{p_gt - psnr(blend, vis_gt):>+8.2f}')
