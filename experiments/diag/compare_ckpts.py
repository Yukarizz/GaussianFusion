"""Sharpness-focused evaluation of several checkpoints.

Reports, per checkpoint:
  PSNR      vs the visible GT and vs the fusion target
  grad ratio  output gradient energy / GT gradient energy  (1.0 = as sharp)
  edge PSNR   PSNR restricted to the top-10% highest-gradient pixels of the GT
  lap var     variance of the Laplacian (focus measure)

Usage: python compare_ckpts.py name1=ckpt1.npz name2=ckpt2 ...
"""
import os
import sys
import importlib.util
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'experiments', 'train', 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)

import kornia  # noqa: E402


def psnr(a, b, mask=None):
    se = ((a - b) ** 2)
    if mask is not None:
        h, w = mask.shape[2], mask.shape[3]
        se = se[:, :, :h, :w] * mask
        return (-10.0 * torch.log10(se.sum() / mask.sum() / a.shape[1] + 1e-8)).item()
    return (-10.0 * torch.log10(se.mean() + 1e-8)).item()


def grad_energy(x):
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean().item()
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean().item()
    return (gx + gy) / 2


def lap_var(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, k, groups=x.shape[1]).var().item()


sample = torch.load(os.path.join(ROOT, 'experiments/train/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()
vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']

_vy = kornia.color.rgb_to_ycbcr(vis_gt)
_iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
fusion_target = kornia.color.ycbcr_to_rgb(
    torch.cat([torch.max(_vy[:, 0:1], _iy[:, 0:1]), _vy[:, 1:]], dim=1)).clamp(0, 1)
blend = (0.5 * vis_0 + 0.5 * vis_N).clamp(0, 1)

# edge mask: top-10% gradient pixels of the GT
g = vis_gt.mean(1, keepdim=True)
gx = (g[:, :, :, 1:] - g[:, :, :, :-1]).abs()[:, :, :222, :222]
gy = (g[:, :, 1:, :] - g[:, :, :-1, :]).abs()[:, :, :222, :222]
gm = gx + gy
thr = torch.quantile(gm.flatten(), 0.90)
edge_mask = (gm >= thr).float()

gt_grad = grad_energy(vis_gt)
gt_lap = lap_var(vis_gt)
print(f'GT: grad={gt_grad:.5f} lap_var={gt_lap:.2e}')
print(f'edge pixels: {edge_mask.sum().item():.0f} / {edge_mask.numel()}')
print()
hdr = (f'{"run":<18} | {"PSNR->gt":>9} | {"PSNR->tgt":>9} | {"grad ratio":>10} | '
       f'{"edge PSNR":>9} | {"lap ratio":>9} | {"std":>6}')
print(hdr)
print('-' * len(hdr))
print(f'{"alpha-blend":<18} | {psnr(blend, vis_gt):>9.2f} | {psnr(blend, fusion_target):>9.2f} | '
      f'{grad_energy(blend) / gt_grad:>10.3f} | {psnr(blend, vis_gt, edge_mask):>9.2f} | '
      f'{lap_var(blend) / gt_lap:>9.3f} | {blend.std().item():>6.3f}')

tiles = [vis_0[0], vis_N[0], vis_gt[0], blend[0]]
for arg in sys.argv[1:]:
    # name=ckpt|cov_temp|cra_temp|offset_max|color_shift
    name, rest = arg.split('=', 1)
    ckpt, cfg = (rest.split('|', 1) + [''])[:2] if '|' in rest else (rest, '')
    parts = (cfg.split('|') if cfg else [])
    cov = parts[0] if len(parts) > 0 else '0'
    cra = parts[1] if len(parts) > 1 else '0'
    off = parts[2] if len(parts) > 2 else '16'
    shift = parts[3] if len(parts) > 3 else '2.0'
    os.environ['OVERFIT_COV_TEMP'] = cov
    os.environ['OVERFIT_CRA_TEMP'] = cra
    os.environ['OVERFIT_OFFSET_MAX'] = off
    os.environ['OVERFIT_COLOR_SHIFT'] = shift
    os.environ['OVERFIT_DENSE'] = 'none'
    model = ovf.build_model().cuda().eval()
    model.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=False)
    with torch.no_grad():
        out = model(b['vis_anchor0'], b['ir_anchor0'],
                    b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau).clamp(0, 1)
    print(f'{name:<18} | {psnr(out, vis_gt):>9.2f} | {psnr(out, fusion_target):>9.2f} | '
          f'{grad_energy(out) / gt_grad:>10.3f} | {psnr(out, vis_gt, edge_mask):>9.2f} | '
          f'{lap_var(out) / gt_lap:>9.3f} | {out.std().item():>6.3f}')
    tiles.append(out[0])

save_image(torch.cat(tiles, dim=2), 'compare_preds.png')
print('\nsaved compare_preds.png')
