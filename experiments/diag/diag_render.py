"""诊断脚本：打印高斯渲染管线的中间值，定位 radii=0 的原因。"""
import os
import sys

import torch

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **{k: v for k, v in kw.items() if k != 'device_type'})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gsplat
import models.gaussian_fusion as gf
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

orig_proj = gf.project_gaussians_2d
orig_rast = gf.rasterize_gaussians_sum


def stats(t, name):
    t = t.detach()
    print(f'  {name}: shape={tuple(t.shape)} min={t.min().item():.4f} '
          f'max={t.max().item():.4f} mean={t.float().mean().item():.4f} '
          f'nan={torch.isnan(t).sum().item()} inf={torch.isinf(t).sum().item()}')


def wrapped_proj(means2d, L, H, W, tb, clip_thresh=0.01):
    print(f'[project] H={H} W={W} tile_bounds={tb}')
    stats(means2d, 'means2d(xyz)')
    stats(L, 'L_elements')
    out = orig_proj(means2d, L, H, W, tb, clip_thresh)
    xys, depths, radii, conics, nth = out
    stats(xys, 'xys(px)')
    stats(radii, 'radii')
    print(f'  radii==0 frac: {(radii == 0).float().mean().item():.2%}')
    stats(nth, 'num_tiles_hit')
    print(f'  total intersects: {nth.sum().item()}')
    stats(conics, 'conics')
    return out


def wrapped_rast(xys, depths, radii, conics, nth, colors, opacity, H, W, BH, BW,
                 background=None, return_alpha=False):
    print(f'[rasterize] H={H} W={W} n_gauss={xys.shape[0]}')
    stats(colors, 'colors')
    stats(opacity, 'opacity')
    out = orig_rast(xys, depths, radii, conics, nth, colors, opacity, H, W, BH, BW,
                    background=background, return_alpha=return_alpha)
    stats(out, 'out_img')
    return out


gf.project_gaussians_2d = wrapped_proj
gf.rasterize_gaussians_sum = wrapped_rast

device = torch.device('cuda')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
model = build_model().to(device)
model.train()

sample = torch.load('/tmp/overfit_smoke/sample.pt')
b = {k: sample[k].unsqueeze(0).to(device) for k in KEYS}
tau = sample['tau'].to(device)
scale = sample['scale'].unsqueeze(0).to(device)

print('=== forward (init weights) ===')
fused = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
              scale=scale, tau=tau)
stats(fused, 'fused')
print('fused unique values:', torch.unique(fused)[:10])
print('requires_grad of fused:', fused.requires_grad)
if fused.requires_grad:
    loss = fused.abs().mean()
    loss.backward()
    n_with_grad = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    print(f'params with non-zero grad: {n_with_grad}/{n_total}')
    for name, p in model.named_parameters():
        if p.requires_grad:
            g = p.grad
            print(f'  {name}: grad_none={g is None} '
                  f'grad_zero={(g.abs().sum().item() == 0) if g is not None else "-"}')
