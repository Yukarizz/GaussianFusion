"""隔离实验：模型路径 vs 直接调用，定位 project kernel 输出全零的原因。"""
import os
import sys

import torch

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **{k: v for k, v in kw.items() if k != 'device_type'})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gsplat.cuda as gsc
import models.gaussian_fusion as gf
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

captured = {}
orig_proj = gf.project_gaussians_2d


def wrapped(means2d, L, H, W, tb, clip=0.01):
    captured['means'] = means2d.detach().clone()
    captured['L'] = L.detach().clone()
    captured['H'], captured['W'], captured['tb'] = H, W, tb
    return orig_proj(means2d, L, H, W, tb, clip)


gf.project_gaussians_2d = wrapped

device = torch.device('cuda')
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
model = build_model().to(device)
model.train()

sample = torch.load('/tmp/overfit_smoke/sample.pt')
b = {k: sample[k].unsqueeze(0).to(device) for k in KEYS}
tau = sample['tau'].to(device)
scale = sample['scale'].unsqueeze(0).to(device)

print('=== forward ===')
with torch.no_grad():
    model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
          scale=scale, tau=tau)
torch.cuda.synchronize()

means, L = captured['means'], captured['L']
H, W, tb = captured['H'], captured['W'], captured['tb']
N = means.shape[0]
print(f'captured: N={N} H={H} W={W} tb={tb}')
print(f'  means: min={means.min().item():.4f} max={means.max().item():.4f} '
      f'contig={means.is_contiguous()}')
print(f'  L: min={L.min().item():.4f} max={L.max().item():.4f} contig={L.is_contiguous()}')
print(f'  L per-component min: {[round(L[:, i].min().item(), 4) for i in range(3)]}')
print(f'  L per-component max: {[round(L[:, i].max().item(), 4) for i in range(3)]}')

raw = gsc.project_gaussians_2d_forward


def probe(means_, L_, n, h, w, tb_, tag):
    xys, depths, radii, conics, nth = raw(n, means_, L_, h, w, tb_, 0.01)
    torch.cuda.synchronize()
    print(f'[{tag}] radii max={radii.max().item()} nonzero={int((radii > 0).sum())}/{n} '
          f'nth sum={nth.sum().item()} xys absmax={xys.abs().max().item():.3f}')
    return radii.max().item()


# A: 模型真实张量
probe(means, L, N, H, W, tb, 'model tensors')
# B: 模型 means + 合成 L
Ls = torch.tensor([[0.9, 0.0, 1.1]] * N, device=device)
probe(means, Ls, N, H, W, tb, 'model means + synth L')
# C: 合成 means + 模型 L
ms = torch.zeros(N, 2, device=device)
ms[:, 0] = torch.linspace(-0.8, 0.8, N, device=device)
probe(ms, L, N, H, W, tb, 'synth means + model L')
# D: 合成 means + 合成 L（同 N）
probe(ms, Ls, N, H, W, tb, 'synth + synth, N=12544')
# E: 小 N 对照
probe(ms[:256], Ls[:256], 256, H, W, tb, 'synth + synth, N=256')
# F: 模型 L 在 float64 / 其它 tile_bounds 下
probe(means, L, N, H, W, (1, 1, 1), 'model tensors, tb=(1,1,1)')
