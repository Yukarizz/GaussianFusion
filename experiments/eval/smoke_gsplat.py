"""Check that gsplat's CUDA kernels actually run on this GPU (sm_75 / 2080 Ti).

Coordinate convention (from GaussianFusion._base_xyz): xyz is normalised to
[-1, 1], NOT pixel coords.  Passing pixel coords puts every Gaussian off
canvas and the rasterizer silently returns zeros.
"""
import torch
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.rasterize_sum import rasterize_gaussians_sum

dev = 'cuda:0'
H, W, N = 224, 224, 56 * 56
BLOCK_H, BLOCK_W = 16, 16

torch.manual_seed(0)
# normalised coords, as the model does
xyz = (torch.rand(N, 2, device=dev) * 2 - 1)
# std in the same units as the model: ~ (0.85 px) * (2 / H)
std = (0.85 * 2.0 / H)
chol = torch.rand(N, 3, device=dev) * std + std
color = torch.rand(N, 3, device=dev, requires_grad=True)
opacity = torch.ones(N, 1, device=dev)
bg = torch.zeros(3, device=dev)
tb = ((W + BLOCK_W - 1) // BLOCK_W, (H + BLOCK_H - 1) // BLOCK_H, 1)

xys, depths, radii, conics, num_tiles_hit = project_gaussians_2d(xyz, chol, H, W, tb)
print('project ok | radii>0:', int((radii > 0).sum()), '/', N,
      '| tiles_hit>0:', int((num_tiles_hit > 0).sum()))

out = rasterize_gaussians_sum(xys, depths, radii, conics, num_tiles_hit,
                              color, opacity, H, W, BLOCK_H, BLOCK_W,
                              background=bg, return_alpha=False)
nz = (out.sum(-1) > 1e-6).float().mean().item()
print('rasterize | out sum =', out.sum().item(), '| nonzero frac =', nz)

out.sum().backward()
print('backward | grad sum =', color.grad.abs().sum().item())
torch.cuda.synchronize()

assert out.sum().item() > 0, 'RASTERIZER PRODUCED ALL ZEROS'
print('SMOKE PASS')
