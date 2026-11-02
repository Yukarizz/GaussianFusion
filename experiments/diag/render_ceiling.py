"""Upper-bound test of the render path: feed the GROUND TRUTH colours onto the
Gaussian grid (no learned anything) and see whether rasterisation can
reproduce the image at all.

If this PSNR is high (>30 dB), splatting is fine and the model/training is at
fault.  If it is low, the renderer itself is broken.

Usage: python render_ceiling.py [cov_value]
"""
import os
import sys
import importlib.util
import torch
import torch.nn.functional as F

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['OVERFIT_COV_TEMP'] = '0'
os.environ['OVERFIT_CRA_TEMP'] = '0'
os.environ['OVERFIT_OFFSET_MAX'] = '16'
os.environ['OVERFIT_DENSE'] = 'none'

ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


model = ovf.build_model().cuda().eval()

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
gt = sample['vis_gt'].unsqueeze(0).cuda()          # [1,3,224,224]
H = W = gt.shape[-1]

print(f'GT {tuple(gt.shape)}')

for side in (112, 224):
    for cov_v in (0.0, 0.5, 1.0, 2.0):
        N = side * side
        col = F.adaptive_avg_pool2d(gt, (side, side))          # [1,3,S,S]
        color_all = col.permute(0, 2, 3, 1).reshape(1, N, 3).contiguous()
        # grid in [-1,1], matching get_coord(): 2*(i/S)-1
        g = (2.0 * torch.arange(side, device='cuda') / side - 1.0)
        yy, xx = torch.meshgrid(g, g, indexing='ij')
        # _base_xyz stacks (y, x) -> xyz = [x_coord, y_coord]? follow code order
        xyz = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1).unsqueeze(0).contiguous()
        cov_all = torch.full((1, N, 3), cov_v, device='cuda')
        op = torch.ones(1, N, 1, device='cuda')

        with torch.no_grad():
            out = model._render_gaussian_params(color_all, cov_all, xyz, op,
                                                float(H) / side, float(W) / side,
                                                H, W, 1.0)
        out = out.clamp(0, 1)
        p_gt = psnr(out, gt)
        # nearest-neighbour upsample reference
        ref = F.interpolate(col, size=(H, W), mode='nearest')
        print(f'side={side:>3} cov={cov_v:>4.1f} | render->GT {p_gt:6.2f} dB '
              f'| nearest-upsample {psnr(ref, gt):6.2f} dB '
              f'| out mean={out.mean():.4f} std={out.std():.4f}')

# also check the (y,x) swapped ordering, since _base_xyz may pack differently
side = 112
N = side * side
col = F.adaptive_avg_pool2d(gt, (side, side))
color_all = col.permute(0, 2, 3, 1).reshape(1, N, 3).contiguous()
g = (2.0 * torch.arange(side, device='cuda') / side - 1.0)
yy, xx = torch.meshgrid(g, g, indexing='ij')
xyz_swapped = torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=1).unsqueeze(0).contiguous()
cov_all = torch.zeros(1, N, 3, device='cuda')
op = torch.ones(1, N, 1, device='cuda')
with torch.no_grad():
    out_s = model._render_gaussian_params(color_all, cov_all, xyz_swapped, op,
                                          float(H) / side, float(W) / side, H, W, 1.0).clamp(0, 1)
print()
print(f'[xy order check] stacked(x,y) -> GT : {psnr(out_s, gt):.2f} dB  '
      f'(if this is much higher, the base grid packs y first)')
