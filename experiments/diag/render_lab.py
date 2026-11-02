"""渲染实验室：定位 GaussianFusion 输出"边缘不锐利"的真正瓶颈。

方法：拿过拟合后的 checkpoint，固定高斯的位置/协方差/颜色等参数，
逐项替换成"理想值"(oracle)，重新光栅化，对比 PSNR 与锐度。

锐度定义：输出的 Y 通道平均梯度幅值（相对 GT 的比值，越接近 1 越锐）。
"""
import os
import sys

import torch
import torch.nn.functional as F
import kornia

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **kw)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gsplat
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.rasterize_sum import rasterize_gaussians_sum
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

device = torch.device('cuda')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
CKPT = os.environ.get('CKPT', 'overfit_seed2/model_overfit.pth')
SAMPLE = os.environ.get('SAMPLE', 'overfit_single/sample.pt')

model = build_model().to(device)
model.load_state_dict(torch.load(CKPT, map_location='cpu'))
model.eval()

captured = {}
orig_render = model._render_gaussian_params


def wrapper(color_all, cov_all, xyz_all, opacity_all, scale_h, scale_w,
            H, W, dense_sr_render, debug_tag='motion'):
    captured.update(dict(color=color_all.detach().clone(), cov=cov_all.detach().clone(),
                          xyz=xyz_all.detach().clone(), opacity=opacity_all.detach().clone(),
                          scale_h=scale_h, scale_w=scale_w, H=H, W=W))
    return orig_render(color_all, cov_all, xyz_all, opacity_all, scale_h, scale_w,
                       H, W, dense_sr_render, debug_tag)


model._render_gaussian_params = wrapper

s = torch.load(SAMPLE, map_location='cpu')
b = {k: s[k].unsqueeze(0).to(device) for k in KEYS}
tau = s['tau'].to(device)
scale = s['scale'].unsqueeze(0).to(device)

with torch.no_grad():
    base_out = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
                     scale=scale, tau=tau)

color = captured['color']      # [B,N,3]
cov = captured['cov']          # [B,N,3]
xyz = captured['xyz']          # [B,N,2] 归一化 [-1,1]
H, W = captured['H'], captured['W']
sh, sw = captured['scale_h'], captured['scale_w']
B, N = color.shape[0], color.shape[1]

# ---- 融合目标（模型真正拟合的对象）----
vy = kornia.color.rgb_to_ycbcr(b['vis_gt'])
iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
target = kornia.color.ycbcr_to_rgb(
    torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def lum(x):
    return kornia.color.rgb_to_ycbcr(x.clamp(0, 1))[:, 0:1]


def sharpness(x):
    g = lum(x)
    gx = (g[..., :, 1:] - g[..., :, :-1]).abs().mean()
    gy = (g[..., 1:, :] - g[..., :-1, :]).abs().mean()
    return float((gx + gy) / 2)


def psnr(a, t):
    mse = F.mse_loss(a.clamp(0, 1), t).clamp_min(1e-10)
    return float(-10 * torch.log10(mse))


def cholesky(cov, min_std):
    L11 = cov[..., 0] * sw / 2.0 + min_std[0]
    L21 = cov[..., 1] * sh / 2.0
    L22 = cov[..., 2] * sh / 2.0 + min_std[1]
    return torch.stack([L11, L21, L22], dim=-1)


def render(col, L, op, alpha_comp=False):
    """alpha_comp=False: 除以权重和（模型当前做法=邻域加权平均）
       alpha_comp=True : 直接用 alpha 合成结果（标准 splatting，前向遮挡）"""
    tile_bounds = ((W + 15) // 16, (H + 15) // 16, 1)
    bg = torch.zeros(3, device=col.device)
    outs = []
    for i in range(B):
        xys, depths, radii, conics, nth = project_gaussians_2d(xyz[i], L[i], H, W, tile_bounds)
        rgb = rasterize_gaussians_sum(xys, depths, radii, conics, nth, col[i], op[i],
                                      H, W, 16, 16, background=bg)
        if not alpha_comp:
            w = rasterize_gaussians_sum(xys, depths, radii, conics, nth,
                                        torch.ones_like(col[i]), op[i], H, W, 16, 16,
                                        background=bg)
            rgb = rgb / w[..., :1].clamp(min=1e-6)
        outs.append(rgb.permute(2, 0, 1).unsqueeze(0))
    return torch.cat(outs, 0), xys, radii


# ---- 诊断：预测参数的统计特征 ----
L_model = cholesky(cov, (0.85, 1.0))
xys_m, radii_m = render(color, L_model, captured['opacity'])[1:]
op = captured['opacity']
w_sum = rasterize_gaussians_sum(xys_m, torch.zeros_like(radii_m).float(), radii_m,
                                torch.zeros_like(cov[:, :, :3]).float(),
                                torch.zeros_like(radii_m), torch.ones_like(color[0]),
                                op[0], H, W, 16, 16,
                                background=torch.zeros(3, device=device))[..., :1]
print('=' * 78)
print('诊断：模型预测的高斯参数')
print(f'  颜色  : 跨高斯 std = {color[0].std(0).tolist()}  (范围 {color[0].min():.3f}~{color[0].max():.3f})')
print(f'  协方差: 跨高斯 std = {cov[0].std(0).tolist()}  (l11 {L_model[0,:,0].min():.2f}~{L_model[0,:,0].max():.2f})')
print(f'  半径  : min={radii_m.min().item()} max={radii_m.max().item()} '
      f'（{radii_m.flatten().numel()} 个高斯）')
print(f'  opacity: 全部固定为 {op.min().item():.1f}')
print(f'  每像素平均重叠高斯数 out_w ≈ {w_sum[w_sum > 0.01].mean().item():.1f} '
      f'（>1 说明输出是邻域加权平均 → 天然低通）')

# ---- oracle 颜色：GT 在高斯中心的取值 ----
grid = xys_m.clone()
grid[..., 0] = grid[..., 0] / (W - 1) * 2 - 1
grid[..., 1] = grid[..., 1] / (H - 1) * 2 - 1
oracle_color = F.grid_sample(target, grid.view(1, N, 1, 2), mode='bilinear',
                              align_corners=True).squeeze(0).squeeze(-1).permute(1, 0).unsqueeze(0)
print(f'  oracle 颜色跨高斯 std = {oracle_color[0].std(0).tolist()}')

tgt_sharp = sharpness(target)
print(f'\n目标图像锐度(平均 Y 梯度) = {tgt_sharp:.5f}')
print('=' * 78)
print(f'{"变体":38s} {"PSNR":>7s} {"锐度":>9s} {"锐度/目标":>9s}')

L_small = cholesky(cov, (0.15, 0.20))
variants = [
    ('① 模型原样（除以权重和）', color, L_model, op, False),
    ('② 模型原样 + 改用 alpha 合成', color, L_model, op, True),
    ('③ oracle 颜色 + 除以权重和', oracle_color, L_model, op, False),
    ('④ oracle 颜色 + alpha 合成', oracle_color, L_model, op, True),
    ('⑤ 模型颜色 + 小半径(0.15/0.2) + alpha', color, L_small, op, True),
    ('⑥ oracle 颜色 + 小半径 + alpha（表达力上限）', oracle_color, L_small, op, True),
]
imgs = {}
for name, c, L, o, ac in variants:
    img, _, _ = render(c, L, o, alpha_comp=ac)
    imgs[name] = img.clamp(0, 1)
    sh_ = sharpness(img)
    print(f'{name:38s} {psnr(img, target):7.2f} {sh_:9.5f} {sh_ / tgt_sharp:9.2f}')

# 顺便：模型原始输出的锐度
print(f'\n模型 forward 输出 PSNR={psnr(base_out, target):.2f}  '
      f'锐度={sharpness(base_out):.5f} ({sharpness(base_out) / tgt_sharp:.2f}x 目标)')

from torchvision.utils import save_image
order = list(imgs.keys())
strip = torch.cat([target[0]] + [imgs[k][0] for k in order], dim=2)
save_image(strip, 'render_lab.png')
print(f'\nsaved render_lab.png: 目标 | ' + ' | '.join(f'{i+1}' for i in range(len(order))))
for i, k in enumerate(order):
    print(f'  {i+1} = {k}')
