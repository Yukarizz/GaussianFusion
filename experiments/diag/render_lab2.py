"""渲染实验室 v2：定量定位"边缘不锐利"的瓶颈。

指标：
  - PSNR / SSIM（对融合目标）
  - 等效模糊 σ：找 σ 使 PSNR(blur(target,σ), target) ≈ PSNR(output, target)
  - 每像素重叠高斯数 out_w（决定低通强度）
  - 协方差字典的坍缩程度（softmax 权重分布）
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
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.rasterize_sum import rasterize_gaussians_sum
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

device = torch.device('cuda')
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
CKPT = os.environ.get('CKPT', 'overfit_seed2/model_overfit.pth')
SAMPLE = os.environ.get('SAMPLE', 'overfit_single/sample.pt')

model = build_model().to(device)
sd = torch.load(CKPT, map_location='cpu')
missing, unexpected = model.load_state_dict(sd, strict=False)
if missing or unexpected:
    print(f'[load] 缺失键(用默认初始化): {list(missing)[:6]} | 多余键: {list(unexpected)[:6]}')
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

color, cov, xyz = captured['color'], captured['cov'], captured['xyz']
H, W = captured['H'], captured['W']
sh, sw = captured['scale_h'], captured['scale_w']
B, N = color.shape[0], color.shape[1]

vy = kornia.color.rgb_to_ycbcr(b['vis_gt'])
iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
target = kornia.color.ycbcr_to_rgb(
    torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(a, t):
    return float(-10 * torch.log10(F.mse_loss(a.clamp(0, 1), t).clamp_min(1e-10)))


def ssim(a, t):
    a, t = a.clamp(0, 1), t.clamp(0, 1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a = F.avg_pool2d(a, 11, 1, 5)
    mu_t = F.avg_pool2d(t, 11, 1, 5)
    sa = F.avg_pool2d(a * a, 11, 1, 5) - mu_a ** 2
    st = F.avg_pool2d(t * t, 11, 1, 5) - mu_t ** 2
    sat = F.avg_pool2d(a * t, 11, 1, 5) - mu_a * mu_t
    s = ((2 * mu_a * mu_t + c1) * (2 * sat + c2)) / \
        ((mu_a ** 2 + mu_t ** 2 + c1) * (sa + st + c2))
    return float(s.mean())


def blur_sigma(a, t, lo=0.0, hi=4.0, iters=25):
    """求等效模糊 σ：使 blur(target,σ) 的 PSNR 最接近 output 的 PSNR。"""
    p_out = psnr(a, t)
    best, best_s = 1e9, 0.0
    for i in range(iters):
        s = lo + (hi - lo) * i / (iters - 1)
        k = int(2 * round(3 * s) + 1)
        if k < 3:
            continue
        bimg = kornia.filters.gaussian_blur2d(t, (k, k), sigma=(s, s))
        p = psnr(bimg, t)
        if abs(p - p_out) < best:
            best, best_s = abs(p - p_out), s
    return best_s


def cholesky(c, min_std, cov_scale=1.0):
    L11 = c[..., 0] * cov_scale * sw / 2.0 + min_std[0]
    L21 = c[..., 1] * cov_scale * sh / 2.0
    L22 = c[..., 2] * cov_scale * sh / 2.0 + min_std[1]
    return torch.stack([L11, L21, L22], dim=-1)


def render(col, L, op, alpha_comp=False):
    tile_bounds = ((W + 15) // 16, (H + 15) // 16, 1)
    bg = torch.zeros(3, device=col.device)
    outs, info = [], None
    for i in range(B):
        xys, depths, radii, conics, nth = project_gaussians_2d(xyz[i], L[i], H, W, tile_bounds)
        rgb = rasterize_gaussians_sum(xys, depths, radii, conics, nth, col[i], op[i],
                                      H, W, 16, 16, background=bg).float()
        w = rasterize_gaussians_sum(xys, depths, radii, conics, nth, torch.ones_like(col[i]),
                                    op[i], H, W, 16, 16, background=bg)[..., :1].float()
        out = rgb if alpha_comp else rgb / w.clamp(min=1e-6)
        outs.append(out.permute(2, 0, 1).unsqueeze(0))
        info = (xys, radii, w)
    return torch.cat(outs, 0), info


L_model = cholesky(cov, (0.85, 1.0))
out_model, (xys_m, radii_m, w_m) = render(color, L_model, captured['opacity'])
overlap = w_m[w_m > 0.05].mean().item()

# oracle 颜色：GT 在高斯中心的取值
grid = xys_m.clone()
grid[..., 0] = grid[..., 0] / (W - 1) * 2 - 1
grid[..., 1] = grid[..., 1] / (H - 1) * 2 - 1
oracle_color = F.grid_sample(target, grid.view(1, N, 1, 2), mode='bilinear',
                              align_corners=True).squeeze(0).squeeze(-1).permute(1, 0).unsqueeze(0)

# 协方差字典坍缩诊断
with torch.no_grad():
    feat_ps = None
    # 直接复算字典权重
    ps_h = ps_w = 112
    gau = model.gau_dict
    vec = model.mlp_vector(gau)                      # [730, cov_dim]
    print('=' * 96)
    print('诊断')
    print(f'  高斯数 N={N}（ps 网格 {ps_h}x{ps_w} → 画布 {W}x{H}，间距 {W/ps_w:.1f} px）')
    print(f'  协方差跨高斯 std = {[round(v,6) for v in cov[0].std(0).tolist()]}  '
          f'→ {"完全恒定(字典已坍缩)" if cov[0].std(0).max() < 1e-6 else "逐高斯自适应"}')
    print(f'  半径 = {radii_m.min().item()}~{radii_m.max().item()} px (输出像素)')
    print(f'  每像素重叠高斯数 out_w ≈ {overlap:.1f}  →  除以权重和 ≈ 半径 {radii_m.float().mean().item():.0f}px 的低通')
    print(f'  颜色跨高斯 std = {[round(v,3) for v in color[0].std(0).tolist()]}，'
          f'范围 {color[0].min():.3f}~{color[0].max():.3f}')

# 颜色高频含量：预测颜色 vs oracle 颜色的高频残差
with torch.no_grad():
    hp_pred = color[0] - F.avg_pool2d(color[0].t().unsqueeze(0), 3, 1, 1).squeeze(0).t()
    hp_orac = oracle_color[0] - F.avg_pool2d(oracle_color[0].t().unsqueeze(0), 3, 1, 1).squeeze(0).t()
print(f'  颜色高频残差 std: 预测 {hp_pred.std().item():.4f} | oracle {hp_orac.std().item():.4f} '
      f'→ 比值 {hp_pred.std().item() / max(hp_orac.std().item(), 1e-9):.2f}')

print(f'\n目标: PSNR(vs 自身)=∞  SSIM=1.000')
print('=' * 96)
print(f'{"变体":44s} {"PSNR":>7s} {"SSIM":>7s} {"等效模糊σ":>10s}')

rows = []
variants = [
    ('① 模型原样', color, L_model, False),
    ('② oracle 颜色（GT 中心采样）', oracle_color, L_model, False),
    ('③ 模型颜色 + 半径缩小一半', color, cholesky(cov, (0.85, 1.0), cov_scale=0.5), False),
    ('④ oracle 颜色 + 半径缩小一半', oracle_color, cholesky(cov, (0.85, 1.0), cov_scale=0.5), False),
    ('⑤ oracle 颜色 + 半径缩到 ~1px', oracle_color, cholesky(cov, (0.20, 0.25), cov_scale=0.25), False),
    # 说明：radius 由 L 决定，L = cov*scale/2 + min_std
    ('⑥ 模型颜色 + 半径缩到 ~1px', color, cholesky(cov, (0.20, 0.25), cov_scale=0.25), False),
]
# 追加：模拟"可学习 opacity + 更小半径"的修复效果
op_low = torch.full_like(captured['opacity'], 0.15)
L_tiny = cholesky(cov, (0.10, 0.12), cov_scale=0.15)
variants += [
    ('⑦ 模型颜色 + opacity0.15 + alpha 合成', color, L_model, True),
    ('⑧ 模型颜色 + 小半径 + opacity0.15 + alpha', color, L_tiny, True),
    ('⑨ oracle 颜色 + 小半径 + opacity0.15 + alpha', oracle_color, L_tiny, True),
]
imgs = {}
for name, c, L, ac in variants:
    op = op_low if 'opacity0.15' in name else captured['opacity']
    img, info = render(c, L, op, alpha_comp=ac)
    img = img.clamp(0, 1)
    imgs[name] = img
    print(f'{name:44s} {psnr(img, target):7.2f} {ssim(img, target):7.4f} {blur_sigma(img, target):10.2f}')

# 字典权重分布
with torch.no_grad():
    # hook 一次前向，拿到 para_conv 的输出不可行；直接用 cov 的多样性判断
    pass

from torchvision.utils import save_image
order = list(imgs.keys())
strip = torch.cat([target[0]] + [imgs[k][0] for k in order], dim=2)
save_image(strip, 'render_lab2.png')
print(f'\nsaved render_lab2.png: 目标 | ' + ' | '.join(f'{i+1}' for i in range(len(order))))
