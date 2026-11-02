"""
overfit_single.py — GaussianFusion 单样本过拟合实验

问题：全量训练中模型输出退化为对两个锚帧的 alpha blending（运动物体糊成重影）。
本实验回答：把模型压在「单个训练样本」上反复拟合，它能否显著超过
alpha blending 基线？

  - 能 → 架构有表达能力，blending 坍缩是优化/泛化问题（数据/采样/正则/LR）
  - 不能 → 架构/损失/高斯渲染路径存在瓶颈

用法:
    python overfit_single.py --gpu 0 --steps 6000
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

# ---- torch 1.13 兼容垫片：仓库代码使用 torch.amp.custom_fwd（torch>=2.4 API）----
if not hasattr(torch.amp, 'custom_fwd'):
    _cuda_custom_fwd = torch.cuda.amp.custom_fwd

    def _compat_custom_fwd(fwd=None, **kwargs):
        kwargs.pop('device_type', None)
        return _cuda_custom_fwd(fwd, **kwargs)

    torch.amp.custom_fwd = _compat_custom_fwd

if not hasattr(torch.amp, 'custom_bwd'):
    _cuda_custom_bwd = torch.cuda.amp.custom_bwd

    def _compat_custom_bwd(inp=None, out=None, **kwargs):
        kwargs.pop('device_type', None)
        return _cuda_custom_bwd(inp, out, **kwargs)

    torch.amp.custom_bwd = _compat_custom_bwd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kornia
import models
import datasets
from train import FusionLoss


def psnr(pred, target):
    mse = F.mse_loss(pred, target, reduction='none').flatten(1).mean(dim=1).clamp_min(1e-10)
    return (-10.0 * torch.log10(mse)).mean().item()


def build_model():
    """与 configs/train/train-m3svd-fusion.yaml 完全一致的架构参数。

    唯一偏差：flow_model 用 spynet 而非 searaft —— 本机没有 SEA-RAFT 权重
    （yaml 里的 /root/autodl-tmp/... 是另一台机器的路径），且上次实际训练
    跑的也是 SpyNet。
    """
    return models.make({
        'name': 'gaussian-fusion',
        'args': {
            'encoder_spec': {
                'name': 'edsr-baseline',
                'args': {
                    'n_resblocks': 8, 'n_feats': 48, 'res_scale': 1,
                    'scale': [1], 'no_upsampling': True,
                    'n_colors': 48, 'rgb_range': 1, 'pretrained_path': None,
                }
            },
            'flow_model': 'spynet',
            'spynet_pretrained': 'sintel-final',
            'n_feats': 48,
            'freeze_spynet': True,
            'occ_threshold': 5.0,
            'gaussian_render_mode': 'motion',
            'motion_force_dense': False,
            # 'full' = 每个输出像素一个高斯（消除 2px 网格间隙），'none' = 112x112
            'motion_dense_mode': os.environ.get('OVERFIT_DENSE', 'none'),
            'full_res_color': False,
            'flow_driven_xyz': False,
            'occ_fusion': True,
            'occ_gamma': 4.0,
            'occ_gamma_flow_ref': 10.0,
            'motion_window_gain': 4.0,
            'motion_window_max': 5.0,
            'motion_window_flow_ref': 20.0,
            'aow_penalty': 'motion_hinge',
            'aow_window_cap': 10.0,
            'residual_flow': True,
            'residual_flow_hidden': 64,
            'residual_flow_max': 32.0,
            'multiscale_offset': True,
            'multiscale_offset_levels': 5,
            'multiscale_offset_specialized': 2,
            'multiscale_offset_hidden': 64,
            'multiscale_offset_convs': 3,
            # 累积偏移硬上限（ps px）；0 = 保持原实现（会发散）
            'multiscale_offset_max': float(os.environ.get('OVERFIT_OFFSET_MAX', '0')),
            # 协方差字典 / CRAM 的 softmax 温度（0 = 用模型默认）
            'cov_temperature': float(os.environ.get('OVERFIT_COV_TEMP', '10')),
            'cra_temperature': float(os.environ.get('OVERFIT_CRA_TEMP', '10')),
            'color_shift': float(os.environ.get('OVERFIT_COLOR_SHIFT', '0.0')),
            'min_std_base': float(os.environ.get('OVERFIT_MIN_STD_BASE', '0.85')),
        }
    })


def pick_sample(args):
    """从训练集扫描一个 tau=0.5 且帧间运动最大的样本并冻结。"""
    ds = datasets.make({
        'name': 'm3svd-temporal-fusion',
        'args': {
            'root_path': './data/M3SVD',
            'split': 'train',
            'vis_modality': 'visible_Enhance',
            'ir_modality': 'infrared_Enhance',
            'n_min': 8, 'n_max': 8,
            'scale_min': 1.0, 'scale_max': 1.0,
            'patch_size': args.patch,
            'augment': True,
            'crop_strategy': 'motion',  # 扫描阶段纯 motion 裁剪，优先命中运动区域
        }
    })
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    best = None
    n_half = 0
    for _ in range(args.scan):
        s = ds[random.randrange(len(ds))]
        if abs(s['tau'].item() - 0.5) > 1e-6:
            continue
        n_half += 1
        motion = (s['vis_anchor0'] - s['vis_anchor1']).abs().mean().item()
        if best is None or motion > best[0]:
            best = (motion, s)
    if best is None:
        raise RuntimeError(f'scanned {args.scan} samples, none with tau=0.5')
    motion, s = best
    print(f'[sample] video={s["video_id"]} frames(i,i+N,i+k,N)={s["frame_info"]} '
          f'tau={s["tau"].item():.3f} motion={motion:.4f} '
          f'(tau=0.5 candidates: {n_half}/{args.scan})', flush=True)
    return s, motion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patch', type=int, default=224)
    parser.add_argument('--scan', type=int, default=96)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='overfit_single')
    parser.add_argument('--log_every', type=int, default=25)
    parser.add_argument('--save_every', type=int, default=500)
    parser.add_argument('--init_seed', type=int, default=0,
                        help='模型初始化随机种子（决定 offset 头是否会爆炸）')
    parser.add_argument('--sample_file', default=None,
                        help='直接使用已保存的 sample.pt，跳过样本扫描')
    args = parser.parse_args()

    # 尊重外部已设置的 CUDA_VISIBLE_DEVICES（本机只有
    # CUDA_DEVICE_ORDER=PCI_BUS_ID + 数字索引能正确绑卡，bus id 字符串无效）
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')
    os.makedirs(args.out, exist_ok=True)

    # 渲染通路存活检查：gsplat 的 CUDA 扩展只编译了 sm_86（本机 RTX 3090）。
    # 若误跑到 sm_75 的 2080 Ti 上，kernel 会因 "no kernel image" 静默失败，
    # 输出常量背景、梯度全为 0 —— 那种情况下过拟合实验毫无意义。
    cap = torch.cuda.get_device_capability(0)
    print(f'[gpu] {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), '
          f'CUDA_VISIBLE_DEVICES={args.gpu}', flush=True)
    if cap != (8, 6):
        print(f'[warn] 当前 GPU 架构为 sm_{cap[0]}{cap[1]}，'
              f'而 gsplat 扩展仅编译了 sm_86（RTX 3090）。'
              f'请用 --gpu 指向 3090，否则渲染会静默失效。', flush=True)

    # ---------- 1. 冻结单个样本 ----------
    if args.sample_file:
        sample = torch.load(args.sample_file, map_location='cpu')
        motion = (sample['vis_anchor0'] - sample['vis_anchor1']).abs().mean().item()
        print(f'[sample] loaded from {args.sample_file}: video={sample["video_id"]} '
              f'frames={sample["frame_info"]} tau={sample["tau"].item():.3f} '
              f'motion={motion:.4f}', flush=True)
    else:
        sample, motion = pick_sample(args)
    keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
    b = {k: sample[k].unsqueeze(0).to(device) for k in keys}
    tau = sample['tau'].to(device)
    scale = sample['scale'].unsqueeze(0).to(device)
    torch.save({**{k: sample[k] for k in keys}, 'tau': sample['tau'],
                'scale': sample['scale'], 'video_id': sample['video_id'],
                'frame_info': sample['frame_info']},
               os.path.join(args.out, 'sample.pt'))

    vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']
    tau_f = float(tau.item())
    # 训练所用的融合目标（理论最优输出）：Y = max(vis_Y, ir_Y)，色度取 vis。
    # 模型的 PSNR 应当对标这个目标，而不是对标纯可见光 GT。
    _vy = kornia.color.rgb_to_ycbcr(vis_gt)
    _iy = kornia.color.rgb_to_ycbcr(b['ir_gt'])
    _tgt_y = torch.max(_vy[:, 0:1], _iy[:, 0:1])
    fusion_target = kornia.color.ycbcr_to_rgb(
        torch.cat([_tgt_y, _vy[:, 1:]], dim=1)).clamp(0, 1)
    blend = ((1.0 - tau_f) * vis_0 + tau_f * vis_N).clamp(0, 1)  # alpha blending 基线
    p_blend = psnr(blend, vis_gt)
    p_blend_tgt = psnr(blend, fusion_target)
    p_tgt = psnr(fusion_target, vis_gt)
    print(f'[baseline] PSNR alpha-blend -> vis_gt : {p_blend:.2f} dB', flush=True)
    print(f'[baseline] PSNR alpha-blend -> 融合目标: {p_blend_tgt:.2f} dB', flush=True)
    print(f'[baseline] PSNR 融合目标(理论上限) -> vis_gt : {p_tgt:.2f} dB', flush=True)
    print(f'[baseline] PSNR copy vis_0 -> vis_gt  : {psnr(vis_0, vis_gt):.2f} dB', flush=True)
    print(f'[baseline] PSNR copy vis_N -> vis_gt  : {psnr(vis_N, vis_gt):.2f} dB', flush=True)

    # ---------- 2. 模型 / 损失 / 优化器（与 train.py 一致） ----------
    torch.manual_seed(args.init_seed)
    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[model] trainable params: {n_params:,}', flush=True)
    print(f'[cfg] offset_max={os.environ.get("OVERFIT_OFFSET_MAX", "0")} '
          f'cov_temp={os.environ.get("OVERFIT_COV_TEMP", "10")} '
          f'cra_temp={os.environ.get("OVERFIT_CRA_TEMP", "10")} '
          f'dense={os.environ.get("OVERFIT_DENSE", "none")} '
          f'lambda_edge={os.environ.get("OVERFIT_LAMBDA_EDGE", "0")}', flush=True)

    # 渲染通路自检：先跑一次前向，确认高斯真的被光栅化（radii > 0），
    # 否则输出是常量背景、梯度为 0，训练会「假收敛」。
    with torch.no_grad():
        probe = model(b['vis_anchor0'], b['ir_anchor0'],
                      b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)
    stats = dict(getattr(model, '_debug_stats', {}))
    rmax = stats.get('radii_max', 0.0)
    print(f'[render-check] radii_max={rmax} '
          f'coverage_low_frac={stats.get("coverage_low_frac", 0):.2%} '
          f'probe_mean={probe.mean().item():.4f}', flush=True)
    if rmax <= 0:
        raise RuntimeError(
            '高斯渲染通路未生效（radii 全为 0）：多半是 GPU 架构不匹配 '
            '(扩展只编译了 sm_86/RTX3090)。请在 3090 上运行本实验。')

    criterion = FusionLoss(lambda_int=1.0, lambda_color=1.0, lambda_grad=2.0,
                           lambda_temporal=0.0, lambda_aux_vis=1.0,
                           lambda_aux_ir=1.0, lambda_aow=0.0,
                           lambda_edge=float(os.environ.get('OVERFIT_LAMBDA_EDGE', '0')),
                           edge_gamma=float(os.environ.get('OVERFIT_EDGE_GAMMA', '1.0')))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr / 10.0)

    def forward_eval():
        """no_grad 前向，返回 (fused, aux_outputs)。"""
        with torch.no_grad():
            fused = model(b['vis_anchor0'], b['ir_anchor0'],
                          b['vis_anchor1'], b['ir_anchor1'],
                          scale=scale, tau=tau)
            aux = model.get_aux_outputs()
        return fused, aux

    def save_grid(step, fused, aux):
        pred = fused.clamp(0, 1)
        strip = torch.cat([vis_0[0], vis_N[0], vis_gt[0], blend[0], pred[0],
                           ((pred - vis_gt).abs() * 5.0).clamp(0, 1)[0]], dim=2)
        save_image(strip, os.path.join(args.out, f'step_{step:05d}.png'))
        aux_v = aux.get('vis_tau')
        aux_i = aux.get('ir_tau')
        if aux_v is not None and aux_i is not None:
            strip2 = torch.cat([b['ir_anchor0'][0], b['ir_anchor1'][0], b['ir_gt'][0],
                                aux_i.clamp(0, 1)[0], aux_v.clamp(0, 1)[0]], dim=2)
            save_image(strip2, os.path.join(args.out, f'aux_{step:05d}.png'))

    # ---------- 3. 过拟合循环 ----------
    history = []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        fused = model(b['vis_anchor0'], b['ir_anchor0'],
                      b['vis_anchor1'], b['ir_anchor1'],
                      scale=scale, tau=tau)
        temporal_loss = model.get_temporal_regularization()
        aux_outputs = model.get_aux_outputs()
        aow_loss = model.get_aow_regularization()
        loss, ld = criterion(fused, b['vis_gt'], b['ir_gt'],
                             temporal_loss=temporal_loss,
                             aux_outputs=aux_outputs, aow_loss=aow_loss)
        if not math.isfinite(ld['loss_total']):
            print(f'[warn] non-finite loss at step {step}, skip', flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == 1:
            model.eval()
            fused_e, aux_e = forward_eval()
            p_pred = psnr(fused_e, vis_gt)
            aux_v_psnr = (psnr(aux_e['vis_tau'], vis_gt)
                          if aux_e and 'vis_tau' in aux_e else float('nan'))
            aux_i_psnr = (psnr(aux_e['ir_tau'], b['ir_gt'])
                          if aux_e and 'ir_tau' in aux_e else float('nan'))
            stats = dict(getattr(model, '_debug_stats', {}))
            model.train()
            rec = dict(step=step, lr=opt.param_groups[0]['lr'], **ld,
                       psnr_pred=p_pred, psnr_blend=p_blend,
                       psnr_pred_vs_target=psnr(fused_e, fusion_target),
                       psnr_blend_vs_target=p_blend_tgt,
                       psnr_target_vs_visgt=p_tgt,
                       l1_to_vis0=F.l1_loss(fused_e, vis_0).item(),
                       l1_to_visN=F.l1_loss(fused_e, vis_N).item(),
                       aux_vis_psnr=aux_v_psnr, aux_ir_psnr=aux_i_psnr)
            history.append(rec)
            print(f"step {step:5d} | total {ld['loss_total']:.4f} "
                  f"(int {ld['loss_int']:.4f} col {ld['loss_color']:.4f} "
                  f"grad {ld['loss_grad']:.4f} auxV {ld['loss_aux_vis']:.4f} "
                  f"auxI {ld['loss_aux_ir']:.4f}) | "
                  f"PSNR {p_pred:6.2f} (blend {p_blend:.2f}, Δ {p_pred - p_blend:+.2f}) "
                  f"| vs目标 {rec['psnr_pred_vs_target']:6.2f} "
                  f"(blend {p_blend_tgt:.2f}) | "
                  f"auxVis {aux_v_psnr:6.2f} auxIR {aux_i_psnr:6.2f} | "
                  f"radii[{stats.get('radii_min', 0):.2f},{stats.get('radii_max', 0):.2f}] "
                  f"zero={stats.get('radii_zero_frac', 0):.2%} | {time.time() - t0:.0f}s",
                  flush=True)
            with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
                json.dump(history, f, indent=1)

        if step % args.save_every == 0 or step == args.steps:
            model.eval()
            fused_e, aux_e = forward_eval()
            save_grid(step, fused_e, aux_e)
            model.train()

    # ---------- 4. 结论 ----------
    final = history[-1]
    torch.save(model.state_dict(), os.path.join(args.out, 'model_overfit.pth'))
    print('=' * 72, flush=True)
    print(f"Final step {final['step']}: loss={final['loss_total']:.4f}", flush=True)
    print(f"  相对可见光 GT : 模型 {final['psnr_pred']:.2f} dB | "
          f"alpha-blend {final['psnr_blend']:.2f} dB | "
          f"融合目标(理论上限) {final['psnr_target_vs_visgt']:.2f} dB", flush=True)
    print(f"  相对融合目标  : 模型 {final['psnr_pred_vs_target']:.2f} dB | "
          f"alpha-blend {final['psnr_blend_vs_target']:.2f} dB", flush=True)
    print(f"  F_tau 重建: Vi_tau {final['aux_vis_psnr']:.2f} dB | "
          f"IR_tau {final['aux_ir_psnr']:.2f} dB", flush=True)
    d_tgt = final['psnr_pred_vs_target'] - final['psnr_blend_vs_target']
    d_vis = final['psnr_pred'] - final['psnr_target_vs_visgt']
    if d_tgt >= 1.0:
        print(f'VERDICT: 拟合融合目标上比 alpha blending 高 {d_tgt:+.2f} dB，'
              f'且达到理论上限的 {final["psnr_pred"]:.2f}/{final["psnr_target_vs_visgt"]:.2f} dB'
              f'（相对上限 {d_vis:+.2f} dB）→ 单样本可正常收敛，架构具备表达能力。',
              flush=True)
    else:
        print(f'VEDICT: 拟合融合目标仅比 alpha blending 高 {d_tgt:+.2f} dB → '
              f'未能有效拟合中间帧。', flush=True)
    print(f"Saved: {args.out}/metrics.json, step_*.png, aux_*.png, "
          f"model_overfit.pth, sample.pt", flush=True)


if __name__ == '__main__':
    main()
