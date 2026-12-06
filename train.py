"""
Training script for GaussianFusion model.

Multi-modal temporal fusion with 2D Gaussian splatting.
Supports arbitrary spatiotemporal super-resolution.
"""

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

import yaml
from tqdm import tqdm
import wandb
from torchvision.utils import save_image

import models
import datasets
from utils import Averager, Timer, time_text, set_log_path, log
import kornia

from temporal_stability import (
    TemporalStabilityLoss, contrast_weight, fusion_target,
    handover_gate,
)

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def setup_distributed():
    """Initialize distributed training if launched with torchrun.
    
    Note: gsplat CUDA kernels only work on cuda:0. For multi-GPU training,
    each process must be launched with CUDA_VISIBLE_DEVICES set to a single GPU
    BEFORE Python starts (see jobs/train_gaussian_fusion.bsub for the wrapper).
    """
    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        # 每个 rank 绑定自己的那张卡（否则多进程会全部挤在物理 0 号卡上）
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        return local_rank
    return 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


class GradientLoss(nn.Module):
    """
    使用 Sobel 算子提取图像的梯度幅值，用于计算纹理损失。
    支持多通道（如 RGB = 3通道）的深度可分离卷积。
    """
    def __init__(self, channels=3):
        super().__init__()
        # 定义 Sobel 卷积核
        kernel_x = torch.tensor([[-1.,  0.,  1.], 
                                 [-2.,  0.,  2.], 
                                 [-1.,  0.,  1.]])
        kernel_y = torch.tensor([[-1., -2., -1.], 
                                 [ 0.,  0.,  0.], 
                                 [ 1.,  2.,  1.]])
        
        # 调整形状为 [out_channels, in_channels/groups, kH, kW]
        # 这里使用 depthwise 卷积，所以 in_channels/groups = 1
        self.weight_x = nn.Parameter(kernel_x.view(1, 1, 3, 3).repeat(channels, 1, 1, 1), requires_grad=False)
        self.weight_y = nn.Parameter(kernel_y.view(1, 1, 3, 3).repeat(channels, 1, 1, 1), requires_grad=False)

    def forward(self, x):
        # groups=x.shape[1] 确保分别对 R, G, B 通道计算梯度
        grad_x = F.conv2d(x, self.weight_x.to(x.device), padding=1, groups=x.shape[1])
        grad_y = F.conv2d(x, self.weight_y.to(x.device), padding=1, groups=x.shape[1])
        
        # 计算梯度幅值 (L1 范数近似)
        return torch.abs(grad_x) + torch.abs(grad_y)



def F_interp(x, size):
    """Bilinear resize for the router map (kept local to avoid a torch.nn
    functional import churn at module scope)."""
    import torch.nn.functional as _F
    return _F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class LapLoss(nn.Module):
    """Laplacian-pyramid L1 loss (the reconstruction objective RIFE trains with).

    Plain L1 is minimised by anything that preserves local means, so a renderer
    can lower it by averaging the two anchors towards grey -- that is precisely
    the failure mode measured here. Splitting the residual into a Gaussian
    pyramid and summing L1 at every level removes that escape: a blurred
    prediction still matches at the coarse levels but pays at the fine ones.
    """

    def __init__(self, max_levels=5, channels=1):
        super().__init__()
        self.max_levels = max_levels
        self.ch = channels
        k = torch.tensor([[1., 4., 6., 4., 1.],
                          [4., 16., 24., 16., 4.],
                          [6., 24., 36., 24., 6.],
                          [4., 16., 24., 16., 4.],
                          [1., 4., 6., 4., 1.]]) / 256.
        self.register_buffer('k5', k.view(1, 1, 5, 5).repeat(channels, 1, 1, 1))

    def _blur(self, x):
        # the criterion is never .to(device) in train.py, so follow the input
        k = self.k5.to(device=x.device, dtype=x.dtype)
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), k,
                        groups=self.ch)

    def _pyramid(self, x):
        out = []
        cur = x
        for _ in range(self.max_levels):
            down = self._blur(cur)[:, :, ::2, ::2]
            up = F.interpolate(down, size=cur.shape[-2:], mode='bilinear',
                               align_corners=False)
            out.append(cur - self._blur(up))
            cur = down
        return out

    def forward(self, pred, target):
        # keep the pyramid in fp32: under AMP the fp16 conv loses the fine levels
        pred, target = pred.float(), target.float()
        return sum(F.l1_loss(a, b) for a, b in
                   zip(self._pyramid(pred), self._pyramid(target)))


class CensusLoss(nn.Module):
    """Census-transform (local binary pattern) loss -- the other half of RIFE's objective.

    L1 and the Laplacian pyramid compare absolute intensities. That charges the
    model for a global exposure/gain change between the two anchors even when
    the structure it produced is right, and it scores a texture that is merely
    displaced by one pixel about as badly as a smeared one. The census
    transform replaces each pixel by the sign pattern of its 3x3 neighbourhood:
    invariant to any monotone brightness change, maximally sensitive to local
    contrast rather than local mean.

    It is the component of RIFE's recipe that acts on the failure measured
    here. The 8-frame gap contains auto-exposure jumps (measured: frame 456-457
    of 1207_1712 shifts mean luma 0.3916 -> 0.4139, and Spynet reads that as a
    uniform 41 px translation), and the visible defect -- translucent double
    edges -- is a *pattern* error, not a brightness error.
    """

    def __init__(self, channels=1, kernel=3):
        super().__init__()
        self.ch = channels
        self.k = kernel
        self.pad = kernel // 2

    def _census(self, x):
        x = x.float()
        n = self.k * self.k
        neigh = F.unfold(F.pad(x, (self.pad,) * 4, mode='replicate'), self.k)
        center = x.reshape(x.shape[0], x.shape[1], -1)
        center = center.repeat_interleave(n, dim=1)
        return torch.sign(neigh - center)

    def forward(self, pred, target):
        return F.l1_loss(self._census(pred), self._census(target.detach()))


class FusionLoss(nn.Module):
    """
    Decoupled combined loss for multi-modal temporal fusion.
    
    L = λ_int * L1_intensity + λ_color * L1_color + λ_grad * L1_gradient
        + λ_temporal * L_temporal + λ_aux_vis * L_aux_vis + λ_aux_ir * L_aux_ir
    
    1. Intensity Target: max(vis_y, ir_y) on Y channel to preserve IR thermal targets and Vis highlights.
    2. Color Target: L1 distance between fused CbCr and Vis CbCr to maintain natural colors.
    3. Gradient Target: max(|grad_vis|, |grad_ir|) to preserve sharpest textures from both modalities.
    """

    def __init__(self, lambda_int=1.0, lambda_lap=0.0,
                 lambda_color=1.0, lambda_grad=5.0,
                 lambda_temporal=0.0, lambda_aux_vis=0.0, lambda_aux_ir=0.0,
                 lambda_aow=0.0, lambda_edge=0.0, edge_gamma=1.0,
                 lambda_tc=0.0, lambda_cov=0.0, lambda_flow=0.0, channels=3,
                 lambda_anti=0.0, lambda_wgrad=0.0, lambda_sel=0.0,
                 lambda_fres=0.0, lambda_ar=0.0, lambda_res=0.0,
                 lambda_mask=0.0, mask_tau=0.01, lambda_bin=0.0,
                 lambda_tvm=0.0, lambda_census=0.0, lambda_ghost=0.0,
                 lambda_ssim=0.0, lambda_side=0.0,
                 lambda_tsr=0.0, lambda_sharp=0.0, tsr_contrast=1.0,
                 tsr_handover=True, chroma_reproject=False, lambda_grid=0.0):
        super().__init__()
        self.chroma_reproject = bool(chroma_reproject)
        self.lambda_grid = float(lambda_grid)
        self.lambda_int = lambda_int
        self.lambda_lap = float(lambda_lap)
        self.lambda_color = lambda_color  # 色彩损失权重
        self.lambda_grad = lambda_grad 
        self.lambda_temporal = lambda_temporal
        self.lambda_aux_vis = lambda_aux_vis
        self.lambda_aux_ir = lambda_aux_ir
        self.lambda_aow = lambda_aow      # AOW 窗口正则（抑制 SIREN 坍缩到最大窗口）
        # 边缘加权的梯度损失：普通 L1 梯度项对"高频缺失"的惩罚太弱，
        # 模型很容易收敛到"平均色"（输出糊）。这里用 GT 梯度幅值作权重，
        # 让边缘/纹理处的梯度误差被显著放大。
        self.lambda_edge = lambda_edge
        # Temporal consistency: match the frame-to-frame difference of the
        # output against that of the target. Temporal counterpart of loss_grad.
        self.lambda_tc = lambda_tc
        self.lambda_anti = lambda_anti
        self.lambda_wgrad = lambda_wgrad
        self.lambda_sel = lambda_sel
        self.lambda_fres = lambda_fres
        # Sub-pixel residual refinement (models/residual_refine.py).
        # Supervised by RIFE(out, GT), which exists only during training.
        self.lambda_res = float(lambda_res)
        self.lambda_ar = float(lambda_ar)
        # Layer-assignment mask: privileged distillation (see patch_mask.py)
        self.lambda_mask = float(lambda_mask)
        self.mask_tau = float(mask_tau)
        self.lambda_bin = float(lambda_bin)
        self.lambda_tvm = float(lambda_tvm)
        self.lambda_census = float(lambda_census)
        self.lambda_ghost = float(lambda_ghost)
        # Structural term. Every moving-object failure so far is a *structure*
        # error (one surface rendered as two), which L1 and PSNR both reward
        # blurring away. SSIM compares local mean/variance/covariance, so a
        # half-transparent double exposure is charged at full strength.
        self.lambda_ssim = float(lambda_ssim)
        # Shared-support supervision: the two side frames of the clip are
        # rendered from the same anchor pair as the centre frame, at tau 1/4
        # and 3/4, and charged with the same reconstruction objective.
        self.lambda_side = float(lambda_side)
        # Temporal stability: how our *error* changes between two renders of the
        # same anchor pair, weighted towards visible structure, plus a Laplacian
        # energy parity guard that charges softening the output to buy stability.
        self.tsr = TemporalStabilityLoss(w_residual=lambda_tsr,
                                         w_sharp=lambda_sharp,
                                         contrast_gamma=tsr_contrast,
                                         handover=tsr_handover)
        # Opacity binarization regularizer: punishes "in-between" per-Gaussian
        # alpha. An ambiguous alpha is what makes a moving object render as a
        # weighted average of itself and the background (semi-transparent
        # smear), because the rasterizer normalizes by the weight sum.
        self.lambda_cov = lambda_cov
        # Weight for the residual-flow self-supervision (see
        # GaussianFusion.compute_flow_selfsup). Lambda=0 disables it entirely
        # and the model is bit-identical to the previous behaviour.
        self.lambda_flow = lambda_flow
        self.edge_gamma = edge_gamma
        
        self.l1 = nn.L1Loss()
        self.lap_loss = LapLoss(max_levels=5, channels=1)
        self.census_loss = CensusLoss(channels=1, kernel=3)
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, reduction='mean')
        self.grad_operator = GradientLoss(channels=channels)

    def _weighted_l1(self, pred, target, weight):
        """Weighted L1: |pred - target| * weight, averaged over spatial dims.

        weight: [B, 1, H, W] in [0, 1], emphasizing moving regions.
        """
        diff = (pred - target).abs()                       # [B, C, H, W]
        w = weight.expand_as(diff)                         # broadcast
        return (diff * w).sum() / (w.sum() + 1e-8)

    def forward(self, fused, vis_gt, ir_gt, temporal_loss=None, aux_outputs=None,
                aow_loss=None, fused2=None, vis_gt2=None, ir_gt2=None,
                tsr_pair=None,
                cov_loss=None, flow_loss=None, blend_ref=None,
                ghost_ref=None,
                warp_pair=None, fres_loss=None, ar_pair=None,
                mask_map=None):
        """
        Args:
            fused: Model output [B, 3, H, W] (RGB).
            vis_gt: Visible GT [B, 3, H, W] (RGB).
            ir_gt: Infrared GT [B, 3, H, W] (1-channel repeated 3 times).
        """
        # ==========================================
        # 1. 强度损失 (Intensity Loss) & 色彩损失 (Color Loss)
        # ==========================================
        # 使用 kornia 将 RGB 转换到 YCbCr 色彩空间
        if self.chroma_reproject:
            # Keep the predicted luminance, take chroma from the visible frame.
            # Matches Eq.(1), fix_chroma.py, and every released fusion baseline.
            with torch.no_grad():
                _v = kornia.color.rgb_to_ycbcr(vis_gt)
            _f = kornia.color.rgb_to_ycbcr(fused)
            fused = kornia.color.ycbcr_to_rgb(
                torch.cat([_f[:, 0:1, :, :], _v[:, 1:3, :, :]], dim=1)
            ).clamp(0.0, 1.0)
        fused_ycbcr = kornia.color.rgb_to_ycbcr(fused)
        vis_ycbcr = kornia.color.rgb_to_ycbcr(vis_gt)
        
        # 提取 Y 通道 (亮度)，保持 shape 为 [B, 1, H, W]
        fused_y = fused_ycbcr[:, 0:1, :, :]
        vis_y = vis_ycbcr[:, 0:1, :, :]
        
        # 红外图像为单通道重复3次，提取第1个通道作为红外强度
        ir_int = ir_gt[:, 0:1, :, :]
        
        # 采用像素级最大值，保留 Vis 高光和 IR 热源 (仅在亮度通道进行)
        target_int = torch.max(vis_y, ir_int)
        loss_int = self.l1(fused_y, target_int)
        
        # [新增] 色彩损失：提取 Cb 和 Cr 通道，约束融合图像的色彩与可见光一致
        fused_cbcr = fused_ycbcr[:, 1:, :, :]
        vis_cbcr = vis_ycbcr[:, 1:, :, :]
        loss_color = self.l1(fused_cbcr, vis_cbcr)
        
        # ==========================================
        # 2. 梯度/纹理损失 (Gradient Loss)
        # ==========================================
        # 梯度损失依然可以在原始 RGB 空间计算，或者也可以改为仅在 Y 通道计算
        # 这里保持在你原有的设定（对全部通道算梯度）
        grad_fused = self.grad_operator(fused)
        with torch.no_grad():
            grad_vis = self.grad_operator(vis_gt)
            grad_ir = self.grad_operator(ir_gt)
            target_grad = torch.max(grad_vis, grad_ir) 
            
        loss_grad = self.l1(grad_fused, target_grad)

        # SSIM against the fusion target itself: max-Y luminance with the
        # visible chroma. Built from the tensors already on hand, so this is
        # one ycbcr->rgb conversion and no extra network.
        loss_ssim = fused.new_tensor(0.0)
        if self.lambda_ssim > 0:
            with torch.no_grad():
                _tgt_rgb = kornia.color.ycbcr_to_rgb(
                    torch.cat([target_int, vis_cbcr], dim=1)).clamp(0.0, 1.0)
            loss_ssim = self.ssim_loss(fused.clamp(0.0, 1.0), _tgt_rgb)

        # 边缘加权梯度损失：权重 = 目标梯度幅值（归一化到均值 1），
        # 只在"应该有强边缘"的位置重点惩罚梯度误差。
        loss_edge = fused.new_tensor(0.0)
        if self.lambda_edge > 0:
            with torch.no_grad():
                w_edge = target_grad.abs().mean(dim=1, keepdim=True) ** self.edge_gamma
                w_edge = w_edge / (w_edge.mean() + 1e-6)
            diff_grad = (grad_fused - target_grad).abs()
            loss_edge = (diff_grad * w_edge).sum() / (w_edge.expand_as(diff_grad).sum() + 1e-8)
        
        # ==========================================
        # 综合计算
        # ==========================================
        loss_lap = self.lap_loss(fused_y, target_int)

        # One-sided anti-grid term: penalise only checker energy ABOVE the
        # target's own level, so real edge detail is never charged.
        loss_grid = fused.new_tensor(0.0)
        if self.lambda_grid > 0:
            def _checker(y):
                # 2x2 diagonal difference at (i,j): (ul - ur - dl + dr)/2.
                # The four taps must be the four NEIGHBOURS of one 2x2 cell:
                # a period-2 checkerboard then gives |r| = its amplitude.
                # (Taking the two outer diagonal taps at distance 2 instead
                # makes every term share the same phase and r collapses to 0 --
                # that kernel is blind to exactly the artefact we want to kill.)
                ul = y[:, :, :-1, :-1]
                ur = y[:, :, :-1, 1:]
                dl = y[:, :, 1:, :-1]
                dr = y[:, :, 1:, 1:]
                return (ul - ur - dl + dr) * 0.5
            with torch.no_grad():
                _rt = _checker(target_int).abs()
            loss_grid = torch.relu(_checker(fused_y).abs() - _rt).mean()

        loss_census = fused.new_tensor(0.0)
        if self.lambda_census > 0:
            # On the luminance plane only: chroma carries no structure the
            # visible anchor does not already supply, and a census pattern is
            # meaningless where there is no contrast.
            loss_census = self.census_loss(fused_y, target_int)
        # Ghost-projection loss.
        #
        # `ghost_ref` is the half-half double exposure in the TARGET's own space
        # (max(Y of the averaged visible pair, Y of the averaged IR pair)), so
        # ghost_ref - target_int IS the ghost direction in image space. Measured
        # on 12 clean large-motion windows, every variant so far keeps ~65% of
        # that component along it (ghost coefficient 0.647-0.681, blend = 1.0):
        # the translucent doubling is two thirds intact, which is exactly what
        # the eye reports. PSNR and LPIPS cannot see it -- they reward the blend
        # (24.87 dB / 0.1312) over the model (23.26 / 0.2388) -- so they have
        # been ranking the wrong thing.
        #
        # This term charges only the component of the error that points ALONG
        # the ghost direction (relu, so erring away is free), normalised per
        # sample so its scale does not depend on how violently the object moved.
        # Minimising it forces the output to commit to one surface instead of
        # splitting the difference between the two exposures.
        loss_ghost = fused.new_tensor(0.0)
        if self.lambda_ghost > 0 and ghost_ref is not None:
            with torch.no_grad():
                g_dir = ghost_ref - target_int
                if g_dir.shape[-2:] != fused_y.shape[-2:]:
                    g_dir = F_interp(g_dir, fused_y.shape[-2:])
                g_dir = g_dir / (g_dir.pow(2).mean(dim=(2, 3), keepdim=True)
                                 .sqrt() + 1e-6)
            e = fused_y - target_int
            loss_ghost = (torch.relu(e * g_dir) ** 2).mean()
        total = (self.lambda_int * loss_int +
                 self.lambda_lap * loss_lap +
                 self.lambda_grid * loss_grid +
                 self.lambda_census * loss_census +
                 self.lambda_ghost * loss_ghost +
                 self.lambda_color * loss_color +
                 self.lambda_grad * loss_grad +
                 self.lambda_ssim * loss_ssim)
        if temporal_loss is None:
            temporal_loss = fused.new_tensor(0.0)
        total = total + self.lambda_temporal * temporal_loss

        loss_aux_vis = fused.new_tensor(0.0)
        loss_aux_ir = fused.new_tensor(0.0)
        if aux_outputs:
            aux_vis = aux_outputs.get('vis_tau')
            aux_ir = aux_outputs.get('ir_tau')
            mw = aux_outputs.get('motion_weight')
            if aux_vis is not None:
                vis_aux_gt = vis_gt
                if aux_vis.shape[-2:] != vis_gt.shape[-2:]:
                    vis_aux_gt = F.interpolate(vis_gt, size=aux_vis.shape[-2:], mode='bilinear', align_corners=False)
                if mw is not None and mw.shape[-2:] == aux_vis.shape[-2:]:
                    # Motion-weighted L1: emphasize moving regions.
                    loss_aux_vis = self._weighted_l1(aux_vis, vis_aux_gt, mw)
                else:
                    loss_aux_vis = self.l1(aux_vis, vis_aux_gt)
            if aux_ir is not None:
                ir_aux_gt = ir_gt
                if aux_ir.shape[-2:] != ir_gt.shape[-2:]:
                    ir_aux_gt = F.interpolate(ir_gt, size=aux_ir.shape[-2:], mode='bilinear', align_corners=False)
                if mw is not None and mw.shape[-2:] == aux_ir.shape[-2:]:
                    loss_aux_ir = self._weighted_l1(aux_ir, ir_aux_gt, mw)
                else:
                    loss_aux_ir = self.l1(aux_ir, ir_aux_gt)

        total = total + self.lambda_aux_vis * loss_aux_vis + self.lambda_aux_ir * loss_aux_ir

        # ==========================================
        # 3. 时间一致性损失 (Temporal Consistency)
        # ==========================================
        # 同一组锚点下渲染 tau_k 与 tau_{k+1}（两者都对应真实 GT 帧），要求
        # 输出的帧间差分与目标的帧间差分一致：
        #   静止区域 目标差分≈0 -> 输出被强制不闪
        #   运动区域 允许与真值等量的位移 -> 不会被压糊
        # 这是 loss_grad（空间 Sobel）在时间维上的对应物。
        loss_tc = fused.new_tensor(0.0)
        if self.lambda_tc > 0 and fused2 is not None:
            f2_y = kornia.color.rgb_to_ycbcr(fused2)[:, 0:1, :, :]
            v2_y = kornia.color.rgb_to_ycbcr(vis_gt2)[:, 0:1, :, :]
            t2_int = torch.max(v2_y, ir_gt2[:, 0:1, :, :])
            loss_tc = self.l1(f2_y - fused_y, t2_int - target_int)
        total = total + self.lambda_tc * loss_tc

        loss_aow = fused.new_tensor(0.0)
        if aow_loss is not None:
            loss_aow = aow_loss
        total = total + self.lambda_aow * loss_aow

        loss_cov = fused.new_tensor(0.0)
        if cov_loss is not None:
            loss_cov = cov_loss
        total = total + self.lambda_cov * loss_cov

        loss_flow = fused.new_tensor(0.0)
        if flow_loss is not None:
            loss_flow = flow_loss
        total = total + self.lambda_flow * loss_flow

        # ---- Anti-ghosting: hard-example mining on smeared pixels ----
        # Non-zero only where the output is currently closer to the naive
        # double exposure than to the ground truth -- exactly the pixels the
        # ghost% diagnostic counts. Everywhere else the relu is 0, so the term
        # adds neither loss nor gradient.
        loss_anti = fused.new_tensor(0.0)
        if self.lambda_anti > 0 and blend_ref is not None:
            e_gt = (fused - vis_gt).abs().mean(dim=1, keepdim=True)
            e_bl = (fused - blend_ref).abs().mean(dim=1, keepdim=True)
            with torch.no_grad():
                w = (vis_gt - blend_ref).abs().mean(dim=1, keepdim=True)
                w = w / (w.mean() + 1e-6)
            loss_anti = (torch.relu(e_gt - e_bl) * w).mean()
        total = total + self.lambda_anti * loss_anti

        # ---- Motion-weighted gradient loss ----
        # Same idea as loss_grad but weighted by how much a pixel moves: static
        # pixels already reproduce detail well, so the unweighted term spends
        # almost all of its gradient budget where it is not needed.
        loss_wgrad = fused.new_tensor(0.0)
        if self.lambda_wgrad > 0 and blend_ref is not None:
            with torch.no_grad():
                mo = (vis_gt - blend_ref).abs().mean(dim=1, keepdim=True)
                mo = mo / (mo.mean() + 1e-6)
                gw = 1.0 + 2.0 * mo.clamp(0.0, 4.0)
            loss_wgrad = ((_grad_map(fused) - _grad_map(vis_gt)).abs()
                          * gw[..., :-1, :-1]).mean()
        total = total + self.lambda_wgrad * loss_wgrad

        # ---- Endpoint selection: commit to one warp, never average ----
        # In motion regions the two warped endpoints disagree, and an L1/PSNR
        # objective is minimised by their AVERAGE -- which is precisely the
        # semi-transparent double exposure the user reports. The target frame is
        # available here, so we can say, per pixel, WHICH endpoint is correct.
        #
        # Both candidates are evaluated in the SAME space as the training target
        # (luma, max-Y fused): c = max(Y(warp(V)), warp(I)). The first version
        # selected between raw visible warps and thereby fought the fusion
        # objective -- it "won" 4 dB of ->gt and lost 4.65 dB of ->tgt by simply
        # throwing the infrared channel away. Fusing before choosing makes the
        # loss unable to win that way.
        #
        # Endpoint selection, gain-weighted (v3)
        # Measured on top-20% motion pixels (probe_select_coverage.py):
        #   e_avg (always average) 0.0999   <- what L1 converges to
        #   e_out (current model)  0.1066
        #   e_wta (always pick)    0.0656
        # 74% of motion pixels have one endpoint within 0.08 of the target,
        # 96% within 0.30 -- so "pick the right side" is worth ~34% of the
        # motion error, and every L1/PSNR objective is blind to it: the average
        # of two near-correct-but-disjoint warps IS the minimum of |x - target|
        # whenever the target sits between them, and that average is exactly
        # the semi-transparent double exposure the user reports.
        #
        # v1/v2 gated this with exp(-best/0.06), which measured out to only
        # ~37% weight even at best=0.04 -- the supervision was effectively off
        # in the hard pixels (that is why the gain was noise-level). A sweep
        # showed the gate should be wide, so v3 drops the threshold entirely
        # and weights by how much the average actually loses to the pick:
        #   gain = relu(|avg - T| - |pick - T|)
        # i.e. supervise exactly where averaging is the wrong answer.
        loss_sel = fused.new_tensor(0.0)
        if self.lambda_sel > 0 and warp_pair is not None:
            c0, c1 = warp_pair          # [B,1,H,W] luma, max-Y fused
            with torch.no_grad():
                d0 = (c0 - target_int).abs()
                d1 = (c1 - target_int).abs()
                sel_y = torch.where(d0 <= d1, c0, c1).detach()
                e_pick = torch.minimum(d0, d1)
                e_avg = (0.5 * (c0 + c1) - target_int).abs()
                gain = torch.relu(e_avg - e_pick)
                wgt = (gain / (gain.mean() + 1e-6)).clamp(0.0, 4.0)
            loss_sel = ((fused_y - sel_y).abs() * wgt).mean()
        total = total + self.lambda_sel * loss_sel

        # ---- Privileged flow-residual supervision ----
        # Computed inside the model (it needs the cached flow pair and the
        # oracle middle-frame flow), handed in pre-computed. Exact target, so
        # this is a regression rather than a photometric hint.
        loss_fres = fused.new_tensor(0.0)
        # ---- Layer-assignment mask (privileged distillation) ----
        # Measured: a perfect layer map takes ghost 45.9% -> 29.7% and
        # sharp_mot 0.720 -> 0.941, and deciding on only the 8% most decidable
        # pixels still gives 31.2%. So the map is the real lever, and it does
        # not have to be complete.
        #   e0/e1 = |endpoint candidate - target| ; conf = |e0 - e1|
        #   label = (e0 <= e1) ; BCE where conf > tau, ignore elsewhere
        # Ignoring is essential: where the two layers are photometrically
        # identical the label is arbitrary, and forcing it is what collapses
        # such heads back to 0.5 (= the average = the ghost).
        loss_mask = fused.new_tensor(0.0)
        loss_bin = fused.new_tensor(0.0)
        loss_tvm = fused.new_tensor(0.0)
        if self.lambda_mask > 0 and warp_pair is not None and mask_map is not None:
            c0, c1 = warp_pair
            with torch.no_grad():
                e0 = (c0 - target_int).abs()
                e1 = (c1 - target_int).abs()
                conf = (e0 - e1).abs()
                lab = (e0 <= e1).to(mask_map.dtype)
                wsel = (conf > self.mask_tau).to(mask_map.dtype)
            mm = mask_map.clamp(1e-4, 1.0 - 1e-4)
            bce = -(lab * mm.log() + (1.0 - lab) * (1.0 - mm).log())
            loss_mask = (bce * wsel).sum() / (wsel.sum() + 1e-6)
            loss_bin = (mm * (1.0 - mm)).mean()
            loss_tvm = ((mm[..., :, 1:] - mm[..., :, :-1]).abs().mean()
                        + (mm[..., 1:, :] - mm[..., :-1, :]).abs().mean())
        total = (total + self.lambda_mask * loss_mask
                 + self.lambda_bin * loss_bin + self.lambda_tvm * loss_tvm)

        if self.lambda_fres > 0 and fres_loss is not None:
            loss_fres = fres_loss
        total = total + self.lambda_fres * loss_fres

        # ---- Endpoint alpha-router supervision ----
        # Closed-form optimal per-pixel blend between the two fused endpoint
        # candidates. Unlike "pick the closer endpoint" this target is smooth
        # and defined everywhere, and unlike the L1 on the output it is not
        # minimised by averaging: where one endpoint is clearly right a*->0/1,
        # where the target genuinely sits between both a* stays mid and the
        # average is the correct answer rather than a ghost.
        loss_ar = fused.new_tensor(0.0)
        if self.lambda_ar > 0 and ar_pair is not None:
            alpha, c0, c1 = ar_pair
            with torch.no_grad():
                dc = c1 - c0
                a_star = (((target_int - c0) * dc) / (dc * dc + 1e-4)).clamp(0.0, 1.0)
                w_ar = torch.relu(dc.abs() - 0.02)
                w_ar = (w_ar / (w_ar.mean() + 1e-6)).clamp(0.0, 4.0)
            if alpha.shape[-2:] != a_star.shape[-2:]:
                alpha = F_interp(alpha, a_star.shape[-2:])
            loss_ar = ((alpha - a_star).abs() * w_ar).mean()
        total = total + self.lambda_ar * loss_ar

        total = total + self.lambda_edge * loss_edge

        # ---- Temporal stability of the fusion output ----
        # Two renders of one anchor pair sit one frame apart, so the scene's own
        # motion cancels exactly when compared as residuals; no flow is needed
        # and a wrong flow cannot leak in. See temporal_stability.py.
        loss_tsr = fused.new_tensor(0.0)
        loss_sharp = fused.new_tensor(0.0)
        if tsr_pair is not None and self.tsr.enabled:
            tsr_total, tsr_parts = self.tsr(
                tsr_pair['frame_a'], tsr_pair['frame_b'],
                tsr_pair['target_a'], tsr_pair['target_b'],
                gate=tsr_pair.get('gate'), weights=tsr_pair.get('weights'))
            total = total + tsr_total
            loss_tsr = tsr_parts['loss_tsr']
            loss_sharp = tsr_parts['loss_sharp']

        return total, {
            'loss_int': loss_int.item(),
            'loss_lap': loss_lap.item(),
            'loss_grid': loss_grid.detach().item(),
            'loss_census': loss_census.detach().item(),
            'loss_ghost': loss_ghost.detach().item(),
            'loss_color': loss_color.item(),
            'loss_grad': loss_grad.item(),
            'loss_ssim': loss_ssim.detach().item(),
            'loss_temporal': temporal_loss.detach().item(),
            'loss_tc': loss_tc.detach().item(),
            'loss_tsr': loss_tsr.detach().item(),
            'loss_sharp': loss_sharp.detach().item(),
            'loss_aux_vis': loss_aux_vis.detach().item(),
            'loss_aux_ir': loss_aux_ir.detach().item(),
            'loss_aow': loss_aow.detach().item(),
            'loss_cov': loss_cov.detach().item(),
            'loss_flow': loss_flow.detach().item(),
            'loss_anti': loss_anti.detach().item(),
            'loss_wgrad': loss_wgrad.detach().item(),
            'loss_sel': loss_sel.detach().item(),
            'loss_fres': loss_fres.detach().item(),
            'loss_ar': loss_ar.detach().item(),
            'loss_mask': loss_mask.detach().item(),
            'loss_edge': loss_edge.detach().item(),
            'loss_total': total.item(),
        }


def _grad_map(x):
    """Spatial gradient magnitude, [B,3,H-1,W-1].

    gy is [B,3,H-1,W] and gx is [B,3,H,W-1]; each is cropped on its own
    full-size axis so both end up [B,3,H-1,W-1].
    """
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


def _resize_like(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)


@torch.no_grad()
def _psnr(pred, target):
    mse = F.mse_loss(pred, target, reduction='none').flatten(1).mean(dim=1).clamp_min(1e-10)
    return (-10.0 * torch.log10(mse)).mean().item()


@torch.no_grad()
def collapse_diagnostics(fused, vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, tau):
    """Metrics that reveal endpoint-copying or naive averaging behavior."""
    vis_0 = _resize_like(vis_0, fused)
    ir_0 = _resize_like(ir_0, fused)
    vis_N = _resize_like(vis_N, fused)
    ir_N = _resize_like(ir_N, fused)
    vis_avg = 0.5 * (vis_0 + vis_N)
    ir_avg = 0.5 * (ir_0 + ir_N)
    fusion_avg = 0.5 * (vis_gt + ir_gt)

    l1_vis0 = F.l1_loss(fused, vis_0).item()
    l1_visN = F.l1_loss(fused, vis_N).item()
    l1_ir0 = F.l1_loss(fused, ir_0).item()
    l1_irN = F.l1_loss(fused, ir_N).item()
    l1_vis0_sample = (fused - vis_0).abs().flatten(1).mean(dim=1)
    l1_visN_sample = (fused - vis_N).abs().flatten(1).mean(dim=1)
    l1_ir0_sample = (fused - ir_0).abs().flatten(1).mean(dim=1)
    l1_irN_sample = (fused - ir_N).abs().flatten(1).mean(dim=1)

    return {
        'diag/l1_to_vis0': l1_vis0,
        'diag/l1_to_visN': l1_visN,
        'diag/l1_to_ir0': l1_ir0,
        'diag/l1_to_irN': l1_irN,
        'diag/l1_to_nearest_endpoint': torch.stack([
            l1_vis0_sample, l1_visN_sample, l1_ir0_sample, l1_irN_sample
        ], dim=1).min(dim=1).values.mean().item(),
        'diag/l1_to_vis_endpoint_avg': F.l1_loss(fused, vis_avg).item(),
        'diag/l1_to_ir_endpoint_avg': F.l1_loss(fused, ir_avg).item(),
        'diag/l1_to_fusion_gt_avg': F.l1_loss(fused, fusion_avg).item(),
        'diag/l1_to_vis_gt': F.l1_loss(fused, vis_gt).item(),
        'diag/l1_to_ir_gt': F.l1_loss(fused, ir_gt).item(),
        'diag/psnr_to_vis_gt': _psnr(fused, vis_gt),
        'diag/psnr_to_fusion_gt_avg': _psnr(fused, fusion_avg),
        'diag/tau_mean': tau.mean().item(),
        'diag/tau_mid_frac': ((tau > 0.375) & (tau < 0.625)).float().mean().item(),
    }


@torch.no_grad()
def flow_heatmap(flow):
    """Convert optical flow [B,2,H,W] to an RGB heatmap [B,3,H,W] in [0,1].

    Hue encodes direction (angle), brightness encodes speed (magnitude),
    normalized across the batch for consistent contrast.
    """
    B, _, H, W = flow.shape
    mag = flow.norm(dim=1, keepdim=True)                       # [B,1,H,W]
    if mag.max() < 1e-6:
        return torch.zeros(B, 3, H, W, device=flow.device)
    norm = mag / (mag.max() + 1e-6)                            # [B,1,H,W] in [0,1]

    ang = torch.atan2(flow[:, 1:2], flow[:, 0:1])              # [B,1,H,W] in [-pi,pi]
    hue = (ang + math.pi) / (2 * math.pi)                      # [0,1]
    # HSV -> RGB: saturation=0.9, value=0.4 + 0.6*norm (slow=dark, fast=bright)
    h = hue * 6.0
    i = h.floor().long()
    f = h - i.float()
    s = torch.full_like(hue, 0.9)
    v = 0.4 + 0.6 * norm
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    i_mod = i % 6
    r = torch.where(i_mod == 0, v, torch.where(i_mod == 1, q, torch.where(i_mod == 2, p,
        torch.where(i_mod == 3, p, torch.where(i_mod == 4, t, v)))))
    g = torch.where(i_mod == 0, t, torch.where(i_mod == 1, v, torch.where(i_mod == 2, v,
        torch.where(i_mod == 3, q, torch.where(i_mod == 4, p, p)))))
    b = torch.where(i_mod == 0, p, torch.where(i_mod == 1, p, torch.where(i_mod == 2, t,
        torch.where(i_mod == 3, v, torch.where(i_mod == 4, v, q)))))
    return torch.cat([r, g, b], dim=1).clamp(0, 1)


@torch.no_grad()
def motion_overlay(img, flow, top_frac=0.05, color=(1.0, 0.1, 0.1)):
    """Overlay a red mask on the top-`top_frac` fastest-moving pixels.

    Args:
        img: Image tensor [B,3,H,W] in [0,1].
        flow: Optical flow [B,2,H,W].
        top_frac: Fraction of pixels considered "fastest" (0-1).
        color: RGB tint for the overlay.
    Returns:
        [B,3,H,W] in [0,1] with the motion region highlighted in `color`.
    """
    B, _, H, W = img.shape
    mag = flow.norm(dim=1, keepdim=True)                       # [B,1,H,W]
    overlay = img.clone()
    thr = mag.flatten(1).quantile(1.0 - top_frac, dim=1).view(B, 1, 1, 1)  # per-sample threshold
    mask = (mag > thr) & (mag > 1e-3)
    tint = torch.tensor(color, device=img.device).view(1, 3, 1, 1)
    overlay = torch.where(mask, 0.5 * overlay + 0.5 * tint, overlay)
    return overlay


def make_data_loader(config, tag='train'):
    """Create data loader from config."""
    dataset = datasets.make(config[f'{tag}_dataset'])
    sampler = None
    shuffle = (tag == 'train')
    if dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False
    loader = DataLoader(
        dataset,
        batch_size=config.get('batch_size', 4),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.get('num_workers', 4),
        pin_memory=True,
        drop_last=(tag == 'train'),
        persistent_workers=config.get('num_workers', 4) > 0,
    )
    return loader


def make_model(config):
    """Create model from config."""
    _mc = config['model'].setdefault('args', {})
    if config.get('res_sign_negative'):
        _mc['res_sign_negative'] = True
    model = models.make(config['model'])
    # Top-level flag so the model dict stays exactly as upstream expects.
    if config.get('res_parabola') and hasattr(model, 'flow_residual_head'):
        model.flow_residual_head.parabolic = True
        print('  residual flow: parabolic parameterisation '
              'res = tau*(1-tau)*q')
    return model


def train_epoch(model, loader, optimizer, criterion, device, epoch, global_step, scaler=None):
    """Train one epoch."""
    model.train()
    if hasattr(loader, 'sampler') and hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)
    loss_avg = Averager()
    loss_ema = None
    ema_decay = 0.99
    loss_components = {
        'loss_int': Averager(),
        'loss_color': Averager(),
        'loss_grad': Averager(),
        'loss_temporal': Averager(),
        'loss_tc': Averager(),
        'loss_aux_vis': Averager(),
        'loss_aux_ir': Averager(),
        'loss_aow': Averager(),
        'loss_edge': Averager(),
        'loss_cov': Averager(),
        'loss_flow': Averager(),
        'loss_anti': Averager(),
        'loss_wgrad': Averager(),
        'loss_sel': Averager(),
        'loss_fres': Averager(),
        'loss_tsr': Averager(),
        'loss_sharp': Averager(),
        'loss_grid': Averager(),
    }

    use_amp = scaler is not None

    pbar = tqdm(loader, desc=f'Epoch {epoch}', leave=False, disable=not is_main_process())
    for batch in pbar:
        vis_0 = batch['vis_anchor0'].to(device, non_blocking=True)
        ir_0 = batch['ir_anchor0'].to(device, non_blocking=True)
        vis_N = batch['vis_anchor1'].to(device, non_blocking=True)
        ir_N = batch['ir_anchor1'].to(device, non_blocking=True)
        vis_gt = batch['vis_gt'].to(device, non_blocking=True)
        ir_gt = batch['ir_gt'].to(device, non_blocking=True)
        tau = batch['tau'].to(device, non_blocking=True)
        scale = batch['scale'].to(device, non_blocking=True)
        tau2 = batch['tau2'].to(device, non_blocking=True) if 'tau2' in batch else None
        vis_gt2 = batch['vis_gt2'].to(device, non_blocking=True) if 'vis_gt2' in batch else None
        ir_gt2 = batch['ir_gt2'].to(device, non_blocking=True) if 'ir_gt2' in batch else None
        vis_gt3 = batch['vis_gt3'].to(device, non_blocking=True) if 'vis_gt3' in batch else None
        ir_gt3 = batch['ir_gt3'].to(device, non_blocking=True) if 'ir_gt3' in batch else None
        tau3 = batch['tau3'].to(device, non_blocking=True) if 'tau3' in batch else None

        # Forward with AMP (pass full tau tensor for per-sample temporal blending)
        raw_model = model.module if dist.is_initialized() else model
        # When the flow is measured on the FUSED endpoints, every flow target
        # must live in the same domain: the visible GT would describe a
        # displacement between two different images.
        _gt_flow = (fusion_target(vis_gt, ir_gt)
                    if getattr(raw_model, 'flow_on_fused', False) else vis_gt)
        # Arm the residual-flow cache for exactly this (first) forward pass.
        if ((criterion.lambda_flow > 0 or criterion.lambda_fres > 0)
                and hasattr(raw_model, 'arm_flow_selfsup')):
            raw_model.arm_flow_selfsup()
        # Arm the endpoint-warp cache for exactly this (first) forward pass.
        if (criterion.lambda_sel > 0 or criterion.lambda_mask > 0) and hasattr(raw_model, 'arm_warp_pair'):
            raw_model.arm_warp_pair()
        with torch.amp.autocast('cuda', enabled=use_amp):
            fused = model(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau)
            temporal_loss = raw_model.get_temporal_regularization() if hasattr(raw_model, 'get_temporal_regularization') else None
            aux_outputs = raw_model.get_aux_outputs() if hasattr(raw_model, 'get_aux_outputs') else None
            aow_loss = raw_model.get_aow_regularization() if hasattr(raw_model, 'get_aow_regularization') else None
            # The two warped endpoints of the FIRST forward (tau2 would
            # overwrite the cache, and the flag is cleared on the first write).
            warp_pair = (raw_model.get_warp_pair()
                         if (criterion.lambda_sel > 0 or criterion.lambda_mask > 0)
                         and hasattr(raw_model, 'get_warp_pair') else None)
            mask_map = (raw_model.get_mask_map()
                        if criterion.lambda_mask > 0
                        and hasattr(raw_model, 'get_mask_map') else None)
            ar_pair = (raw_model.get_alpha_router()
                       if criterion.lambda_ar > 0
                       and hasattr(raw_model, 'get_alpha_router') else None)
            # Second render at the neighbouring tau. get_aux_outputs() returned
            # the dict object of the first pass, and the next forward rebinds
            # self._aux_outputs, so the reference above stays valid.
            if (criterion.lambda_tc > 0 or criterion.tsr.enabled) and tau2 is not None:
                fused2 = model(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau2)
            else:
                fused2 = None

            # Temporal-stability pair: the same anchor pair rendered at two
            # neighbouring taus, against the two matching fusion targets.
            tsr_pair = None
            if criterion.tsr.enabled and fused2 is not None and vis_gt2 is not None:
                tsr_pair = {
                    'frame_a': fused, 'frame_b': fused2,
                    'target_a': fusion_target(vis_gt, ir_gt),
                    'target_b': fusion_target(vis_gt2, ir_gt2),
                }
                if criterion.tsr.handover:
                    tsr_pair['gate'] = handover_gate(vis_gt, ir_gt,
                                                     vis_gt2, ir_gt2)

            # Opacity regularizer must be read AFTER the last forward pass,
            # because every forward() resets the accumulator.
            cov_loss = (raw_model.get_cov_regularization()
                        if hasattr(raw_model, 'get_cov_regularization') else None)

            # Residual-flow self-supervision. Must be read before the optional
            # tau2 forward below, which would overwrite the cache.
            flow_loss = (raw_model.compute_flow_selfsup(_gt_flow)
                         if criterion.lambda_flow > 0
                         and hasattr(raw_model, 'compute_flow_selfsup') else None)

            # Sub-pixel residual supervision.  RIFE estimates the flow between
            # the model output (before refinement) and the true middle frame;
            # the refiner is trained to predict exactly that field, so at
            # inference -- where no GT exists -- it has something concrete to
            # imitate.  No SpyNet anywhere in this path.
            #
            # The target is the flow at t=0.5, not t=1.0: measured, RIFE at the
            # endpoint gives -3.6 dB while at the midpoint it gives +0.65, i.e.
            # the endpoint is outside the range the network was trained for.
            res_loss = None
            if (criterion.lambda_res > 0
                    and getattr(raw_model, 'residual_refine', False)
                    and getattr(raw_model, '_pre_refine', None) is not None):
                with torch.no_grad():
                    pre = raw_model._pre_refine.detach().float()
                    py = (0.299 * pre[:, 0:1] + 0.587 * pre[:, 1:2]
                          + 0.114 * pre[:, 2:3])
                    vy = (0.299 * vis_gt[:, 0:1] + 0.587 * vis_gt[:, 1:2]
                          + 0.114 * vis_gt[:, 2:3])
                    gy = torch.maximum(vy, ir_gt[:, 0:1])
                    p3 = py.repeat(1, 3, 1, 1).clamp(0, 1)
                    g3 = gy.repeat(1, 3, 1, 1).clamp(0, 1)
                    t05 = torch.full((p3.shape[0],), 0.5, device=p3.device,
                                     dtype=p3.dtype)
                    f01, _ = raw_model.rife(p3, g3, t05)
                tgt = f01.detach().float()
                pred = raw_model._res_pred.float()
                if pred.shape[-2:] != tgt.shape[-2:]:
                    tgt = F.interpolate(tgt, size=pred.shape[-2:],
                                        mode='bilinear', align_corners=False)
                # smooth L1: the target has a genuine tail (0.6% of pixels
                # beyond 8 px) and a plain L1 lets those few pixels set the
                # gradient for everything else
                # The forward-backward confidence weights that target.  Where
                # the cycle cannot be closed, the mismatch between the output
                # and its target is an occlusion, not a displacement error;
                # teaching the head to shift pixels there would inject noise
                # into the only geometry in the model that has a real label.
                wmap = getattr(raw_model, '_fb_conf', None)
                if getattr(raw_model, 'hyperbolic_refine', False):
                    # Geodesic regression: the target is pushed into the ball
                    # first (a soft projection, so a 30 px outlier lands near
                    # the boundary instead of dragging the field), and the
                    # distance is measured in the hyperbolic metric, whose
                    # conformal factor amplifies the deviation as the
                    # displacement grows.
                    from models.hyperbolic_refine import hyp_loss
                    raw = getattr(raw_model, '_res_raw', None)
                    praw = pred if raw is None else raw.float()
                    if praw.shape[-2:] != tgt.shape[-2:]:
                        praw = F.interpolate(praw, size=tgt.shape[-2:],
                                             mode='bilinear', align_corners=False)
                    wg = getattr(raw_model, '_fb_gate', None)
                    wg = None if wg is None else wg.detach().float()
                    res_loss = hyp_loss(
                        praw, tgt, wg,
                        s=float(getattr(raw_model, 'hyp_radius', 2.0)),
                        delta=1.0)
                elif wmap is None:
                    res_loss = F.smooth_l1_loss(pred, tgt, beta=0.5)
                else:
                    # The head is faded out where the cycle is clean, so its
                    # target is only meaningful where the gate is open; training
                    # it elsewhere would teach a displacement nobody applies.
                    w = getattr(raw_model, '_fb_gate', None)
                    w = (wmap if w is None else w).detach().float()
                    if w.shape[-2:] != pred.shape[-2:]:
                        w = F.interpolate(w, size=pred.shape[-2:],
                                          mode='bilinear', align_corners=False)
                    if w.shape[1] == 1 and pred.shape[1] > 1:
                        w = w.expand(-1, pred.shape[1], -1, -1)
                    w = w.clamp(min=0.02)
                    l1 = F.smooth_l1_loss(pred, tgt, beta=0.5, reduction='none')
                    res_loss = (l1 * w).sum() / w.sum().clamp(min=1e-6)
                coarse = getattr(raw_model, '_res_coarse', None)
                if coarse is not None:
                    # the coarse stage is charged on its own output, otherwise
                    # the fine stage can hide a coarse failure and the coarse
                    # weights never learn where the large displacement is
                    res_loss = res_loss + 0.5 * F.smooth_l1_loss(
                        coarse.float(), tgt, beta=0.5)
                # res_loss now owns the graph it needs; holding the module
                # attributes would keep a second copy alive until the next
                # forward overwrites them.
                raw_model._pre_refine = None
                raw_model._res_pred = None
                raw_model._res_raw = None
                raw_model._res_coarse = None
                # The refiner also caches the two candidates it fused.  Those
                # are the same graph as _res_raw, so dropping only the model
                # attribute would keep a full graph alive between steps -- the
                # exact shape of the DDP stall we already hit at 10.9 / 11.26 GB.
                rn = getattr(raw_model, 'refine_net', None)
                if rn is not None:
                    for a in ('_p_raw', '_p_a', '_p_n'):
                        setattr(rn, a, None)
                raw_model._fb_conf = None
                raw_model._fb_gate = None
                if (global_step == 0 and is_main_process()):
                    _fb = getattr(raw_model, '_fb', None) or {}
                    print('  res-refine: |pred|=%.3fpx |target|=%.3fpx loss=%.5f'
                          '  fb: conf=%.3f occl_vis=%.3f route=%.3f'
                          % (float(pred.norm(dim=1).median()),
                             float(tgt.norm(dim=1).median()),
                             float(res_loss),
                             float(_fb['conf'].mean()) if 'conf' in _fb else -1.0,
                             float(_fb['occl_vis'].mean()) if 'occl_vis' in _fb else -1.0,
                             float(_fb['route'].mean()) if 'route' in _fb else -1.0))

            # Privileged flow supervision: run SpyNet A->mid and N->mid. Those
            # flows are ~30% better than the half-flow, so the residual head
            # gets an exact target instead of a photometric hint.
            flow_res_loss = None
            if (criterion.lambda_fres > 0
                    and hasattr(raw_model, 'compute_flow_res_sup')):
                _ep = (raw_model.get_ep_pair()
                       if getattr(raw_model, 'flow_on_fused', False) else None)
                if _ep is not None:
                    # privileged flow from each FUSED endpoint to the fused GT
                    with torch.no_grad():
                        fm0 = raw_model.spynet(_ep[0], _gt_flow)
                        fm1 = raw_model.spynet(_ep[1], _gt_flow)
                    flow_res_loss = raw_model.compute_flow_res_sup(
                        fm0, fm1, _gt_flow)
                else:
                    with torch.no_grad():
                        fm0 = raw_model.spynet(vis_0, vis_gt)
                        fm1 = raw_model.spynet(vis_N, vis_gt)
                    flow_res_loss = raw_model.compute_flow_res_sup(
                        fm0, fm1, vis_gt)
                if global_step == 0 and is_main_process() and flow_res_loss is not None:
                    st = raw_model.get_flow_res_stats()
                    print('  flow-res: |res|=%.2fpx |target|=%.2fpx loss=%.4f'
                          % (st.get('res_mag', 0.0), st.get('tgt_mag', 0.0),
                             float(flow_res_loss)))

            # ---- 渲染通路自检（首个 batch）----
            # gsplat 的 CUDA 扩展是按 GPU 架构编译的（本机仅 sm_86 / RTX 3090）。
            # 若在其它架构（如 sm_75 的 2080 Ti）上运行，kernel 会以
            # "no kernel image is available" 失败，而绑定层不检查 CUDA 错误，
            # 于是渲染输出退化为常量背景、梯度链断裂——训练看起来在跑，
            # 实际只有 aux 分支在学，输出就是输入的平滑平均（alpha blending）。
            if is_main_process() and not getattr(train_epoch, '_render_checked', False):
                train_epoch._render_checked = True
                stats = getattr(raw_model, '_debug_stats', {}) or {}
                radii_max = stats.get('radii_max', None)
                cap = torch.cuda.get_device_capability(device)
                if radii_max is not None and radii_max <= 0:
                    raise RuntimeError(
                        f'高斯渲染通路未生效（radii_max=0）。当前 GPU: '
                        f'{torch.cuda.get_device_name(device)} (sm_{cap[0]}{cap[1]})。'
                        f'请确认 gsplat 扩展已针对该架构编译'
                        f'（TORCH_CUDA_ARCH_LIST="{cap[0]}.{cap[1]}" 重新构建），'
                        f'否则高斯渲染输出恒为常量、梯度为 0。')
                if is_main_process():
                    log(f'Render check OK: device={torch.cuda.get_device_name(device)} '
                        f'sm_{cap[0]}{cap[1]} radii_max={radii_max} '
                        f'coverage_low_frac={stats.get("coverage_low_frac", 0):.2%}')
            # Naive double exposure of the two visible anchors: the state a
            # ghosted output collapses toward.
            blend_ref = 0.5 * (vis_0 + vis_N)
            # The double exposure in the target's own space: T = max(Y_vis, Y_ir),
            # so the no-interpolation version of T is max over the average pairs.
            ghost_ref = None
            if criterion.lambda_ghost > 0:
                with torch.no_grad():
                    vm = 0.5 * (vis_0 + vis_N)
                    im = 0.5 * (ir_0 + ir_N)
                    if vm.shape[-2:] != fused.shape[-2:]:
                        vm = F.interpolate(vm, size=fused.shape[-2:],
                                           mode='bilinear', align_corners=False)
                        im = F.interpolate(im, size=fused.shape[-2:],
                                           mode='bilinear', align_corners=False)
                    ghost_ref = torch.maximum(
                        kornia.color.rgb_to_ycbcr(vm)[:, 0:1],
                        kornia.color.rgb_to_ycbcr(im)[:, 0:1]).clamp(0.0, 1.0)
            loss, loss_dict = criterion(fused, vis_gt, ir_gt,
                                       temporal_loss=temporal_loss,
                                       aux_outputs=aux_outputs,
                                       aow_loss=aow_loss,
                                       cov_loss=cov_loss,
                                       flow_loss=flow_loss,
                                       fused2=fused2, vis_gt2=vis_gt2, ir_gt2=ir_gt2,
                                       warp_pair=warp_pair,
                                       fres_loss=flow_res_loss,
                                       ar_pair=ar_pair,
                                       mask_map=mask_map,
                                       blend_ref=blend_ref,
                                       ghost_ref=ghost_ref,
                                       tsr_pair=tsr_pair)

            # Sub-pixel refinement is its own objective, added outside the
            # criterion so the existing loss bookkeeping is untouched.
            if res_loss is not None:
                loss = loss + criterion.lambda_res * res_loss
                loss_dict['res'] = float(res_loss.detach())

            # ---- shared-support supervision -------------------------------
            # One anchor pair, three query times. At inference the whole 3-frame
            # clip is rendered from a single Gaussian set, so nothing can differ
            # between its frames except tau. Supervising only the centre frame
            # leaves the two side taus free, and the clip's coherence then rests
            # on the arrangement rather than on the weights. Both side taus ride
            # in one forward, so this costs two forward-equivalents.
            if vis_gt3 is not None and criterion.lambda_side > 0:
                vb = torch.cat([vis_0, vis_0], dim=0)
                ib = torch.cat([ir_0, ir_0], dim=0)
                fused_s = model(vb, ib, vb, ib,
                                scale=torch.cat([scale, scale], dim=0),
                                tau=torch.cat([tau3, tau2], dim=0))
                fused_s = fused_s[0] if isinstance(fused_s, tuple) else fused_s
                vg_s = torch.cat([vis_gt3, vis_gt2], dim=0)
                ig_s = torch.cat([ir_gt3, ir_gt2], dim=0)
                fs_ycc = kornia.color.rgb_to_ycbcr(fused_s)
                vg_ycc = kornia.color.rgb_to_ycbcr(vg_s)
                tgt_s = torch.max(vg_ycc[:, 0:1], ig_s[:, 0:1])
                side = (criterion.lambda_int * criterion.l1(fs_ycc[:, 0:1], tgt_s)
                        + criterion.lambda_color * criterion.l1(fs_ycc[:, 1:], vg_ycc[:, 1:]))
                if criterion.lambda_ssim > 0:
                    tgt_rgb_s = kornia.color.ycbcr_to_rgb(
                        torch.cat([tgt_s, vg_ycc[:, 1:]], dim=1)).clamp(0.0, 1.0)
                    side = side + criterion.lambda_ssim * criterion.ssim_loss(
                        fused_s.clamp(0.0, 1.0), tgt_rgb_s)
                loss = loss + criterion.lambda_side * side
                if global_step == 0 and is_main_process() and tsr_pair is not None:
                    print('  tsr: residual=%.5f sharp=%.5f  w=%s/%s total=%.4f'
                          % (criterion.tsr(frame_a=tsr_pair['frame_a'],
                                           frame_b=tsr_pair['frame_b'],
                                           target_a=tsr_pair['target_a'],
                                           target_b=tsr_pair['target_b'],
                                           gate=tsr_pair.get('gate'))[1]['loss_tsr'],
                             criterion.tsr(frame_a=tsr_pair['frame_a'],
                                           frame_b=tsr_pair['frame_b'],
                                           target_a=tsr_pair['target_a'],
                                           target_b=tsr_pair['target_b'],
                                           gate=tsr_pair.get('gate'))[1]['loss_sharp'],
                             criterion.tsr.w_residual, criterion.tsr.w_sharp,
                             float(loss)))
                if global_step == 0 and is_main_process():
                    print('  side-tau: taus=%s loss=%.4f'
                          % (torch.cat([tau3, tau2]).tolist(), float(side)))

        # Skip step if loss is NaN/Inf or spikes too far above EMA
        cur_loss = loss.item()
        if not math.isfinite(cur_loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        if loss_ema is not None and cur_loss > 10 * loss_ema + 0.1:
            optimizer.zero_grad(set_to_none=True)
            continue

        # Backward with gradient scaling + clipping
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        loss_avg.add(loss.item())
        loss_ema = loss.item() if loss_ema is None else ema_decay * loss_ema + (1 - ema_decay) * loss.item()
        for k in loss_components:
            loss_components[k].add(loss_dict[k])
    
        # wandb per-step logging
        global_step += 1
        _ms = int(os.environ.get('MAX_STEPS', '0') or 0)
        if _ms and global_step >= _ms:
            print('  [MAX_STEPS] reached %d, stopping' % _ms)
            break
        if global_step % 50 == 0 and is_main_process():
            log_dict = {
                'train/loss_total': loss_dict['loss_total'],
                'train/loss_int': loss_dict['loss_int'],
                'train/loss_color': loss_dict['loss_color'],
                'train/loss_grad': loss_dict['loss_grad'],
                'train/loss_temporal': loss_dict['loss_temporal'],
                'train/loss_aux_vis': loss_dict['loss_aux_vis'],
                'train/loss_aux_ir': loss_dict['loss_aux_ir'],
                'train/loss_aow': loss_dict['loss_aow'],
                'train/loss_cov': loss_dict['loss_cov'],
                'train/loss_flow': loss_dict['loss_flow'],
                'train/loss_anti': loss_dict['loss_anti'],
                'train/loss_wgrad': loss_dict['loss_wgrad'],
                'train/loss_edge': loss_dict['loss_edge'],
                'train/lr': optimizer.param_groups[0]['lr'],
            }
            log_dict.update(collapse_diagnostics(fused.detach(), vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, tau))
            # Log Gaussian health metrics
            if hasattr(raw_model, '_debug_stats'):
                for k, v in raw_model._debug_stats.items():
                    prefix = 'temporal' if k.startswith('temporal_') else 'gaussian'
                    metric_name = k[len('temporal_'):] if k.startswith('temporal_') else k
                    log_dict[f'{prefix}/{metric_name}'] = v
            wandb.log(log_dict, step=global_step)

        pbar.set_postfix(
            total=f'{loss_dict["loss_total"]:.4f}',
            int=f'{loss_dict["loss_int"]:.4f}',
            census=f'{loss_dict["loss_census"]:.4f}',
            ghost=f'{loss_dict["loss_ghost"]:.4f}',
            color=f'{loss_dict["loss_color"]:.4f}',
            grad=f'{loss_dict["loss_grad"]:.4f}',
            tc=f'{loss_dict["loss_tc"]:.4f}',
            tsr=f'{loss_dict["loss_tsr"]:.5f}',
            sharp=f'{loss_dict["loss_sharp"]:.5f}',
            temp=f'{loss_dict["loss_temporal"]:.4f}',
            aux_v=f'{loss_dict["loss_aux_vis"]:.4f}',
            aux_i=f'{loss_dict["loss_aux_ir"]:.4f}',
            aow=f'{loss_dict["loss_aow"]:.4f}',
            cov=f'{loss_dict["loss_cov"]:.4f}',
            flow=f'{loss_dict["loss_flow"]:.4f}',
            anti=f'{loss_dict["loss_anti"]:.4f}',
            wgrad=f'{loss_dict["loss_wgrad"]:.4f}',
        )

    # Epoch-level averages
    if is_main_process():
        epoch_metrics = {
            'epoch/train_loss': loss_avg.item(),
            'epoch/loss_int': loss_components['loss_int'].item(),
            'epoch/loss_color': loss_components['loss_color'].item(),
            'epoch/loss_grad': loss_components['loss_grad'].item(),
            'epoch/loss_temporal': loss_components['loss_temporal'].item(),
            'epoch/loss_aux_vis': loss_components['loss_aux_vis'].item(),
            'epoch/loss_aux_ir': loss_components['loss_aux_ir'].item(),
            'epoch/loss_aow': loss_components['loss_aow'].item(),
            'epoch/loss_cov': loss_components['loss_cov'].item(),
            'epoch/loss_flow': loss_components['loss_flow'].item(),
            'epoch/loss_anti': loss_components['loss_anti'].item(),
            'epoch/loss_wgrad': loss_components['loss_wgrad'].item(),
            'epoch/loss_edge': loss_components['loss_edge'].item(),
            'epoch/lr': optimizer.param_groups[0]['lr'],
        }
        wandb.log(epoch_metrics, step=global_step)

    return loss_avg.item(), global_step


@torch.no_grad()
def validate(model, loader, criterion, device, global_step, log_images=False):
    """Validation step with wandb logging."""
    model.eval()
    loss_avg = Averager()
    loss_components = {
        'loss_int': Averager(),
        'loss_color': Averager(),
        'loss_grad': Averager(),
        'loss_temporal': Averager(),
        'loss_tc': Averager(),
        'loss_aux_vis': Averager(),
        'loss_aux_ir': Averager(),
        'loss_aow': Averager(),
        'loss_edge': Averager(),
        'loss_cov': Averager(),
        'loss_flow': Averager(),
        'loss_anti': Averager(),
        'loss_wgrad': Averager(),
    }
    sample_logged = False
    diag_logged = False

    for batch in loader:
        vis_0 = batch['vis_anchor0'].to(device)
        ir_0 = batch['ir_anchor0'].to(device)
        vis_N = batch['vis_anchor1'].to(device)
        ir_N = batch['ir_anchor1'].to(device)
        vis_gt = batch['vis_gt'].to(device)
        ir_gt = batch['ir_gt'].to(device)
        tau = batch['tau'].to(device)

        if (criterion.lambda_sel > 0 or criterion.lambda_mask > 0) and hasattr(model, 'arm_warp_pair'):
            model.arm_warp_pair()
        fused = model(vis_0, ir_0, vis_N, ir_N, scale=(1.0, 1.0), tau=tau)
        warp_pair = (model.get_warp_pair()
                     if (criterion.lambda_sel > 0 or criterion.lambda_mask > 0)
                     and hasattr(model, 'get_warp_pair') else None)
        mask_map = (model.get_mask_map() if criterion.lambda_mask > 0
                    and hasattr(model, 'get_mask_map') else None)
        ar_pair = (model.get_alpha_router() if criterion.lambda_ar > 0
                   and hasattr(model, 'get_alpha_router') else None)
        temporal_loss = model.get_temporal_regularization() if hasattr(model, 'get_temporal_regularization') else None
        aux_outputs = model.get_aux_outputs() if hasattr(model, 'get_aux_outputs') else None
        aow_loss = model.get_aow_regularization() if hasattr(model, 'get_aow_regularization') else None
        if criterion.lambda_tc > 0 and 'tau2' in batch:
            fused2 = model(vis_0, ir_0, vis_N, ir_N, scale=(1.0, 1.0),
                           tau=batch['tau2'].to(device))
            vis_gt2 = batch['vis_gt2'].to(device)
            ir_gt2 = batch['ir_gt2'].to(device)
        else:
            fused2 = vis_gt2 = ir_gt2 = None
        loss, loss_dict = criterion(fused, vis_gt, ir_gt,
                       temporal_loss=temporal_loss,
                       aux_outputs=aux_outputs,
                       aow_loss=aow_loss,
                       fused2=fused2, vis_gt2=vis_gt2, ir_gt2=ir_gt2,
                       warp_pair=warp_pair,
                       ar_pair=ar_pair,
                       mask_map=mask_map)
        loss_avg.add(loss.item())
        for k in loss_components:
            loss_components[k].add(loss_dict[k])

        if not diag_logged:
            diag = collapse_diagnostics(fused, vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, tau)
            wandb.log({f'val/{k.split("/", 1)[1]}': v for k, v in diag.items()}, step=global_step)
            diag_logged = True

        # Log sample images (first batch only), including auxiliary reconstructions
        if log_images and not sample_logged:
            n = min(4, fused.shape[0])
            aux_vis = aux_outputs.get('vis_tau') if aux_outputs else None
            aux_ir = aux_outputs.get('ir_tau') if aux_outputs else None
            images = []
            for i in range(n):
                panels = [vis_gt[i], ir_gt[i], fused[i]]
                caption = 'vis_gt | ir_gt | fused'
                if aux_vis is not None:
                    panels += [aux_vis[i].clamp(0, 1), aux_ir[i].clamp(0, 1)]
                    caption += ' | aux_vis | aux_ir'
                images.append(wandb.Image(
                    torch.cat(panels, dim=2).clamp(0, 1).cpu(),
                    caption=f'{caption} (tau={tau[0]:.2f})'))
            wandb.log({'val/samples': images}, step=global_step)
            sample_logged = True

    val_loss = loss_avg.item()
    wandb.log({
        'val/loss': val_loss,
        'val/loss_int': loss_components['loss_int'].item(),
        'val/loss_color': loss_components['loss_color'].item(),
        'val/loss_grad': loss_components['loss_grad'].item(),
        'val/loss_temporal': loss_components['loss_temporal'].item(),
        'val/loss_aux_vis': loss_components['loss_aux_vis'].item(),
        'val/loss_aux_ir': loss_components['loss_aux_ir'].item(),
        'val/loss_aow': loss_components['loss_aow'].item(),
    }, step=global_step)
    return val_loss


def main():
    parser = argparse.ArgumentParser(description='Train GaussianFusion')
    parser.add_argument('--config', type=str, required=True, help='Config YAML file')
    parser.add_argument('--gpu', type=str, default='0', help='GPU id (single-GPU only)')
    parser.add_argument('--save_dir', type=str, default='./save/gaussian_fusion',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--init_weights', type=str, default=None,
                        help='Initialise model weights only (no optimizer state, '
                             'epoch counter restarts at 1). Use for fine-tuning '
                             'a new loss/head on top of an existing run.')
    parser.add_argument('--wandb_project', type=str, default='GaussianFusion',
                        help='wandb project name')
    parser.add_argument('--wandb_run', type=str, default=None, help='wandb run name')
    parser.add_argument('--wandb_offline', action='store_true', help='Run wandb offline')
    parser.add_argument('--batch_size', type=int, default=None,help='override batch size')
    parser.add_argument('--epochs', type=int, default=None, help='override number of epochs')
    args = parser.parse_args()

    # Distributed setup (auto-detected via torchrun env vars)
    local_rank = setup_distributed()

    # Single-GPU fallback: set CUDA_VISIBLE_DEVICES if not managed by scheduler/torchrun
    if not dist.is_initialized() and 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda', local_rank if dist.is_initialized() else 0)

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.epochs is not None:
        config['epochs'] = args.epochs
    # Create save directory (only rank 0)
    if is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        set_log_path(args.save_dir)
        log(f'Config: {args.config}')
        # wandb init (rank 0 only)
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run,
            config=config,
            dir=args.save_dir,
            mode='offline' if args.wandb_offline else 'online',
        )
    else:
        os.makedirs(args.save_dir, exist_ok=True)

    # Seed
    seed = config.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    # Data
    train_loader = make_data_loader(config, 'train')
    if is_main_process():
        log(f'Train dataset: {len(train_loader.dataset)} samples')

    # Model
    model = make_model(config).to(device)
    _fe = config.get('freeze_except')
    if _fe:
        _keep = list(_fe) if isinstance(_fe, (list, tuple)) else [_fe]
        _n_tr = _n_fr = 0
        for _nm, _p in model.named_parameters():
            if any(k in _nm for k in _keep):
                _p.requires_grad_(True)
                _n_tr += _p.numel()
            else:
                _p.requires_grad_(False)
                _n_fr += _p.numel()
        print('  freeze_except=%s -> trainable %.3fM / frozen %.2fM'
              % (_keep, _n_tr / 1e6, _n_fr / 1e6))
    if dist.is_initialized():
        # 这个模型在一次 forward 里会反复调用同一批模块（encoder 跑 16 次：多个 tau
        # 分支；multiscale offset 头跨层共享）。DDP 默认 reducer 每次使用都会把
        # 参数标记一次 ready -> "Expected to mark a variable ready only once"。
        # static_graph=True 是 PyTorch 1.12+ 为这种静态图提供的官方解法。
        # static_graph 假设每次迭代只有一次 forward。时序一致性损失要在
        # 同一迭代里渲染两个 tau（两次 forward + 一次 backward），会让它的
        # 图缓存错乱，表现为协方差字典 [730,3] 的 inplace 报错。
        # 用 DDP_STATIC_GRAPH=0 关掉；encoder 已拆分，普通 DDP 也够用。
        _static = os.environ.get('DDP_STATIC_GRAPH', '0') == '1'
        # broadcast_buffers 会在每次 forward 开头原地广播所有 buffer，
        # 而 gau_dict(730x3 先验字典)正是 buffer：两次 forward 会让版本号
        # 前进两次，第一次 forward 的 backward 就报 inplace 错误。
        # 这些 buffer 都是确定性构造（gau_dict 固定网格、background 惰性
        # 同法生成），且 EDSR 用 bn=False，无需广播。
        # The tri module (models/mm_tri.py) has parameters whose gradient
        # is exactly zero at step 0, and torch reports a zero gradient as an
        # UNUSED parameter -- which plain DDP treats as a programming error
        # and aborts on the second iteration.  Detection costs a few percent
        # and is the correct setting here; it is env-switched so the
        # baseline runs keep their old behaviour.
        _find_unused = os.environ.get('DDP_FIND_UNUSED', '0') == '1'
        model = DDP(model, device_ids=[local_rank], static_graph=_static,
                    find_unused_parameters=_find_unused,
                    broadcast_buffers=False)
        if is_main_process():
            log(f'DDP static_graph={_static}')
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        log(f'Model parameters: {n_params:,}')

    # Optimizer & Scheduler
    lr = config.get('lr', 1e-4)
    # Zero-initialised heads start at the identity/no-decision point, so they
    # must travel a long way in parameter space (logit ~3 for alpha 0.05).
    # Adam moves ~lr per step, which makes the backbone lr (2e-5, tuned for
    # fine-tuning) two orders of magnitude too small: run_ar_v1 measured
    # a_std=0.0748 against a target that wants 72% extremes. Give them their
    # own group instead of raising the lr for everything.
    # conv_opacity: 每高斯不透明度头（渲染期权重）——它决定'一个像素听哪个高斯'，
    # 是本项目唯一能绕开'光流/选边'两条死路直接治边界半透明的机制。
    # 'ifnet' starts from random weights (6.8M params) while everything else is
    # warm-started, so it needs to travel much further per step than lr=3e-5.
    HEAD_PREFIXES = ('ar_head', 'conv_opacity', 'conv_depth', 'mask_head',
                     'mask_refine', 'ifnet',
                     # The render heads produce the image itself once the
                     # output is anchored on the Gaussian render, and they
                     # have never been supervised for that.
                     'conv_color', 'res_head',
                     # the max-Y correction head and its zero gate
                     'maxcorr_head', 'ur_head', 'ur_gate',
                     # the three task modules (models/mm_tri.py): correction,
                     # generator and layer heads all get the head lr, their
                     # gates ride along so they can leave zero
                     'tri.', 'hint_proj', 'focus_gate',
                     # the search-based flow calibrator (models/flow_calib.py):
                     # a new module trained from a zero gate, so it gets head lr
                     'flow_calib_net',
                     # coarse-to-fine correction: the coarse stage is a cost
                     # volume searched from a near-zero gate, so it needs head lr
                     'cascade_net',
                     # sub-pixel refiner (models/residual_refine.py): new module
                     'refine_net')
    head_params, head_ids = [], set()
    for n, p in model.named_parameters():
        if any(n.startswith(pre) or n.startswith('module.' + pre)
               for pre in HEAD_PREFIXES):
            head_params.append(p)
            head_ids.add(id(p))
    base_params = [p for p in model.parameters()
                   if p.requires_grad and id(p) not in head_ids]
    head_lr = float(config.get('head_lr', lr))
    wd = config.get('weight_decay', 0)
    optimizer = Adam([
        {'params': base_params, 'lr': lr, 'weight_decay': wd},
        {'params': head_params, 'lr': head_lr, 'weight_decay': 0.0},
    ], lr=lr)
    if is_main_process():
        log(f'optimizer: {len(base_params)} base params @lr={lr:g}, '
            f'{len(head_params)} head params @lr={head_lr:g}')
    total_epochs = config.get('epochs', 100)
    warmup_epochs = config.get('warmup_epochs', 5)
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda ep: min(1.0, (ep + 1) / max(1, warmup_epochs)))
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=lr * 0.01)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                             milestones=[warmup_epochs])

    # Loss
    criterion = FusionLoss(
        lambda_int=config.get('lambda_int', config.get('lambda_l1', 1.0)),
        lambda_lap=config.get('lambda_lap', 0.0),
        lambda_color=config.get('lambda_color', 1.0),
        lambda_grad=config.get('lambda_grad', 5.0),
        lambda_temporal=config.get('lambda_temporal', 0.0),
        lambda_aux_vis=config.get('lambda_aux_vis', 0.0),
        lambda_aux_ir=config.get('lambda_aux_ir', 0.0),
        lambda_aow=config.get('lambda_aow', 0.0),
        lambda_edge=config.get('lambda_edge', 0.0),
        lambda_tc=config.get('lambda_tc', 0.0),
        lambda_cov=config.get('lambda_cov', 0.0),
        lambda_flow=config.get('lambda_flow', 0.0),
        edge_gamma=config.get('edge_gamma', 1.0),
        lambda_anti=config.get('lambda_anti', 0.0),
        lambda_wgrad=config.get('lambda_wgrad', 0.0),
        lambda_sel=config.get('lambda_sel', 0.0),
        lambda_fres=config.get('lambda_fres', 0.0),
        lambda_res=config.get('lambda_res', 0.0),
        lambda_ar=config.get('lambda_ar', 0.0),
        lambda_mask=config.get('lambda_mask', 0.0),
        mask_tau=config.get('mask_tau', 0.01),
        lambda_bin=config.get('lambda_bin', 0.0),
        lambda_tvm=config.get('lambda_tvm', 0.0),
        lambda_census=config.get('lambda_census', 0.0),
        lambda_ghost=config.get('lambda_ghost', 0.0),
        lambda_ssim=config.get('lambda_ssim', 0.0),
        lambda_side=config.get('lambda_side', 0.0),
        lambda_tsr=config.get('lambda_tsr', 0.0),
        lambda_sharp=config.get('lambda_sharp', 0.0),
        tsr_contrast=config.get('tsr_contrast', 1.0),
        tsr_handover=config.get('tsr_handover', True),
        chroma_reproject=config.get('chroma_reproject', False),
        lambda_grid=config.get('lambda_grid', 0.0),
    )
    if is_main_process():
        log('Loss weights: '
            f'lambda_int={criterion.lambda_int}, '
            f'lambda_color={criterion.lambda_color}, '
            f'lambda_grad={criterion.lambda_grad}, '
            f'lambda_ssim={criterion.lambda_ssim}, lambda_side={criterion.lambda_side}, '
            f'lambda_temporal={criterion.lambda_temporal}, '
            f'lambda_aux_vis={criterion.lambda_aux_vis}, '
            f'lambda_aux_ir={criterion.lambda_aux_ir}, '
            f'lambda_aow={criterion.lambda_aow}, '
            f'lambda_cov={criterion.lambda_cov}, '
            f'lambda_flow={criterion.lambda_flow}, '
            f'lambda_ar={criterion.lambda_ar}, '
            f'lambda_tc={criterion.lambda_tc}, '
            f'lambda_tsr={criterion.tsr.w_residual}, '
            f'lambda_sharp={criterion.tsr.w_sharp}')

    # Warm start: weights only, epoch counter and LR schedule stay fresh.
    if args.init_weights:
        ck_init = torch.load(args.init_weights, map_location=device)
        raw_model_init = model.module if dist.is_initialized() else model
        sd_init = ck_init['model'] if isinstance(ck_init, dict) and 'model' in ck_init else ck_init
        sd_init = {k[7:] if k.startswith('module.') else k: v
                   for k, v in sd_init.items()}
        incompat = raw_model_init.load_state_dict(sd_init, strict=False)
        if is_main_process():
            log(f'Warm start from {args.init_weights}')
            if incompat.missing_keys:
                log(f'  randomly initialised: {incompat.missing_keys}')
            if incompat.unexpected_keys:
                log(f'  ignored keys: {len(incompat.unexpected_keys)}')

    # Resume
    start_epoch = 1
    _resume_best = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        raw_model = model.module if dist.is_initialized() else model
        incompatible = raw_model.load_state_dict(checkpoint['model'], strict=False)
        if is_main_process() and incompatible.missing_keys:
            log(f'  Warning: missing checkpoint keys initialized randomly: {incompatible.missing_keys}')
        if is_main_process() and incompatible.unexpected_keys:
            log(f'  Warning: ignored unexpected checkpoint keys: {incompatible.unexpected_keys}')
        if 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
            except ValueError as e:
                if is_main_process():
                    log(f'  Warning: optimizer state not loaded due to parameter mismatch: {e}')
        start_epoch = checkpoint['epoch'] + 1
        _resume_best = checkpoint.get('best_loss', None)
        log(f'Resumed from epoch {start_epoch - 1}')

    # Training loop
    timer = Timer()
    best_loss = float('inf') if _resume_best is None else float(_resume_best)

    if start_epoch > 1:
        # Fast-forward the schedule.  One scheduler.step() per completed epoch is
        # exactly what the uninterrupted run did, because the only thing that
        # advances it is the call at the end of each epoch.
        for _ in range(start_epoch - 1):
            scheduler.step()
        if is_main_process():
            log('  scheduler fast-forwarded to epoch %d (lr %.2e)'
                % (start_epoch, scheduler.get_last_lr()[0]))
    global_step = 0
    use_amp = config.get('use_amp', True)
    scaler = torch.amp.GradScaler('cuda', growth_interval=5000) if use_amp else None

    for epoch in range(start_epoch, total_epochs + 1):
        timer.s()
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, global_step, scaler)
        scheduler.step()

        elapsed = timer.t()
        if is_main_process():
            log(f'Epoch {epoch}/{total_epochs} | Loss: {train_loss:.4f} | '
                f'LR: {scheduler.get_last_lr()[0]:.2e} | Time: {time_text(elapsed)}')

        # Save visualization samples
        if is_main_process() and epoch % config.get('val_every', 5) == 0:
            vis_dir = os.path.join(args.save_dir, 'vis')
            os.makedirs(vis_dir, exist_ok=True)
            vis_model = model.module if dist.is_initialized() else model
            vis_model.eval()
            with torch.no_grad():
                sample_batch = next(iter(train_loader))
                v0 = sample_batch['vis_anchor0'][:4].to(device)
                i0 = sample_batch['ir_anchor0'][:4].to(device)
                vN = sample_batch['vis_anchor1'][:4].to(device)
                iN = sample_batch['ir_anchor1'][:4].to(device)
                tau_s = sample_batch['tau'][:4].to(device)
                sc = sample_batch['scale'][:4].to(device)
                fused = vis_model(v0, i0, vN, iN, scale=sc, tau=tau_s)
                # Layout: Row1: vis_t0 | ir_t0 | vis_tN | ir_tN | flow_heatmap
                #          Row2: fused  | avg_gt | vis_gt | ir_gt | motion_overlay
                vgt = sample_batch['vis_gt'][:4].to(device)
                igt = sample_batch['ir_gt'][:4].to(device)
                avg_gt = (vgt + igt) / 2.0
                # Optical flow between anchors (on visible frames)
                flow_01 = vis_model.spynet(v0, vN)
                flow_hm = flow_heatmap(flow_01)                      # [B,3,H,W]
                fused_m = motion_overlay(fused.clamp(0, 1), flow_01)  # [B,3,H,W]
                # Auxiliary reconstructions (F_tau -> Vi_tau / IR_tau)
                aux_vis = aux_ir = None
                if hasattr(vis_model, 'get_aux_outputs'):
                    aux_out = vis_model.get_aux_outputs()
                    aux_vis = aux_out.get('vis_tau')
                    aux_ir = aux_out.get('ir_tau')
                for j in range(min(4, fused.shape[0])):
                    row1 = torch.cat([v0[j], i0[j], vN[j], iN[j], flow_hm[j]], dim=2)
                    row2 = torch.cat([fused[j].clamp(0,1), avg_gt[j], vgt[j], igt[j], fused_m[j]], dim=2)
                    grid = torch.cat([row1, row2], dim=1)
                    if aux_vis is not None:
                        row3 = torch.cat([
                            aux_vis[j].clamp(0, 1),
                            vgt[j],
                            aux_ir[j].clamp(0, 1),
                            igt[j],
                            torch.zeros_like(fused_m[j]),
                        ], dim=2)
                        grid = torch.cat([grid, row3], dim=1)
                    save_image(grid, os.path.join(vis_dir, f'epoch{epoch:03d}_sample{j}.png'))
                try:
                    frame_info = sample_batch['frame_info'][j]

                    wandb_images = [wandb.Image(
                        torch.cat([
                            torch.cat([v0[j], i0[j], vN[j], iN[j], flow_hm[j]], dim=2),
                            torch.cat([fused[j].clamp(0,1), avg_gt[j], vgt[j], igt[j], fused_m[j]], dim=2),
                            *((torch.cat([aux_vis[j].clamp(0,1), vgt[j],
                                          aux_ir[j].clamp(0,1), igt[j],
                                          torch.zeros_like(fused_m[j])], dim=2),)
                               if aux_vis is not None else ()),
                        ], dim=1).cpu(),
                        caption=f'Row1: vis_t0|ir_t0|vis_tN|ir_tN|flow  Row2: fused|avg_gt|vis_gt|ir_gt|motion  Row3: aux_vis|vis_gt|aux_ir|ir_gt|_ | {frame_info} | tau={tau_s[j]:.2f}')
                        for j in range(min(4, fused.shape[0]))]
                    wandb.log({'train/vis_samples': wandb_images}, step=global_step)
                except Exception as e:
                    log(f'  Warning: wandb image logging failed: {e}')
            vis_model.train()

        # Validation (if val loader exists)
        val_every = config.get('val_every', 5)
        if epoch % val_every == 0 and 'val_dataset' in config:
            val_loader = make_data_loader(config, 'val')
            if is_main_process():
                val_model = model.module if dist.is_initialized() else model
                val_loss = validate(val_model, val_loader, criterion, device,
                                  global_step, log_images=(epoch % (val_every * 4) == 0))
                log(f'  Val Loss: {val_loss:.4f}')

        # Save checkpoint (rank 0 only)
        if is_main_process():
            model_state = model.module.state_dict() if dist.is_initialized() else model.state_dict()
            if epoch % config.get('save_every', 10) == 0:
                ckpt = {
                    'epoch': epoch,
                    'model': model_state,
                    'optimizer': optimizer.state_dict(),
                    # both are needed for a faithful resume: the LR schedule is
                    # derived from epoch, and best.pth must not be overwritten
                    # by an epoch that is worse than one from before the crash
                    'loss': train_loss,
                    'best_loss': best_loss,
                }
                torch.save(ckpt, os.path.join(args.save_dir, f'epoch_{epoch}.pth'))
                wandb.save(os.path.join(args.save_dir, f'epoch_{epoch}.pth'))

            if train_loss < best_loss:
                best_loss = train_loss
                torch.save({'model': model_state},
                           os.path.join(args.save_dir, 'best.pth'))

        if dist.is_initialized():
            dist.barrier()

    if is_main_process():
        log(f'Training complete. Best loss: {best_loss:.4f}')
        wandb.finish()
    cleanup_distributed()


if __name__ == '__main__':
    main()
