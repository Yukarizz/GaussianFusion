"""
GaussianFusion: Multi-Modal Temporal Fusion via 2D Gaussian Splatting.

Extends ContinuousSR's Gaussian splatting paradigm to multi-modal (visible + infrared)
video fusion at arbitrary spatial resolution and temporal position.
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import product

import models
from models import register
from models.temporal_attention import SinusoidalPosEmb
from warp_utils import flow_warp
try:
    from .ifnet_rife import IFNet
except ImportError:
    from ifnet_rife import IFNet
try:
    from .mm_tri import TriModalTemporal
except ImportError:
    from mm_tri import TriModalTemporal

from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.rasterize_sum import rasterize_gaussians_sum
from gsplat.rasterize import rasterize_gaussians

class Sine(nn.Module):
    """SIREN 核心激活函数"""
    def __init__(self, w0=30.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)

class MotionAwareWindowScorer(nn.Module):
    """
    通过 SIRENs 从端点特征学习运动权重图 V_map (带严格的 SIREN 初始化)
    """
    def __init__(self, in_channels=64, num_windows=10, hidden_dim=64):
        super().__init__()
        
        # 为了方便独立初始化，我们将 Sequential 拆解
        self.conv1 = nn.Conv2d(in_channels * 2, hidden_dim, 1)
        self.sine1 = Sine(w0=30.0)
        
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.sine2 = Sine(w0=1.0)
        
        self.conv3 = nn.Conv2d(hidden_dim, num_windows, 1)
        
        # 执行 SIREN 专属权重初始化
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            # ==========================================
            # 1. 第一层初始化
            # 公式: U(-1 / fan_in, 1 / fan_in)
            # ==========================================
            fan_in_1 = self.conv1.in_channels
            self.conv1.weight.uniform_(-1 / fan_in_1, 1 / fan_in_1)
            if self.conv1.bias is not None:
                self.conv1.bias.uniform_(-1 / fan_in_1, 1 / fan_in_1)

            # ==========================================
            # 2. 隐藏层初始化
            # 公式: U(-sqrt(6 / fan_in) / w0, sqrt(6 / fan_in) / w0)
            # 注意: 这里的 w0 必须是**前一层**激活函数使用的 w0 (即 30.0)
            # ==========================================
            fan_in_2 = self.conv2.in_channels
            bound_2 = math.sqrt(6 / fan_in_2) / 30.0
            self.conv2.weight.uniform_(-bound_2, bound_2)
            if self.conv2.bias is not None:
                self.conv2.bias.uniform_(-bound_2, bound_2)

            # ==========================================
            # 3. 输出层初始化
            # 因为前一层的 sine2 使用的是 w0=1.0，所以这里除以 1.0
            # ==========================================
            fan_in_3 = self.conv3.in_channels
            bound_3 = math.sqrt(6 / fan_in_3) / 1.0
            self.conv3.weight.uniform_(-bound_3, bound_3)
            if self.conv3.bias is not None:
                self.conv3.bias.uniform_(-bound_3, bound_3)

    def forward(self, feat_0, feat_1):
        x = torch.cat([feat_0, feat_1], dim=1)
        x = self.sine1(self.conv1(x))
        x = self.sine2(self.conv2(x))
        logits = self.conv3(x)
        return torch.softmax(logits, dim=1)


class ResidualFlowHead(nn.Module):
    """Learned correction to the frozen optical flow.

    The pipeline assumes constant-velocity linear motion: the displacement from
    the intermediate time back to an endpoint is taken to be just tau * flow,

        flow_0t = -tau * flow_01
        flow_1t = -(1 - tau) * flow_10

    Real motion is rarely constant-velocity (acceleration, curved paths,
    occlusion), and the flow network is frozen, so nothing can correct it. This
    head predicts the deviation from that linear assumption:

        flow_0t = -(tau * flow_01 + delta_0)
        flow_1t = -((1 - tau) * flow_10 + delta_1)

    The last layer is zero-initialized, so at step 0 the residual is exactly 0
    and the model is numerically identical to the frozen-flow baseline. That
    makes it safe to enable on top of an existing checkpoint: it starts as a
    no-op and only diverges if training finds the correction useful.

    Gradients reach this head through the warping and the Gaussian center
    displacement; they never reach the frozen flow network.
    """

    def __init__(self, in_channels, hidden=64, tau_channels=1, max_delta=32.0,
                 parabolic=False):
        super().__init__()
        # feat_0, feat_N, flow_01, flow_10, tau
        in_dim = in_channels * 2 + 4 + tau_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 4, 3, padding=1),
        )
        # Soft saturation on the residual magnitude. The head corrects a
        # deviation from linear motion, which is bounded in practice, whereas
        # an unconstrained output can push the warp far outside the image and
        # blow up early training. tanh keeps small corrections linear (it is
        # ~identity near 0) while bounding the range to +/- max_delta.
        self.max_delta = float(max_delta)
        # Predict the tau-independent curvature instead of the residual itself,
        # res = tau*(1-tau)*q. Constant acceleration produces exactly this
        # shape, it is zero at both anchors, and q is one number per pixel.
        self.parabolic = bool(parabolic)
        self._zero_init_last()

    def _zero_init_last(self):
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def forward(self, feat_0, feat_N, flow_01, flow_10, tau_map):
        x = torch.cat([feat_0, feat_N, flow_01, flow_10, tau_map], dim=1)
        raw = self.net(x)
        out = raw
        if self.max_delta and self.max_delta > 0:
            out = self.max_delta * torch.tanh(raw / self.max_delta)
        if self.parabolic:
            return (tau_map * (1.0 - tau_map)) * out
        return out


class SharedOffsetHead(nn.Module):
    """FILM-style offset predictor reused across coarse pyramid levels.

    Input: feature + upsampled coarse offset (2ch) + tau (1ch). The last conv
    has NO activation — FILM explicitly found tanh/sigmoid clipping hurts, so
    the head outputs a raw residual (in pixel units) rather than a bounded one.
    """

    def __init__(self, feat_ch, hidden=64, n_convs=3):
        super().__init__()
        ch = feat_ch + 2 + 1          # feature + coarse offset (2) + tau (1)
        layers = []
        for i in range(n_convs):
            layers += [nn.Conv2d(ch if i == 0 else hidden, hidden, 3, 1, 1),
                       nn.LeakyReLU(0.2, inplace=True)]
            ch = hidden
        layers.append(nn.Conv2d(hidden, 2, 3, 1, 1))  # last layer: no activation
        self.net = nn.Sequential(*layers)

    def forward(self, feat, coarse_offset, tau):
        x = torch.cat([feat, coarse_offset, tau], dim=1)
        return self.net(x)


class MultiScaleOffset(nn.Module):
    """Coarse-to-fine offset regression (FILM pyramid_flow_estimator).

    A single tanh head must learn small fine motion and large jumps in one shot;
    FILM instead splits it into L levels: the coarsest predicts the DC motion,
    each finer level predicts only a small residual, and the coarse offset is
    upsampled (×2 for the doubled resolution) and accumulated. All coarse levels
    (>= specialized) share one head instance — the shared_predictor — which is a
    stability requirement, not just a parameter saving (FILM Table 3: the
    unshared 64-filter model does not converge).

    Input `feat` is the finest feature [B, C, H, W]; it is avg-pooled into a
    pyramid internally. Returns the accumulated offset at the finest resolution.
    """

    def __init__(self, feat_ch, levels=6, specialized=2, n_convs=3, hidden=64,
                 max_offset=0.0, clamp_mode='soft'):
        super().__init__()
        self.levels = levels
        self.specialized = min(specialized, levels)
        # 累积偏移的硬上限（ps 网格像素单位，1 ps px = 2 输出像素 @scale=1）。
        # 0 = 不限制（保持原行为）。金字塔每层把粗层偏移 ×2 累加，最粗层的
        # 原始输出在最细层会被放大 2^(levels-1)（5 层即 16×，且共享头同时
        # 贡献 4×/8×/16× 三项 ≈ 28×）。该残差头最后一层没有激活函数，
        # 因此一旦出现正反馈就会指数发散：高斯中心飞出画布 → 渲染输出退化为
        # 常量背景 → 梯度链断裂 → 训练「假收敛」。加硬边界即可阻断该正反馈。
        self.max_offset = float(max_offset)
        # soft: out = cap * tanh(off / cap) —— 平滑有界，梯度不会消失；
        # hard: clamp —— 有界但边界处梯度为 0，会卡住优化（实测更慢）。
        self.clamp_mode = clamp_mode
        # Finest `specialized` levels are independent (fine-level semantics differ
        # most); all coarser levels reuse a single shared instance.
        self.heads = nn.ModuleList(
            [SharedOffsetHead(feat_ch, hidden, n_convs) for _ in range(self.specialized)])
        shared = SharedOffsetHead(feat_ch, hidden, n_convs)
        for _ in range(self.specialized, levels):
            self.heads.append(shared)

    def forward(self, feat, tau, fine_modulation=None):
        # Cap levels by the smallest spatial extent so avg_pool never hits 0.
        min_ext = min(feat.shape[-2], feat.shape[-1])
        levels = min(self.levels, max(1, int(math.log2(min_ext)) + 1))

        # Build feature/tau pyramids, finest -> coarsest.
        feat_pyr = [feat]
        tau_pyr = [tau]
        f, t = feat, tau
        for _ in range(levels - 1):
            f = F.avg_pool2d(f, 2)
            t = F.avg_pool2d(t, 2)
            feat_pyr.append(f)
            tau_pyr.append(t)

        # Accumulate coarse -> fine. Levels beyond `levels` simply share the
        # last heads (index clamped), preserving weight-sharing semantics.
        off = None
        for li in range(levels - 1, -1, -1):
            f = feat_pyr[li]
            t = tau_pyr[li]
            if off is None:
                # Coarsest level: the DC term, no incoming coarse offset.
                coarse = torch.zeros(f.size(0), 2, f.size(2), f.size(3),
                                     device=f.device, dtype=f.dtype)
            else:
                # Upsample the coarse offset and ×2 for the doubled resolution.
                coarse = F.interpolate(off * 2.0, size=f.shape[-2:],
                                       mode='bilinear', align_corners=False)
            head_idx = min(li, len(self.heads) - 1)
            res = self.heads[head_idx](f, coarse, t)
            # 逐级限幅：阻断共享头的正反馈发散（见 __init__ 注释）。
            # 注意：必须在 AOW 放大之前限幅，否则 res*w_map(w_map 最大 ~27)
            # 会顶到最终上限并把梯度整段掐断。
            if self.max_offset > 0 and self.clamp_mode == 'hard':
                res = res.clamp(-self.max_offset, self.max_offset)
            # AOW modulation gates only the finest level's residual: coarse
            # levels already span the full displacement range, so scaling them
            # by w_map would over-amplify the accumulated offset.
            if fine_modulation is not None and li == 0:
                fm = fine_modulation
                if fm.shape[-2:] != res.shape[-2:]:
                    fm = F.interpolate(fm, size=res.shape[-2:], mode='nearest')
                res = res * fm
            off = res + coarse
        # 最终累积偏移的边界：保证高斯中心不会飞出画布。
        # 软约束（tanh）保留梯度，硬截断在边界处梯度为 0。
        if self.max_offset > 0:
            if self.clamp_mode == 'hard':
                off = off.clamp(-self.max_offset, self.max_offset)
            else:
                off = self.max_offset * torch.tanh(off / self.max_offset)
        return off


def get_coord(width, height):
    """Generate normalized coordinate grid in [-1, 1]."""
    x_coords = torch.arange(width)
    y_coords = torch.arange(height)
    x_grid, y_grid = torch.meshgrid(x_coords, y_coords, indexing='ij')
    x_grid = 2 * (x_grid / width) - 1
    y_grid = 2 * (y_grid / height) - 1
    coordinates = torch.stack((y_grid, x_grid), dim=-1).reshape(-1, 2)
    return coordinates


@register('gaussian-fusion')
class GaussianFusion(nn.Module):
    """
    Multi-modal temporal fusion model using 2D Gaussian splatting.

    Architecture:
        SpyNet (frozen) → bidirectional optical flow
        Dual-branch EDSR encoder (shared body) → per-modality features
        Temporal cross-attention (τ-conditioned) → feature at time τ
        Cross-modal fusion (SE attention) → fused feature
        Gaussian predictor (τ-conditioned FiLM + color, covariance, offset) → 2D Gaussians
        Rasterization → HR fused output at (τ, scale)

    Args:
        encoder_spec: Spec for the shared EDSR encoder body.
        spynet_pretrained: Pretrained model name for SpyNet.
        n_feats: Number of feature channels (default: 64).
        freeze_spynet: Whether to freeze SpyNet weights.
        occ_threshold: Occlusion detection threshold.
    """

    def __init__(self, encoder_spec, spynet_pretrained='sintel-final',
                 flow_model='spynet', searaft_pretrained=None,
                 n_feats=64, freeze_spynet=True, occ_threshold=1.0,
                 ifnet=False, ifnet_out=False,
                 flow_src='spynet', rife_onnx='/home/zeyang/vfi/rife49.onnx', rife_scale=1.0,
                 flow_per_modality=True, ir_mid_warp_blend=0.0,
                 ir_mid_mask_blend=0.0, vis_mid_from_rife=False,
                 ir_mid_from_rife=False,
                 res_anchor_gauss=False,
                 y_hard_fuse=False,
                 gaussian_render_mode='blend', fb_confidence_scale=None,
                 fb_confidence_floor=0.2,
                 motion_force_dense=False,
                 motion_dense_mode='none', motion_flow_smooth_kernel=3,
                 motion_pair_merge=True,
                 tau_gaussian_opacity=0.5,
                 full_res_color=False,
                 flow_driven_xyz=False,
                 occ_fusion=False,
                 occ_gamma=1.0,
                 occ_gamma_flow_ref=10.0,
                 motion_window_gain=4.0,
                 motion_window_max=10.0,
                 motion_window_flow_ref=20.0,
                 aow_penalty='motion_hinge',
                 aow_window_cap=10.0,
                 residual_flow=False,
                 flow_res_apply='endpoints',
                 # Re-estimate the anchor flow on the FUSED endpoint frames
                 # instead of the visible anchors (see Step 4c in forward()).
                 flow_on_fused=False,
                 # Cross-modal flow calibration: search a candidate grid around
                 # the anchor flow and score it with both bands (models/flow_calib.py).
                 flow_calib=False,
                 # Sub-pixel refinement of the rendered output (models/residual_refine.py):
                 # predicts the flow from the output to its target and warps by it.
                 residual_refine=False,
                 # Curved-space version of the same head (models/hyperbolic_refine.py).
                 # The correction is a point of a Poincare ball of radius
                 # `hyp_radius` px: the bound is on the displacement norm, not on
                 # each axis, and the metric concentrates resolution near the
                 # origin where the sub-pixel work lives.
                 hyperbolic_refine=False,
                 hyp_radius=2.0,
                 # Fuse two anchor-consistent candidates by their Einstein
                 # midpoint, weighted by the forward/backward cycle.
                 hyp_anchor_w=True,
                 # Coarse-to-fine correction (models/flow_cascade.py): a 1/2-res
                 # cost volume that can reach 8 px, then the +-1 px head.  98% of
                 # the removable error sits beyond 1 px, so one bounded head
                 # cannot address it.
                 flow_cascade=False,
                 cascade_scale=2,
                 cascade_radius=4,
                 cascade_temp=0.10,
                 # Forward-backward consistency of the delivered flow, measured
                 # per modality and routed across modalities
                 # (models/fb_consistency.py).  No parameters, so enabling it
                 # cannot move step 0.
                 fb_check=False,
                 fb_sigma=1.0,
                 fb_floor=0.05,
                 fb_px=1.0,
                 # Where the cycle is clean the output owes no displacement and
                 # resampling only blurs it, so the correction is faded out
                 # between these two confidences.  Both are read off the
                 # measured quartiles (0.62 / 0.80 / 0.89) rather than tuned.
                 fb_gate_lo=0.62,
                 fb_gate_hi=0.90,
                 # Fill the flow where the cycle does not close, by diffusing
                 # trusted neighbours into it (models/flow_fill.py).  Inference
                 # only in effect: it changes no parameter.
                 flow_fill=False,
                 flow_fill_thr=0.5,
                 flow_fill_iters=16,
                 flow_fill_scale=4,
                 residual_flow_hidden=64,
                 residual_flow_max=32.0,
                 multiscale_offset=False,
                 multiscale_offset_levels=5,
                 multiscale_offset_specialized=2,
                 multiscale_offset_hidden=64,
                 multiscale_offset_convs=3,
                 multiscale_offset_max=0.0,
                 multiscale_offset_clamp='soft',
            cov_temperature=10.0,
            cra_temperature=10.0,
            color_shift=2.0,
            min_std_base=0.85,
            opacity_head=False, alpha_pow=1.0, alpha_bias=4.0,
            # Occlusion-aware rendering. alpha_composite swaps the
            # normalised weighted average for gsplat's front-to-back alpha
            # compositing (out = sum(a*T*c) / sum(a*T)). depth_head adds a
            # per-Gaussian ordering value so 'in front' is learnable; it is
            # zero-initialised, i.e. all Gaussians start at the same depth.
            alpha_composite=False, depth_head=False,
            shape_scale=1.0,
            warp_inject=False,
            warp_residual=False,
            base_fuse='maxy',
            unc_route=False,
            max_correct=False,
            tri_module=False, tri_layers=4, tri_hidden=32,
            tri_max_delta=2.0, tri_max_du=1.5, tri_ch=48,
            tri_bfec='v1', tri_bfec_ds=4,
            tri_du_mode='common', tri_bff_shift=False, tri_max_shift=8.0,
            tri_bff_alpha=0.0,
            alpha_router=False,
            mask_router=False,
            warp_blend=False, warp_blend_init=0.25,
            warp_gate_mode='learned', warp_motion_ref=6.0, warp_gate_max=0.6,
            flow_sup_motion_gain=2.0, flow_sup_motion_ref=6.0,
            res_bandlimit=0, mask_ste=False, mask_smooth=5,
            res_sign_negative=False,
            chroma_from_base=False):
        super().__init__()
        self.flow_model = flow_model
        self.occ_fusion_enabled = occ_fusion
        self.occ_gamma = occ_gamma
        self.occ_gamma_flow_ref = occ_gamma_flow_ref
        # Motion-aware window modulation: enlarge the AOW offset window where the
        # optical flow magnitude is large, so the tanh-limited offset can cover the
        # true object displacement (the paper forbids driving xyz with flow directly).
        self.motion_window_gain = motion_window_gain
        self.motion_window_max = motion_window_max
        self.motion_window_flow_ref = motion_window_flow_ref
        # AOW regularizer shape, see get_aow_regularization().
        self.aow_penalty = aow_penalty
        self.aow_window_cap = aow_window_cap
        # Learned correction on top of the frozen flow, see ResidualFlowHead.
        self.residual_flow = residual_flow
        # Where the learned flow residual is allowed to act.
        #   'endpoints' (default, historical): added to each anchor's displacement
        #       before warping -- the correction reaches the pixels through two
        #       independently warped copies.
        #   'fused': the endpoints are warped by the frozen flow alone and the
        #       common part 0.5*(r0+rN) is applied once, to the fused frame.
        #       Measured on the bus text crop, r0/rn are 0.31/0.27 px but almost
        #       entirely differential (|r0-rN| 0.41 px, p90 4.1, 3.2 px there)
        #       with only 0.18 px shared, so under 'endpoints' the two warps are
        #       pulled ~1 px apart and their mean carries a double image.
        #   'both' exists only to measure the overlap.
        #   'flow_only' adds the residual to the FLOW fields (CGM / renderer
        #       read them) but never to the endpoint pixel warps d0/dN, and
        #       never as a common-mode shift of the fused frame.  That is the
        #       right home when the flow is estimated on the fused frames:
        #       the residual then corrects one image's displacement, and there
        #       is no second image to be pulled apart.
        self.flow_res_apply = str(flow_res_apply).lower()
        self.flow_on_fused = bool(flow_on_fused)
        self._ep_pair = None
        if self.flow_res_apply not in ('endpoints', 'fused', 'both', 'flow_only'):
            raise ValueError('flow_res_apply must be endpoints/fused/both/flow_only, got %r'
                             % (flow_res_apply,))
        # The search-based calibrator replaces the regression head when enabled;
        # it still writes through the same flow_res channel, so every consumer
        # downstream (cache, self-supervision, pixel warp) is unchanged.
        self.flow_calib = bool(flow_calib)
        if self.flow_calib:
            from models.flow_calib import CrossModalFlowCalibrator
            self.flow_calib_net = CrossModalFlowCalibrator(
                offsets=(-8, -4, -2, 0, 2, 4, 8), scale=4, feat_ch=16)
            self.residual_flow = True
        self.residual_refine = bool(residual_refine)
        self.flow_cascade = bool(flow_cascade)
        if self.flow_cascade:
            from models.flow_cascade import FlowCascade
            self.cascade_net = FlowCascade(scale=cascade_scale,
                                           radius=cascade_radius,
                                           temp=cascade_temp,
                                           fine_shift=1.0, hidden=32)
            self.residual_refine = True
        elif self.residual_refine and hyperbolic_refine:
            from models.hyperbolic_refine import HyperbolicFlowRefiner
            self.refine_net = HyperbolicFlowRefiner(
                hidden=32, radius=float(hyp_radius), use_conf=bool(fb_check))
        elif self.residual_refine:
            from models.residual_refine import ResidualFlowRefiner
            self.refine_net = ResidualFlowRefiner(
                hidden=32, max_shift=1.0, use_conf=bool(fb_check))
        self.hyperbolic_refine = bool(hyperbolic_refine) and not self.flow_cascade
        self.hyp_radius = float(hyp_radius)
        self.hyp_anchor_w = bool(hyp_anchor_w)
        self.fb_check = bool(fb_check)
        self.fb_gate_lo = float(fb_gate_lo)
        self.fb_gate_hi = float(fb_gate_hi)
        self.flow_fill = bool(flow_fill)
        self.flow_fill_thr = float(flow_fill_thr)
        self.flow_fill_iters = int(flow_fill_iters)
        self.flow_fill_scale = int(flow_fill_scale)
        self._fb = None
        self._fb_conf = None
        self._fb_gate = None
        if self.fb_check:
            from models.fb_consistency import ForwardBackwardCheck
            self.fb_checker = ForwardBackwardCheck(
                sigma=fb_sigma, floor=fb_floor, px=fb_px)
        self._pre_refine = None
        self._res_pred = None
        self._res_raw = None      # ball point before the gate, for the loss
        self._res_coarse = None
        # Flow self-supervision knobs (see compute_flow_selfsup). They only
        # shape the loss weights, never the network.
        self.flow_sup_motion_gain = float(flow_sup_motion_gain)
        self.flow_sup_motion_ref = float(flow_sup_motion_ref)
        self._flow_cache = None       # (flow_01, flow_10, flow_res, vis_0, vis_N, tau)
        # Debug hook: replace the learned Gaussian displacement with a known one
        # (e.g. tau*flow). Lets us ask "is the offset head the ghosting culprit?"
        # without retraining. None = normal behaviour.
        self._offset_override = None
        self._offset_scale = 1.0
        # Debug hook: per-Gaussian colours [B, N, 3] on the ps grid. Used to
        # measure how faithfully the splatter can reproduce a known image.
        self._color_override = None
        # Warped-pixel injection: hand the CGM output a geometrically warped
        # version of the input frames (see module docstring). Zero-init keeps a
        # warm-started checkpoint bit-identical until training moves it.
        self.warp_inject = warp_inject
        if warp_inject:
            self.warp_inject_conv = nn.Conv2d(6, n_feats, kernel_size=3, padding=1)
            nn.init.zeros_(self.warp_inject_conv.weight)
            nn.init.zeros_(self.warp_inject_conv.bias)
        self._flow_cache_armed = False
        # Sign convention of the residual (see patch_r49.py): +1 keeps the
        # historical behaviour, -1 flips application and target together.
        self.res_sign = -1.0 if res_sign_negative else 1.0
        # When the search-based calibrator is enabled it *replaces* this head.
        # Building both would leave the regression head with no gradient at all
        # and DDP aborts on the unused parameters (it did, at step 2).
        if residual_flow and not self.flow_calib:
            self.flow_residual_head = ResidualFlowHead(
                in_channels=n_feats, hidden=residual_flow_hidden,
                max_delta=residual_flow_max)

        # Compressed Gaussian latent: channels after PixelUnshuffle(2). Defined
        # early because the multi-scale offset head below needs gau_feats.
        self.gau_feats = 4 * n_feats        # e.g. n_feats=48 -> 192
        self.cov_dim = 2 * self.gau_feats   # covariance embedding dim (384 for 48)

        # Multi-scale shared offset head (FILM scheme C). Replaces the single
        # tanh offset regression with a coarse-to-fine accumulation. Disabled by
        # default so the baseline path is unchanged; enable via config flag.
        self.multiscale_offset = multiscale_offset
        if multiscale_offset:
            # The head operates on the post-PixelUnshuffle Gaussian feature
            # feat_ps_tau, whose channel dim is gau_feats = 4*n_feats. Its output
            # is in the same ps-grid pixel units as the original tanh offset, so
            # it drops straight into _base_xyz without any rescaling.
            self.multiscale_offset_head = MultiScaleOffset(
                feat_ch=self.gau_feats,
                levels=multiscale_offset_levels,
                specialized=multiscale_offset_specialized,
                n_convs=multiscale_offset_convs,
                hidden=multiscale_offset_hidden,
                max_offset=multiscale_offset_max,
                clamp_mode=multiscale_offset_clamp,
            )

        self.n_feats = n_feats
        # Inference switch: predict color on the full-res F_tau instead of the
        # PixelUnshuffle(2) grid, which loses small moving-object details.
        # Weights are untrained by default (random init); useful for ablation.
        self.full_res_color = full_res_color
        # Inference switch: drive Gaussian centers by tau-scaled optical flow so
        # moving objects truly translate to their intermediate position.
        # Without this, centers stay on the static grid and the object is
        # "averaged out" instead of moved.
        self.flow_driven_xyz = flow_driven_xyz
        # Runtime flag: set after loading a checkpoint that trained this head,
        # so demo/inference only uses full-res color when the weights exist.
        self.full_res_color_trained = False
        self.occ_threshold = occ_threshold
        self.gaussian_render_mode = gaussian_render_mode
        self.fb_confidence_scale = fb_confidence_scale or occ_threshold
        self.fb_confidence_floor = fb_confidence_floor
        self.motion_force_dense = motion_force_dense
        self.motion_dense_mode = motion_dense_mode
        self.motion_flow_smooth_kernel = motion_flow_smooth_kernel
        self.motion_pair_merge = motion_pair_merge
        self.tau_gaussian_opacity = tau_gaussian_opacity
        self.BLOCK_H, self.BLOCK_W = 16, 16

        # --- Optical flow model (SpyNet or SEA-RAFT) ---
        # Kept as self.spynet for backward compatibility with forward().
        if flow_model == 'searaft':
            self.spynet = models.make({
                'name': 'searaft',
                'args': {'pretrained': searaft_pretrained, 'freeze': freeze_spynet}
            })
        else:
            self.spynet = models.make({
                'name': 'spynet',
                'args': {'pretrained': spynet_pretrained}
            })
        if freeze_spynet:
            for p in self.spynet.parameters():
                p.requires_grad = False

        # --- Dual-branch encoder ---
        # Separate input heads for visible (3ch) and infrared (3ch)
        self.head_vis = nn.Sequential(
            nn.Conv2d(3, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.head_ir = nn.Sequential(
            nn.Conv2d(3, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # Shared EDSR body (from encoder_spec)
        self.encoder_body = models.make(encoder_spec)
        # 红外分支用独立 encoder 权重：encoder_body 若被 vis/ir 两个分支共享调用，
        # DDP 的 reducer 会把同一参数标记 ready 两次 -> backward 报
        # "Expected to mark a variable ready only once"。
        self.encoder_body_ir = models.make(encoder_spec)

        # --- Temporal cross-attention (learnable, τ-conditioned) ---
        self.temporal_attn = models.make({
            'name': 'temporal-cross-attention',
            'args': {'n_feats': n_feats, 'tau_dim': 64,
                     'use_occlusion_fusion': self.occ_fusion_enabled,
                     'occ_gamma': self.occ_gamma,
                     'occ_gamma_flow_ref': occ_gamma_flow_ref}
        })

        # --- Cross-modal fusion ---
        self.fusion = models.make({
            'name': 'cross-modal-fusion',
            'args': {'in_channels': n_feats}
        })

        # --- Auxiliary reconstruction heads: F_tau -> Vi_tau / IR_tau ---
        # Reconstructing the intermediate-time visible & infrared images from the
        # fused feature forces F_tau to retain BOTH modalities' intermediate
        # content (otherwise the temporal/mask fusion can "fade out" one modal).
        self.aux_vis_decoder = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, 3, kernel_size=3, padding=1),
        )
        self.aux_ir_decoder = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, 3, kernel_size=3, padding=1),
        )

        # --- Gaussian prediction head (reused from ContinuousSR) ---
        self.ps = nn.PixelUnshuffle(2)  # n_feats -> 4*n_feats (gau_feats), spatial /2
        self.conv1 = nn.Conv2d(self.gau_feats, self.cov_dim, kernel_size=3, padding=1)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)

        # MLP for Gaussian dictionary vector projection (Covariance Prior Bank embedding)
        mlp_vector_spec = {'name': 'mlp', 'args': {
            'in_dim': 3, 'out_dim': self.cov_dim,
            'hidden_list': [self.cov_dim // 2, self.cov_dim, self.cov_dim]
        }}
        self.mlp_vector = models.make(mlp_vector_spec)

        # Convolutional heads for color and offset prediction. A real (signed) tau
        # channel is concatenated with feat_ps so the temporal position stays explicit.
        self.conv_color = nn.Sequential(
            nn.Conv2d(self.gau_feats + 1, self.gau_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.gau_feats, self.gau_feats // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.gau_feats // 2, 3, kernel_size=1),
        )
        self.conv_offset = nn.Sequential(
            nn.Conv2d(self.gau_feats + 1, self.gau_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.gau_feats, self.gau_feats // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.gau_feats // 2, 2, kernel_size=1),
        )

        # ---- Flow-warp residual gate (ghosting fix, verified at inference) ----
        # 渲染通路的重建在运动区不如一次直接的半程光流 warp：实测 5 个大运动
        # 片段上 model 的 |err| 0.1997 > warp 0.1628，PSNR 18.55 < 19.90。
        # 说明高斯重建在"把物体搬到中间位置"这件事上是有损的。这里把
        #   warp_ref = 0.5*(warp(V0, -tau*F01) + warp(VN, -(1-tau)*F10))
        # 作为几何基准，用一个逐像素门控 g 与渲染结果融合：
        #   out = (1-g)*render + g*warp_ref
        # 末层零初始化 + bias=logit(warp_blend_init)：初始 g 恒等于
        # warp_blend_init，即开箱即为实测最优点（0.25，三个指标同时不变差），
        # 之后可由训练改为逐像素自适应。
        self.warp_blend = warp_blend
        self.warp_blend_init = float(warp_blend_init)
        # 'learned' : per-pixel conv gate, init = warp_blend_init
        # 'motion'  : gate = clamp(|flow| / warp_motion_ref, 0, warp_gate_max) --
        #             defer to the warp only where things actually move, so the
        #             static regions keep the (better) cross-modal fusion. This
        #             is what makes the warp injection a Pareto win instead of a
        #             trade of ->tgt against ->gt.
        self.warp_gate_mode = warp_gate_mode
        self.warp_motion_ref = float(warp_motion_ref)
        self.warp_gate_max = float(warp_gate_max)
        # Only build the learned gate for the 'learned' mode; an unused conv
        # head would be a dead parameter under DDP.
        if warp_blend and warp_gate_mode == 'learned':
            self.warp_gate = nn.Sequential(
                nn.Conv2d(6, 16, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(16, 1, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.warp_gate[-1].weight)
            p0 = min(max(float(warp_blend_init), 1e-4), 1.0 - 1e-4)
            nn.init.constant_(self.warp_gate[-1].bias, math.log(p0 / (1.0 - p0)))

        # ---- Warp-and-fuse base + learned residual (ghosting fix) ----
        # 实测（experiments/diag/probe_warpfull.py，30 段 × 4 样本，全画幅）：
        #   warpT = maxY( 0.5*warp(V0)+0.5*warp(VN),  0.5*warp(I0)+0.5*warp(IN) )
        #   即"按目标定义的方式，把两端运动补偿后再融合"，在模型自己的训练目标
        #   上 ->tgt 29.23 vs 模型 26.01（+3.21 dB），前 10% 运动像素 20.85 vs
        #   19.32（+1.53 dB）。静态区 warpT 与目标恒等。也就是说渲染通路在自己
        #   的目标上还留着 3 dB，全部浪费在"重新学一遍确定性融合"上。
        # 因此把 warpT 直接当作输出基座，网络只学残差：
        #   out = warpT + res_head([render, warpT, Wv, Wi])
        # 末层零初始化 => 第 0 步 out ≡ warpT，训练只能在此基础上变好。
        self.warp_residual = warp_residual
        # How the warp-and-fuse base is built.
        #   'maxy' : max-Y(mean(vis), mean(ir))  -- legacy, lifts luma with IR
        #   'mean' : mean(vis)                   -- the naive baseline itself
        self.base_fuse = str(base_fuse)
        # Learned correction of the max-Y rule.
        # Measured on 60 pairs (diag_softmax.py): hard max beats every fixed
        # softening by 0.05..12 dB, and a per-pixel oracle weight is worth
        # +2.43 dB beating it on 60/60 pairs, but no closed-form signal
        # predicts that weight (|Spearman| < 0.07 for cross-anchor
        # disagreement, flow disagreement and loop closure).  So learn it.
        #   y = max(Yv, Yi) - 0.5 * c * |Yv - Yi|,   c in (0, 1)
        # c -> 0 is the hard max bit-exactly (floor preserved), c -> 1 is the
        # mean.  The head sees both modalities plus the cross-anchor
        # disagreement u, i.e. the temporal signal a still frame cannot carry.
        # --- uncertainty-routed temporal fusion (URT) -------------------
        # Picks WHICH modality to trust per pixel, instead of how far to
        # soften the max.  c is a flip probability, so the effective weight
        # spans [0,1] rather than [0.5,1]: the only way to reach a pixel whose
        # correct answer sits on the far side of max.  See patch_urt.py for
        # the measurements behind both claims.
        self.unc_route = bool(unc_route)
        if self.unc_route:
            self.ur_head = nn.Sequential(
                nn.Conv2d(7, 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.ur_head[-1].weight)
            nn.init.zeros_(self.ur_head[-1].bias)
            self.ur_gate = nn.Parameter(torch.zeros(1))
        self.max_correct = bool(max_correct)
        if self.max_correct:
            self.maxcorr_head = nn.Sequential(
                nn.Conv2d(5, 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.maxcorr_head[-1].weight)
            nn.init.zeros_(self.maxcorr_head[-1].bias)
            # Scalar gate, exactly 0 at init -> c = 0 -> out is the hard max
            # bit-exactly, so the baseline floor survives step 0 unchanged.
            # Its gradient is sigmoid(head) != 0, so it starts moving at once
            # and drags the head with it.
            self.maxcorr_head_gate = nn.Parameter(torch.zeros(1))
        # --- three task-specific modules (see models/mm_tri.py) ---------------
        # Not a new fusion rule: the fusion-rule family is exhausted (hard max
        # 30.374, every fixed softening below it).  These change the object
        # being estimated -- the flow field, the tau-generators, and the layer
        # stack -- which is the part of the problem that is specific to doing
        # fusion and interpolation at the same time.
        # Built HERE, not in the first forward.  train.py constructs the
        # optimizer by walking model.parameters() before any forward runs, so a
        # lazily built submodule is simply absent from the optimizer: every
        # parameter stays exactly at its initial value and the module is a very
        # expensive identity.  That is not hypothetical -- it silently cost one
        # epoch, and it is invisible in the loss curve because the floor still
        # holds.  tri_ch must therefore be the encoder's channel count
        # (n_feats / 2 for the vis+ir branch); it is asserted at the first
        # forward rather than silently patched.
        self.tri_module = bool(tri_module)
        self.tri_du_mode = str(tri_du_mode)
        self._tri_args = dict(layers=int(tri_layers), hidden=int(tri_hidden),
                              max_delta=float(tri_max_delta),
                              max_du=float(tri_max_du),
                              bfec=str(tri_bfec), bfec_ds=int(tri_bfec_ds),
                              bff_shift=bool(tri_bff_shift),
                              max_shift=float(tri_max_shift),
                              bff_alpha=float(tri_bff_alpha))
        self.tri = None
        # Zero-initialised: multiplying a feature map by (1 + 0*focus) is the
        # exact identity, so step 0 is untouched.  Only created when the tri
        # module exists, otherwise DDP would report an unused parameter on the
        # baseline runs, which do not have one.
        # g starts OPEN while the projection is zero-initialised.  Both zero
        # would be a deadlock: the branch output is zero, so neither the
        # projection nor the gate receives gradient, and nothing ever moves.
        # With g = 1 and a zero last conv, the output is still exactly zero
        # (floor preserved) but the projection now sees g * hint * input, i.e.
        # a real gradient, and the gate picks up signal on the first step after.
        self.focus_gate = nn.Parameter(torch.ones(1)) if self.tri_module else None
        # The hint has to ADD information, not rescale what is already there.
        # A per-pixel gain is a diagonal map: the next convolution can invert it,
        # so it cannot create content -- measured, g = 1 with a multiplicative
        # boost moved the full-set PSNR by +0.009 dB.  What the oracle measured
        # (+0.289 dB) was detail that is absent and can be borrowed, so the hint
        # gates an additive, learned re-mix of the two modalities' features.
        self.hint_proj = None
        if self.tri_module:
            nf = int(tri_ch)
            def _mk():
                m = nn.Sequential(nn.Conv2d(2 * nf, nf, 1), nn.SiLU(),
                                  nn.Conv2d(nf, nf, 1, bias=False))
                nn.init.zeros_(m[-1].weight)
                return m
            # one for each direction: mine is degraded -> re-mix from the other
            self.hint_proj = nn.ModuleDict({'vis': _mk(), 'ir': _mk()})
        self._tri_focus = None
        if self.tri_module:
            self.tri = TriModalTemporal(ch=int(tri_ch), **self._tri_args)
        self._tri_T = None
        self._tri_du = None
        self._tri_med = None
        self._tri_prev_F = None
        # 1/k resolution residual (see patch_r43.py). 0/1 disables.
        self.res_bandlimit = int(res_bandlimit)
        # RIFE-style interpolator. See models/ifnet_rife.py: it regresses the
        # flow at tau directly (coarse to fine) and emits the occlusion mask,
        # instead of halving a frozen endpoint flow. Measured motive: on the 12
        # clean large-motion windows RIFE's own interpolation scores 27.10 dB /
        # 0.0981 LPIPS / ghost 0.430 while this model scores 23.26 / 0.2388 /
        # 0.647 -- the 3.8 dB and two thirds of the ghosting live in the
        # interpolation, not in the fusion rule.
        # Pretrained flow: RIFE-4.9's exported weights, replayed in torch (see
        # models/rife_flow.py). Frozen on purpose -- it is the only motion model
        # here that was not trained from scratch on 30 clips.
        self.flow_src = flow_src
        self.flow_per_modality = bool(flow_per_modality)
        # 0.0 = infrared comes only from the decoder (old behaviour); 1.0 = only
        # from the anchors warped with the infrared's own flow.
        self.ir_mid_warp_blend = float(ir_mid_warp_blend)
        # 0.0 = average the two infrared warps 0.5/0.5 (double exposure on the
        # occluded side); 1.0 = use RIFE's own blend mask instead.
        self.ir_mid_mask_blend = float(ir_mid_mask_blend)
        # Replace the decoder's visible channel by RIFE's own synthesized
        # middle frame. Free: that tensor comes out of the same forward pass
        # that produced the flow, and it is ~1 dB better than our decoder.
        self.vis_mid_from_rife = bool(vis_mid_from_rife)
        self.ir_mid_from_rife = bool(ir_mid_from_rife)
        self._ir_mid_rife = None
        # When True the residual head corrects the Gaussian render instead of
        # the warp mean, i.e. the render becomes the generator. Wired through
        # the constructor so a config can select it.
        self.res_anchor_gauss = bool(res_anchor_gauss)
        # The splat renderer can only draw what the visible frame contains. An
        # object the smoke hides has no geometry to splat, yet the fusion target
        # takes max(Y_vis, Y_ir) and therefore does contain it. With this on, the
        # luminance channel is handed back to that same rule at the very end,
        # while the chroma -- and the geometry that makes edges crisp -- stays
        # from the render.
        self.y_hard_fuse = bool(y_hard_fuse)
        self._ir_mid = None
        self._ir_mask = None
        self._vis_mid = None
        self._ir_mid_rife = None
        if flow_src == 'rife':
            from .rife_flow import RifeFlow
            self.rife = RifeFlow(rife_onnx, scale=rife_scale)
        else:
            self.rife = None
        self.use_ifnet = bool(ifnet)
        self.ifnet_out = bool(ifnet_out)
        self.ifnet = IFNet() if self.use_ifnet else None
        self._ifnet_mask = None
        self._ifnet_cands = None
        # Endpoint-warp cache for the selection loss in train.py. Armed right
        # before a forward, filled once (the tau2 pass cannot overwrite it) and
        # cleared again, so no graph survives across iterations.
        self._warp_pair = None
        self._warp_pair_armed = False
        if warp_residual:
            self.res_head = nn.Sequential(
                nn.Conv2d(18, 64, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(32, 3, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.res_head[-1].weight)
            nn.init.zeros_(self.res_head[-1].bias)

        # ---- Endpoint alpha-router (the ghosting fix) ----
        # Replaces the constant 0.5 blend of the two endpoint warps with a
        # per-pixel decision. Zero-init + zero bias => alpha = 0.5 at step 0,
        # so the model starts exactly at the old warpT base and can only move
        # away from it by lowering the loss.
        self.alpha_router = bool(alpha_router)
        self._ar_cache = None
        self._mask_map = None
        if self.alpha_router:
            self.ar_head = nn.Sequential(
                nn.Conv2d(6, 48, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(48, 24, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(24, 1, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.ar_head[-1].weight)
            nn.init.zeros_(self.ar_head[-1].bias)

        # ---- Layer-assignment mask router ----
        # Replaces the constant 0.5 blend with a per-pixel LAYER decision:
        #   wv = m*w0 + (1-m)*wn ,  wi = m*i0 + (1-m)*inn
        # m is supervised from the GT middle frame at train time (see
        # FusionLoss.lambda_mask) and predicted from the endpoints at test time.
        # Zero-init last layer => m = 0.5 at step 0 => bit-identical to warpT.
        self.mask_router = bool(mask_router)
        # one-hot forward pass for the layer choice (see patch_r44.py)
        self.mask_ste = bool(mask_ste)
        self.mask_smooth = int(mask_smooth)
        # chroma taken from the visibility-selected warp, not predicted
        self.chroma_from_base = bool(chroma_from_base)
        if self.mask_router:
            # Trunk runs at half resolution (the OOM fix), but it now emits a
            # 8-ch FEATURE instead of a decision. The decision is taken at
            # full resolution by mask_refine.
            self.mask_head = nn.Sequential(
                nn.Conv2d(8, 32, 3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(32, 32, 3, padding=2, dilation=2),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(32, 32, 3, padding=4, dilation=4),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(32, 8, 3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
            )
            # Deliberately narrow: the trunk already carries broad context, so
            # the refine stage only needs the trunk feature plus the full-res
            # evidence that distinguishes the two layers (yv0, yvN, dg).
            # 19->8->1 keeps the added activation at ~20 MB/batch; 24->16->1
            # OOMed with only ~200 MB of headroom on an 11 GB card.
            self.mask_refine = nn.Sequential(
                nn.Conv2d(8 + 3, 4, 3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(4, 1, 3, padding=1),
            )
            nn.init.zeros_(self.mask_refine[-1].weight)
            nn.init.zeros_(self.mask_refine[-1].bias)

        # ---- Per-Gaussian opacity head (ghosting fix) ----
        # 渲染器是 Σ(w·c)/Σw 的加权平均：任一像素会被 5~9 个高斯平均，车体
        # 边缘必然被路面颜色稀释成"半透明"。给每个高斯一个可学的不透明度 α，
        # 渲染时用 α^k 作权重，等价于对"谁该主导这个像素"做 soft-argmax，
        # 平均退化为选择。末层 zero-init + bias=alpha_bias -> 初始 α≈0.98，
        # 第 0 步与旧 pipeline（opacity≡1）几乎等价。
        self.shape_scale = float(shape_scale)
        self.opacity_head = opacity_head
        self.alpha_pow = float(alpha_pow)
        self.alpha_bias = float(alpha_bias)
        self._alpha_half = None   # regularizer, set during rendering
        self._alpha_mean = None
        self._alpha_regs = []     # reset every forward()
        if opacity_head:
            self.conv_opacity = nn.Sequential(
                nn.Conv2d(self.gau_feats + 1, self.gau_feats, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(self.gau_feats, self.gau_feats // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(self.gau_feats // 2, 1, kernel_size=1),
            )
            last_op = self.conv_opacity[-1]
            nn.init.zeros_(last_op.weight)
            # NOTE: bias stays 0. alpha_bias is added at use time
            # (sigmoid(logit + alpha_bias)), so initialising the bias to
            # alpha_bias too would double-count it (sigmoid(8)=0.9997 instead
            # of 0.982) and freeze the head at saturation.
            nn.init.zeros_(last_op.bias)

        self.alpha_composite = bool(alpha_composite)
        self.depth_head = bool(depth_head)
        self._depth_mean = None
        if depth_head:
            # Same trunk as conv_opacity, one output channel. Zero-init last
            # layer => every Gaussian starts at depth 0, so the composite is
            # order-agnostic until reconstruction loss asks for an ordering.
            self.conv_depth = nn.Sequential(
                nn.Conv2d(self.gau_feats + 1, self.gau_feats, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(self.gau_feats, self.gau_feats // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(self.gau_feats // 2, 1, kernel_size=1),
            )
            nn.init.zeros_(self.conv_depth[-1].weight)
            nn.init.zeros_(self.conv_depth[-1].bias)

        # Full-resolution color head (inference-only switch full_res_color=True).
        # Operates on F_tau at full res (before PixelUnshuffle) to preserve small
        # moving-object details that the coarse ps grid averages away.
        self.conv_color_full = nn.Sequential(
            nn.Conv2d(n_feats + 1, n_feats, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, n_feats // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats // 2, 3, kernel_size=1),
        )

        # --- τ conditioning for Gaussian head (FiLM modulation) ---
        self.tau_embed = SinusoidalPosEmb(64)
        self.tau_film = nn.Sequential(
            nn.Linear(64, self.gau_feats),
            nn.GELU(),
            nn.Linear(self.gau_feats, self.gau_feats * 2),  # γ and β for FiLM
        )

        # Pre-defined Gaussian covariance dictionary (730 templates)
        cho1 = torch.tensor([0, 0.41, 0.62, 0.98, 1.13, 1.29, 1.64, 1.85, 2.36])
        cho2 = torch.tensor([-0.86, -0.36, -0.16, 0.19, 0.34, 0.49, 0.84, 1.04, 1.54])
        cho3 = torch.tensor([0, 0.33, 0.53, 0.88, 1.03, 1.18, 1.53, 1.73, 2.23])
        gau_dict = torch.tensor(list(product(cho1.tolist(), cho2.tolist(), cho3.tolist())))
        gau_dict = torch.cat((gau_dict, torch.zeros(1, 3)), dim=0)  # [730, 3]
        self.register_buffer('gau_dict', gau_dict)

        num_prior_kernels = self.gau_dict.shape[0]

        # CRA (Covariance Resampling Alignment) projection.
        # Input : [Sigma_0, Sigma_N, tau] = 3 + 3 + 1 = 7 dims
        # Output: logits over the Covariance Prior Bank (K = 730)
        self.cra_projection = nn.Linear(3 * 2 + 1, num_prior_kernels)
        # 协方差字典选择的温度。
        # 原实现 `softmax(similarity, dim=0)` 没有温度：similarity 的尺度很小，
        # 730 个先验基的权重近乎均匀/坍缩到全零基 → 协方差恒为 0 →
        # 半径被 min_std 锁死（所有高斯一样大），边缘细节被平均掉。
        # 改用余弦相似度 + 可学习温度，让每个高斯真正选出不同的先验。
        # DEAD_HEADS_FROZEN: 这两个头在当前配置下不进计算图（grad is None），
        # DDP(static_graph=True) 要求所有注册参数都参与图 -> 冻结它们。
        for _dead in (getattr(self, 'conv_offset', None),
                     getattr(self, 'conv_color_full', None)):
            if _dead is not None:
                for _p in _dead.parameters():
                    _p.requires_grad_(False)
        self.cov_temperature = nn.Parameter(torch.tensor(float(cov_temperature)))
        self.cra_temperature = nn.Parameter(torch.tensor(float(cra_temperature)))
        # 温度<=0 时走 legacy 分支，这两个 Parameter 根本不会被引用 -> 无梯度
        # -> DDP 启动即报错。关掉时冻结它们。
        if float(cov_temperature) <= 0:
            self.cov_temperature.requires_grad_(False)
        if float(cra_temperature) <= 0:
            self.cra_temperature.requires_grad_(False)
        # sigmoid(logits - color_shift): 2.0 = legacy bias, 0.0 = neutral.
        self.color_shift = float(os.environ.get('OVERFIT_COLOR_SHIFT',
                                             str(color_shift)))
        # 高斯标准差下限（输出像素）。默认 0.85/1.0 与 2px 网格间距相比过大，
        # 每个高斯会覆盖约 3 倍间距 -> 过度重叠 -> 糊。可调以测试更锐的方案。
        self.min_std_base = float(os.environ.get('OVERFIT_MIN_STD_BASE',
                                             str(min_std_base)))
        # 全局协方差缩放（可学习）：让模型自行决定高斯该多大
        self.cov_scale = nn.Parameter(torch.tensor(
            float(os.environ.get('OVERFIT_COV_SCALE_INIT', '1.0'))))
        self.background = None  # Lazy init on correct device
        self._temporal_reg_loss = None
        self._temporal_stats = {}
        # Step 4c wrote into the dict that Step 6 just replaced; re-state it so
        # the trainer can watch what the fused-domain flow actually is.
        if self.flow_on_fused and self._ep_pair is not None:
            self._temporal_stats['flow_on_fused'] = 1.0
            self._temporal_stats['flow_fused_abs'] = getattr(
                self, '_flow_fused_abs', 0.0)
        self._aux_outputs = {}
        
        # =======================================================
        # 新增：Motion-Aware Adaptive Offset Window (AOW) 依据原文重写
        # =======================================================
        # 1. 预设 10 个离散的窗口大小 (原文：S_win = {1, 2, ..., 10})
        # 注意：这里的 1 到 10 指的是像素级别。为了方便后续与 tanh() 结合，
        # 我们可能需要调整它的尺度，但为了严谨复现，先保留 1-10。
        window_sizes = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        # 必须变成 [1, 10, 1, 1] 方便后面直接做张量广播乘法
        self.register_buffer('window_bank', window_sizes.view(1, -1, 1, 1))
        
        # 2. 注册基于 SIREN 的打分网络
        # 假设你的特征维度 n_feats = 64
        self.window_scorer = MotionAwareWindowScorer(in_channels=self.n_feats, num_windows=10)

    def _expand_tau(self, tau, bs, device):
        if tau is None:
            return None
        if not isinstance(tau, torch.Tensor):
            return torch.full((bs,), float(tau), device=device)
        if tau.dim() == 0:
            return tau.to(device).reshape(1).expand(bs)
        return tau.to(device).reshape(-1)

    def encode(self, vis, ir):
        """
        Encode visible and infrared images through dual-branch encoder.

        Args:
            vis: Visible image [B, 3, H, W].
            ir: Infrared image [B, 3, H, W].

        Returns:
            feat_vis: Visible features [B, n_feats, H, W].
            feat_ir: Infrared features [B, n_feats, H, W].
        """
        # Separate heads
        f_vis = self.head_vis(vis)  # [B, 64, H, W]
        f_ir = self.head_ir(ir)    # [B, 64, H, W]

        # Shared body
        feat_vis = self.encoder_body(f_vis)      # [B, 64, H, W]
        feat_ir = self.encoder_body_ir(f_ir)    # [B, 64, H, W]

        return feat_vis, feat_ir

    def _make_gaussian_features(self, feat, scale_h, scale_w, tau=None, dense_mode='auto'):
        """Convert dense feature maps into per-Gaussian latent vectors."""
        feat = feat.float()
        bs, C, fh, fw = feat.shape

        # PixelUnshuffle to get richer per-point features.
        # For scale=1 this keeps the original compact point set. For SR rendering
        # (scale>1), the compact fh/2 × fw/2 grid becomes too sparse in the HR
        # canvas and produces periodic low-coverage gaps. Densify to one Gaussian
        # per LR pixel for scale>1 to avoid grid-like holes between samples.
        feat_ps = self.ps(feat)  # [B, C*4, fh/2, fw/2] = [B, gau_feats, fh/2, fw/2]

        # τ FiLM modulation: condition Gaussian features on temporal position
        tau_t = self._expand_tau(tau, bs, feat.device)
        if tau_t is not None:
            tau_emb = self.tau_embed(tau_t.float())                 # [B, 64]
            film_params = self.tau_film(tau_emb)                    # [B, 2*gau_feats]
            gamma = film_params[:, :self.gau_feats].unsqueeze(-1).unsqueeze(-1) + 1.0
            beta = film_params[:, self.gau_feats:].unsqueeze(-1).unsqueeze(-1)
            feat_ps = gamma * feat_ps + beta

        dense_sr_render = dense_mode in ('full', 'vertical') or max(scale_h, scale_w) > 1.0
        if dense_mode == 'vertical':
            feat_ps = F.interpolate(feat_ps, size=(fh, feat_ps.shape[-1]), mode='nearest')
        elif dense_sr_render:
            feat_ps = F.interpolate(feat_ps, size=(fh, fw), mode='nearest')

        return feat_ps, dense_sr_render

    def _predict_gaussian_params(self, feat_ps, tau=None):
        """Predict color, covariance, and local offset for each Gaussian."""
        bs = feat_ps.shape[0]
        ps_h, ps_w = feat_ps.shape[2], feat_ps.shape[3]
        n_gaussians = ps_h * ps_w

        # Reshape: [B, gau_feats, ps_h, ps_w] -> [B*ps_h*ps_w, gau_feats]
        feat_flat = feat_ps.permute(0, 2, 3, 1).reshape(bs * n_gaussians, self.gau_feats)

        tau_t = self._expand_tau(tau, bs, feat_ps.device)
        if tau_t is None:
            tau_channel = feat_ps.new_zeros(bs, 1, ps_h, ps_w)
        else:
            tau_channel = tau_t.to(device=feat_ps.device, dtype=feat_ps.dtype).view(bs, 1, 1, 1)
            tau_channel = tau_channel.expand(-1, 1, ps_h, ps_w)
        param_feat = torch.cat([feat_ps, tau_channel], dim=1)

        # Color (sigmoid with -2 shift: init at sigmoid(-2)≈0.12, below typical targets)
        # Forces gradient to push UP (away from sigmoid saturation at 0)
        color_map = self.conv_color(param_feat)
        color_all = torch.sigmoid(
            color_map.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 3) - self.color_shift
        )

        # Covariance via dictionary (same mechanism as ContinuousSR)
        # Detach features to prevent encoder side-effects on covariance
        para_feat = self.leaky_relu(feat_ps.detach())
        para_conv = self.conv1(para_feat)  # [B, cov_dim, ps_h, ps_w]
        para_flat = para_conv.permute(0, 2, 3, 1).reshape(bs * n_gaussians, self.cov_dim)

        temp = float(self.cov_temperature)
        if temp <= 0:
            vector = self.mlp_vector(self.gau_dict)
            similarity = vector @ para_flat.t()
            weights = torch.softmax(similarity, dim=0)  # [730, B*n_gaussians]
        else:
            vector = F.normalize(self.mlp_vector(self.gau_dict), dim=1)  # [730, cov_dim]
            feat_n = F.normalize(para_flat, dim=1)
            similarity = vector @ feat_n.t()  # 余弦 ∈ [-1,1]
            # 对先验字典的打分权重（带温度，避免权重均匀 → 协方差恒定）
            weights = torch.softmax(similarity * temp, dim=0)  # [730, B*n_gaussians]
        # 转置并 reshape 为 [B, n_gaussians, 730] 以便后续 CRAM 拼接
        kernel_weights = weights.t().reshape(bs, n_gaussians, -1)

        cov_all = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3) * self.cov_scale
        # ==========================================
        # 运动感知自适应偏移 (Motion-Aware Offset)
        # ==========================================
        # 计算基础偏移方向 [-1, 1]
        offset_map = torch.tanh(self.conv_offset(param_feat))
        base_offset_flat = offset_map.permute(0, 2, 3, 1).reshape(bs * n_gaussians, 2) # [B*n_gaussians, 2]
        # 将其还原为空间维度以便与 w_map 对齐
        base_offset = base_offset_flat.view(bs, ps_h, ps_w, 2).permute(0, 3, 1, 2) # [B, 2, ps_h, ps_w]
        # 引入外层计算好的共享窗口 W_map
        if hasattr(self, 'current_w_map') and self.current_w_map is not None:
            w_map = self.current_w_map # [B, 1, H, W]
            
            # 如果 feat_ps 被下采样过（比如 PixelUnshuffle），需要对齐空间分辨率
            if w_map.shape[-2:] != (ps_h, ps_w):
                w_map_aligned = F.interpolate(w_map, size=(ps_h, ps_w), mode='nearest')
            else:
                w_map_aligned = w_map
            
            # 核心公式：Δ𝜇𝑡 = Δ𝜇𝑡 ⊙ 𝑊𝑚𝑎𝑝
            final_offset = base_offset * w_map_aligned
        else:
            # 兼容没有 W_map 的情况（或老版本）
            final_offset = base_offset
        
        offset_all = final_offset.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 2)
        return {
            'color': color_all,
            'kernel_weights': kernel_weights, # 新增：返回分布权重
            'cov': cov_all, # 保留给老式渲染路径使用
            'offset': offset_all,
            'ps_h': ps_h,
            'ps_w': ps_w,
            'n_gaussians': n_gaussians,
        }

    def _base_xyz(self, offset_all, ps_h, ps_w, H, W):
        bs = offset_all.shape[0]
        coords = get_coord(ps_h, ps_w).to(offset_all.device)
        coords = coords.unsqueeze(0).expand(bs, -1, -1)
        xyz_x = coords[:, :, 0:1] + 2 * offset_all[:, :, 0:1] / ps_w - 1 / W
        xyz_y = coords[:, :, 1:2] + 2 * offset_all[:, :, 1:2] / ps_h - 1 / H
        return torch.cat((xyz_x, xyz_y), dim=2)

    def _flow_to_gaussian_grid(self, flow, ps_h, ps_w):
        """Downsample flow to the Gaussian (ps) grid -> [B, N, 2] pixel units."""
        flow_ps = F.interpolate(flow, size=(ps_h, ps_w), mode='bilinear', align_corners=True)
        return flow_ps.permute(0, 2, 3, 1).reshape(flow.shape[0], ps_h * ps_w, 2)

    def _compute_fb_confidence(self, flow_01, flow_10):
        """Forward-backward consistency confidence for both directions.

        Returns (conf_0, conf_1) in [conf_floor, 1]; high = reliable.
        """
        flow_10_at_1 = flow_warp(flow_10, flow_01)
        flow_01_at_0 = flow_warp(flow_01, flow_10)
        cons_0 = torch.norm(flow_01 + flow_10_at_1, dim=1, keepdim=True)
        cons_1 = torch.norm(flow_10 + flow_01_at_0, dim=1, keepdim=True)
        sigma = max(float(self.fb_confidence_scale), 1e-6)
        conf_floor = float(self.fb_confidence_floor)
        conf_0 = torch.exp(-cons_0 / sigma).clamp(conf_floor, 1.0)
        conf_1 = torch.exp(-cons_1 / sigma).clamp(conf_floor, 1.0)
        return conf_0, conf_1

    def _apply_flow_motion(self, xyz, flow, tau_weight, ps_h, ps_w, res=None):
        """Displace Gaussian centers by tau-scaled flow (in normalized coords).

        xyz is in [-1,1] normalized coords; flow is in pixels. We convert the
        displacement to normalized units using the ps grid resolution.

        `res` is the optional learned correction [B, 2, H, W] added to the
        tau-scaled displacement, matching ResidualFlowHead's convention.
        """
        flow_flat = self._flow_to_gaussian_grid(flow, ps_h, ps_w)   # [B, N, 2] px
        if not isinstance(tau_weight, torch.Tensor):
            tau_weight = torch.tensor(tau_weight, device=xyz.device, dtype=xyz.dtype)
        tau_weight = tau_weight.to(device=xyz.device, dtype=xyz.dtype).view(-1, 1, 1)
        flow_h, flow_w = flow.shape[2], flow.shape[3]
        if res is not None:
            res_flat = self._flow_to_gaussian_grid(res, ps_h, ps_w)
            flow_flat = tau_weight * flow_flat + res_flat
            tau_weight = 1.0
        disp_x = 2 * tau_weight * flow_flat[:, :, 0:1] / flow_w
        disp_y = 2 * tau_weight * flow_flat[:, :, 1:2] / flow_h
        return xyz + torch.cat((disp_x, disp_y), dim=2)

    def _confidence_to_gaussian_grid(self, confidence, ps_h, ps_w):
        conf_ps = F.interpolate(confidence, size=(ps_h, ps_w), mode='bilinear', align_corners=True)
        return conf_ps.permute(0, 2, 3, 1).reshape(confidence.shape[0], ps_h * ps_w, 1)

    def _flow_displacement_to_xyz(self, flow, tau_weight, ps_h, ps_w, H, W):
        """Flow-driven Gaussian displacement -> normalized coords delta."""
        flow_flat = self._flow_to_gaussian_grid(flow, ps_h, ps_w)   # [B,N,2] px
        if not isinstance(tau_weight, torch.Tensor):
            tau_weight = torch.tensor(tau_weight, device=flow.device, dtype=flow.dtype)
        tau_weight = tau_weight.to(device=flow.device, dtype=flow.dtype).view(-1, 1, 1)
        # Convert pixel displacement to normalized [-1,1] delta (grid spacing ~ 2/ps).
        disp_x = 2 * tau_weight * flow_flat[:, :, 0:1] / ps_w
        disp_y = 2 * tau_weight * flow_flat[:, :, 1:2] / ps_h
        return torch.cat((disp_x, disp_y), dim=2)

    def _predict_color_offset(self, feat_ps, tau):
        """
        Predict color / offset directly from the intermediate-time feature F_tau.

        Color : C_rgb,tau = H_c(F_tau, tau)
        Offset: dmu_tau   = tanh(H_mu(F_tau, tau)) ⊙ W_map   (AOW-adjusted)

        Returns dict: color [B, N, 3], offset [B, N, 2], ps_h, ps_w, n_gaussians.
        """
        bs, _, ps_h, ps_w = feat_ps.shape
        n_gaussians = ps_h * ps_w

        tau_t = self._expand_tau(tau, bs, feat_ps.device)
        if tau_t is None:
            tau_t = feat_ps.new_zeros(bs)
        tau_channel = tau_t.to(dtype=feat_ps.dtype).view(bs, 1, 1, 1).expand(-1, 1, ps_h, ps_w)
        param_feat = torch.cat([feat_ps, tau_channel], dim=1)

        # ---- Color ----
        color_map = self.conv_color(param_feat)
        color = torch.sigmoid(
            color_map.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 3) - self.color_shift
        )

        # ---- Initial offset (tanh in [-1, 1]) ----
        offset_map = torch.tanh(self.conv_offset(param_feat))

        # ---- Adaptive Offset Window (AOW): dmu = dmu_tilde ⊙ W_map ----
        if hasattr(self, 'current_w_map') and self.current_w_map is not None:
            w_map = self.current_w_map  # [B, 1, H, W]
            if w_map.shape[-2:] != (ps_h, ps_w):
                w_map = F.interpolate(w_map, size=(ps_h, ps_w), mode='nearest')
            offset_map = offset_map * w_map

        offset = offset_map.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 2)

        # ---- Per-Gaussian opacity (alpha) ----
        # sigmoid(logit + bias); zero-init head means logit==0 at step 0.
        if self.opacity_head:
            op_map = self.conv_opacity(param_feat)          # [B, 1, ps_h, ps_w]
            opacity = torch.sigmoid(op_map + self.alpha_bias)
            opacity = opacity.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 1)
        else:
            opacity = torch.ones(bs, n_gaussians, 1,
                                 device=feat_ps.device, dtype=feat_ps.dtype)

        # Per-Gaussian depth used only for occlusion ordering in the
        # compositing renderer. None => constant depth (index order).
        if self.depth_head:
            dep_map = self.conv_depth(param_feat)           # [B, 1, ps_h, ps_w]
            depth = dep_map.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 1)
        else:
            depth = None

        return {
            'color': color,
            'offset': offset,
            'opacity': opacity,
            'depth': depth,
            'ps_h': ps_h,
            'ps_w': ps_w,
            'n_gaussians': n_gaussians,
        }

    def _predict_endpoint_covariance(self, feat_ps):
        """
        Predict endpoint covariance from an anchor feature (F_0 or F_N) via the
        Covariance Prior Bank (CPB).

        Returns (covariance [B, N, 3], kernel_weights [B, N, K]).
        """
        bs, _, ps_h, ps_w = feat_ps.shape
        n_gaussians = ps_h * ps_w

        para_feat = self.leaky_relu(feat_ps.detach())
        para_conv = self.conv1(para_feat)  # [B, cov_dim, ps_h, ps_w]
        para_flat = para_conv.permute(0, 2, 3, 1).reshape(bs * n_gaussians, self.cov_dim)

        temp = float(self.cov_temperature)
        if temp <= 0:
            # 旧行为（基线）：raw 点积、无温度 → 字典权重近乎均匀 → 协方差坍缩
            vector = self.mlp_vector(self.gau_dict)
            similarity = vector @ para_flat.t()
            weights = torch.softmax(similarity, dim=0)
        else:
            vector = F.normalize(self.mlp_vector(self.gau_dict), dim=1)   # [K, cov_dim]
            feat_n = F.normalize(para_flat, dim=1)                        # [B*N, cov_dim]
            similarity = vector @ feat_n.t()                              # 余弦 ∈ [-1,1]
            weights = torch.softmax(similarity * temp, dim=0)             # [K, B*n_gaussians]

        kernel_weights = weights.t().reshape(bs, n_gaussians, -1)  # [B, N, K]
        covariance = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3) * self.cov_scale  # [B, N, 3]
        return covariance, kernel_weights

    def _cra_resample_covariance(self, cov_0, cov_N, tau):
        """
        CRA (Covariance Resampling Alignment).

        E_tau     = P([Sigma_0, Sigma_N, tau])       # projection -> logits [B, N, K]
        w_tau     = Softmax(E_tau)
        Sigma_tau = sum_k w_tau,k * Sigma_k_prior    # weighted prior recombination

        Returns (cov_tau [B, N, 3], weights [B, N, K]).
        """
        bs, n_gaussians, _ = cov_0.shape

        tau_t = self._expand_tau(tau, bs, cov_0.device)
        if tau_t is None:
            tau_t = cov_0.new_zeros(bs)
        tau_expand = tau_t.to(dtype=cov_0.dtype).view(bs, 1, 1).expand(bs, n_gaussians, 1)

        cra_input = torch.cat([cov_0, cov_N, tau_expand], dim=-1)  # [B, N, 7]

        logits = self.cra_projection(cra_input)                     # [B, N, K]
        cra_temp = float(self.cra_temperature)
        if cra_temp <= 0:
            weights = torch.softmax(logits, dim=-1)                 # [B, N, K]（旧行为）
        else:
            weights = torch.softmax(logits * cra_temp, dim=-1)      # [B, N, K]
        cov_tau = weights @ self.gau_dict.to(dtype=weights.dtype) * self.cov_scale   # [B, N, 3]

        return cov_tau, weights

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def _render_gaussian_params(self, color_all, cov_all, xyz_all, opacity_all,
                                scale_h, scale_w, H, W, dense_sr_render,
                                debug_tag='gaussian', alpha_pow=1.0,
                                depth_all=None):
        """Rasterize already-positioned Gaussian parameters.

        `alpha_pow` sharpens the per-Gaussian opacity used as the rasterization
        weight: w_i <- opacity_i ** alpha_pow. K=1 reproduces the old behaviour
        (weights are the raw opacities, which used to be a constant 1, so every
        overlapping Gaussian contributed equally -- the source of the
        semi-transparent smear at object boundaries). K>1 turns the weighted
        average into a soft-argmax over the contributors.
        """
        bs, n_gaussians = color_all.shape[:2]

        # Rasterize per batch. A fresh local background avoids caching an
        # inference-mode tensor (which would break training backward later).
        background = torch.zeros(3, device=color_all.device, dtype=color_all.dtype)

        tile_bounds = (
            (W + self.BLOCK_W - 1) // self.BLOCK_W,
            (H + self.BLOCK_H - 1) // self.BLOCK_H,
            1,
        )

        # Sharpened rasterization weight. Detached scalar used to keep the
        # low-coverage test comparable with the old (unsharpened) scale.
        if alpha_pow != 1.0:
            op_w_all = opacity_all.clamp_min(1e-4) ** alpha_pow
        else:
            op_w_all = opacity_all
        with torch.no_grad():
            a_ref = float(op_w_all.mean().clamp_min(1e-6))

        pred = []
        for i in range(bs):
            color_i = color_all[i]    # [n_gaussians, 3]
            cov_i = cov_all[i]        # [n_gaussians, 3]
            xyz = xyz_all[i]          # [n_gaussians, 2]
            opacity = op_w_all[i]     # [n_gaussians, 1] (already sharpened)

            # Scale covariance. 高斯的标准差下限（输出像素）。
            # dense 模式下高斯数量是 4 倍、位置更密，但把下限从 0.85/1.0 降到
            # 0.5/0.5 会让单高斯变小、盖不满像素（实测 coverage_low_frac
            # 从 0.25% 升到 42%），反而更糊。这里两种模式用同一下限。
            min_std_w = max(self.min_std_base, 0.5 * scale_w)
            min_std_h = max(self.min_std_base * 1.18, 0.5 * scale_h)
            L11 = cov_i[:, 0] * scale_w / 2.0 + min_std_w
            L21 = cov_i[:, 1] * scale_h / 2.0
            L22 = cov_i[:, 2] * scale_h / 2.0 + min_std_h
            if self.shape_scale != 1.0:
                # Global kernel-shrink knob. Note min_std_base alone cannot
                # shrink anything: it is floored by 0.5*scale above, so the
                # 0.5*scale term dominates at scale=1 and sweeping the config
                # value changes nothing (verified: 0.5/0.35/0.25 are identical).
                L11 = L11 * self.shape_scale
                L21 = L21 * self.shape_scale
                L22 = L22 * self.shape_scale
            weighted_cholesky = torch.stack([L11, L21, L22], dim=1)

            # Project and rasterize
            xys, depths, radii, conics, num_tiles_hit = project_gaussians_2d(
                xyz, weighted_cholesky, H, W, tile_bounds
            )
            # ---- Occlusion-aware path -------------------------------
            # Front-to-back alpha compositing. With background=0 the kernel
            # returns comp = sum(a*T*c) and alpha = 1 - prod(1-a) = sum(a*T),
            # so comp/alpha is the transmittance-weighted average: the front
            # Gaussian dominates, the ones behind it fade out. This is what
            # lets a car Gaussian occlude the road instead of being averaged
            # with it (the semi-transparent body).
            if self.alpha_composite:
                dep_in = depths
                if depth_all is not None:
                    dep_in = depth_all[i].reshape(-1, 1).to(depths.dtype)
                comp, a_comp = rasterize_gaussians(
                    xys, dep_in, radii, conics, num_tiles_hit,
                    color_i, opacity, H, W,
                    self.BLOCK_H, self.BLOCK_W,
                    background=background, return_alpha=True
                )
                if a_comp.dim() == 2:
                    a_comp = a_comp.unsqueeze(-1)
                out_w = a_comp
                out_img = (comp / out_w.clamp(min=1e-6))
                out_img = out_img.permute(2, 0, 1).unsqueeze(0)   # [1, 3, H, W]
            else:
                # Rasterize color (numerator)
                out_rgb = rasterize_gaussians_sum(
                    xys, depths, radii, conics, num_tiles_hit,
                    color_i, opacity, H, W,
                    self.BLOCK_H, self.BLOCK_W,
                    background=background, return_alpha=False
                )
                # Rasterize weights (denominator) for normalization
                ones_color = torch.ones_like(color_i)
                out_w = rasterize_gaussians_sum(
                    xys, depths, radii, conics, num_tiles_hit,
                    ones_color, opacity, H, W,
                    self.BLOCK_H, self.BLOCK_W,
                    background=background, return_alpha=False
                )
                # Normalized output. Motion-shifted Gaussians can leave thin
                # low-coverage rows; avoid turning those rows into hard black
                # lines.
                out_img = out_rgb / out_w.clamp(min=1e-6)
                out_img = out_img.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
            # Coverage is the sharpened weight sum; divide by the mean sharpening
            # factor so the 0.25 threshold keeps the same meaning as before.
            coverage = (out_w[..., :1].permute(2, 0, 1).unsqueeze(0)
                        / a_ref).clamp(0.0, 1.0)
            low_coverage = coverage < 0.25
            if low_coverage.any():
                pooled_num = F.avg_pool2d(out_img * coverage, kernel_size=5, stride=1, padding=2)
                pooled_den = F.avg_pool2d(coverage, kernel_size=5, stride=1, padding=2)
                filled = pooled_num / pooled_den.clamp(min=1e-6)
                out_img = torch.where(low_coverage, filled, out_img)
            pred.append(out_img)

            # Store debug stats (first batch item only)
            if i == 0:
                self._debug_stats = {
                    'render_mode_motion': float(debug_tag == 'motion'),
                    'radii_min': radii.min().item(),
                    'radii_max': radii.max().item(),
                    'radii_zero_frac': (radii == 0).float().mean().item(),
                    'cholesky_L11_min': weighted_cholesky[:, 0].min().item(),
                    'cholesky_L11_max': weighted_cholesky[:, 0].max().item(),
                    'cholesky_L22_min': weighted_cholesky[:, 2].min().item(),
                    'cholesky_L22_max': weighted_cholesky[:, 2].max().item(),
                    'color_mean': color_i.mean().item(),
                    'opacity_mean': opacity.mean().item(),
                    'coverage_min': coverage.min().item(),
                    'coverage_low_frac': low_coverage.float().mean().item(),
                    'n_gaussians': n_gaussians,
                    'dense_sr_render': float(dense_sr_render),
                }

        # ---- Opacity binarization regularizer (differentiable) ----
        # 4a(1-a) peaks at a=0.5 and vanishes at 0/1: penalises "in-between"
        # Gaussians, which are exactly the ones that make an object look
        # transparent. Computed on the RAW opacity (not the sharpened weight)
        # so the gradient reaches the head unattenuated.
        if self.opacity_head:
            a = opacity_all.clamp(0.0, 1.0)
            self._alpha_regs.append((4.0 * a * (1.0 - a)).mean())
            with torch.no_grad():
                self._alpha_half = ((a > 0.15) & (a < 0.85)).float().mean().item()
                self._alpha_mean = a.mean().item()

        return torch.cat(pred, dim=0)  # [B, 3, H, W]

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def _render_gaussians(self, feat, scale_h, scale_w, lr_h, lr_w, tau=None):
        """
        Original feature-blending Gaussian rendering path with optional τ FiLM.
        """
        H = round(lr_h * scale_h)
        W = round(lr_w * scale_w)
        feat_ps, dense_sr_render = self._make_gaussian_features(feat, scale_h, scale_w, tau=tau)
        params = self._predict_gaussian_params(feat_ps, tau=tau)
        xyz = self._base_xyz(params['offset'], params['ps_h'], params['ps_w'], H, W)
        opacity = torch.ones(
            params['color'].shape[0], params['n_gaussians'], 1,
            device=params['color'].device, dtype=params['color'].dtype
        )
        return self._render_gaussian_params(
            params['color'], params['cov'], xyz, opacity,
            scale_h, scale_w, H, W, dense_sr_render, debug_tag='blend'
        )

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type='cuda')
    def _render_motion_gaussians(self, feat_fused_0, feat_fused_N, flow_01, flow_10,
                                scale_h, scale_w, lr_h, lr_w, tau,
                                feat_fused_tau=None, flow_res=None):
        """
        Paper-aligned Gaussian parameter generation.

        Branch A (color / offset):
            F_tau -> color_tau / offset_tau;  AOW scales the offset;
            mu_tau = grid + offset_tau.

        Branch B (covariance):
            F_0 -> Sigma_0,  F_N -> Sigma_N  (via Covariance Prior Bank);
            CRA(Sigma_0, Sigma_N, tau) -> Sigma_tau.

        Optical flow was already used to build F_tau; it is NOT applied to xyz here
        (no double motion compensation).

        `flow_res` is the optional learned correction [B, 4, H, W] from
        ResidualFlowHead; channels 0:2 correct the xyz displacement derived
        from frame 0 and 2:4 the one from frame N.
        """
        bs = feat_fused_tau.shape[0]
        device = feat_fused_tau.device
        H = round(lr_h * scale_h)
        W = round(lr_w * scale_w)

        tau_t = self._expand_tau(tau, bs, device)

        if feat_fused_tau is None:
            feat_fused_tau = 0.5 * (feat_fused_0 + feat_fused_N)

        if self.motion_force_dense or max(scale_h, scale_w) > 1.0:
            dense_mode = 'full'
        else:
            dense_mode = self.motion_dense_mode

        # ============================================================
        # Branch A: F_tau -> color_tau / offset_tau -> mu_tau = grid + offset
        # ============================================================
        feat_ps_tau, dense_tau = self._make_gaussian_features(
            feat_fused_tau, scale_h, scale_w,
            tau=tau_t,                 # real temporal hyper-parameter
            dense_mode=dense_mode,
        )
        if getattr(self, 'full_res_color', False) and getattr(self, 'full_res_color_trained', False):
            # Inference-only ablation: predict color on the full-res F_tau so small
            # moving objects are not averaged away by the PixelUnshuffle grid.
            tau_map = tau_t.to(dtype=feat_fused_tau.dtype).view(bs, 1, 1, 1)
            tau_map = tau_map.expand(-1, 1, feat_fused_tau.shape[2], feat_fused_tau.shape[3])
            param_feat_full = torch.cat([feat_fused_tau, tau_map], dim=1)
            color_map = self.conv_color_full(param_feat_full)          # [B, 3, H, W]
            color_tau = torch.sigmoid(
                color_map.permute(0, 2, 3, 1).reshape(bs, -1, 3) - 2.0
            )
            # offset still comes from the ps grid
            params_tau = self._predict_color_offset(feat_ps_tau, tau_t)
            ps_h, ps_w = params_tau['ps_h'], params_tau['ps_w']
            offset_tau = params_tau['offset']
            n_gaussians = ps_h * ps_w
            # Resample full-res color (H*W) onto the ps grid (ps_h*ps_w).
            color_grid = F.avg_pool2d(color_map, kernel_size=2, stride=2)   # [B, 3, ps_h, ps_w]
            if color_grid.shape[-2:] != (ps_h, ps_w):
                color_grid = F.interpolate(color_grid, size=(ps_h, ps_w), mode='bilinear', align_corners=False)
            color_tau = torch.sigmoid(color_grid.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 3) - self.color_shift)
        else:
            params_tau = self._predict_color_offset(feat_ps_tau, tau_t)
            ps_h, ps_w = params_tau['ps_h'], params_tau['ps_w']
            color_tau = params_tau['color']
            offset_tau = params_tau['offset']
            n_gaussians = params_tau['n_gaussians']

        if getattr(self, '_color_override', None) is not None:
            color_tau = self._color_override.to(
                dtype=color_tau.dtype, device=color_tau.device)

        # ---- Multi-scale shared offset head (FILM scheme C) ----
        # Override the single-shot tanh offset with a coarse-to-fine pyramid
        # accumulation on the same Gaussian feature feat_ps_tau, producing a
        # ps-grid pixel offset like the original head. AOW w_map gates only the
        # finest level's residual (coarse levels already span the full range).
        if self.multiscale_offset:
            tau_ch = tau_t.to(dtype=feat_ps_tau.dtype).view(bs, 1, 1, 1) \
                .expand(-1, 1, ps_h, ps_w)
            fine_mod = self.current_w_map if (
                hasattr(self, 'current_w_map') and self.current_w_map is not None
            ) else None
            off_ms = self.multiscale_offset_head(
                feat_ps_tau, tau_ch, fine_modulation=fine_mod)  # [B,2,ps_h,ps_w] px
            offset_tau = off_ms.permute(0, 2, 3, 1).reshape(bs, n_gaussians, 2)

        # Debug hook: swap in an externally supplied displacement field.
        if getattr(self, '_offset_override', None) is not None:
            offset_tau = self._offset_override.to(
                dtype=offset_tau.dtype, device=offset_tau.device)
        sc = float(getattr(self, '_offset_scale', 1.0))
        if sc != 1.0:
            offset_tau = offset_tau * sc

        # mu_tau = grid + Delta mu_tau (AOW-adjusted offset)
        # Optional flow-driven displacement (motion compensation): move Gaussian
        # centers to the intermediate position via tau-scaled optical flow.
        # Use forward-backward consistency to weight which endpoint's motion is
        # more reliable in occluded regions (motion + occlusion direct transfer).
        if getattr(self, 'flow_driven_xyz', False):
            xyz_base = self._base_xyz(offset_tau, ps_h, ps_w, H, W)
            # Displace from frame-0 and frame-N to time tau.
            res_0 = flow_res[:, 0:2] if flow_res is not None else None
            res_N = flow_res[:, 2:4] if flow_res is not None else None
            xyz_from_0 = self._apply_flow_motion(xyz_base, flow_01, tau_t, ps_h, ps_w,
                                                 res=res_0)
            xyz_from_N = self._apply_flow_motion(xyz_base, flow_10, 1.0 - tau_t, ps_h,
                                                 ps_w, res=res_N)
            # Forward-backward consistency confidence.
            conf_0, conf_N = self._compute_fb_confidence(flow_01, flow_10)
            conf0_grid = self._confidence_to_gaussian_grid(conf_0, ps_h, ps_w)
            confN_grid = self._confidence_to_gaussian_grid(conf_N, ps_h, ps_w)
            # Blend the two motion-compensated positions by confidence.
            pos_den = (conf0_grid + confN_grid).clamp_min(1e-6)
            pos_w0 = conf0_grid / pos_den
            pos_wN = confN_grid / pos_den
            xyz_tau = pos_w0 * xyz_from_0 + pos_wN * xyz_from_N
            # Also record motion stats for debugging.
            with torch.no_grad():
                self._temporal_stats['fb_conf0_mean'] = conf_0.mean().item()
                self._temporal_stats['fb_confN_mean'] = conf_N.mean().item()
        else:
            xyz_tau = self._base_xyz(offset_tau, ps_h, ps_w, H, W)

        # ============================================================
        # Branch B: endpoint covariance -> CRA -> Sigma_tau
        # ============================================================
        feat_ps_0, dense_0 = self._make_gaussian_features(
            feat_fused_0, scale_h, scale_w, tau=None, dense_mode=dense_mode,
        )
        feat_ps_N, dense_N = self._make_gaussian_features(
            feat_fused_N, scale_h, scale_w, tau=None, dense_mode=dense_mode,
        )
        cov_0, _ = self._predict_endpoint_covariance(feat_ps_0)
        cov_N, _ = self._predict_endpoint_covariance(feat_ps_N)

        cov_tau, cra_weights = self._cra_resample_covariance(cov_0, cov_N, tau_t)

        # ============================================================
        # Opacity: learned per-Gaussian alpha (ghosting fix). Falls back to
        # 1.0 (paper-aligned behaviour) when the head is disabled.
        # ============================================================
        if self.opacity_head and 'opacity' in params_tau:
            opacity = params_tau['opacity'].to(dtype=color_tau.dtype)
        else:
            opacity = torch.ones(
                bs, params_tau['n_gaussians'], 1,
                device=device, dtype=color_tau.dtype,
            )
        # Debug/ablation hook: optimise alpha as a free per-Gaussian variable to
        # test the mechanism independently of the conv head's ability to learn.
        if getattr(self, '_alpha_override', None) is not None:
            opacity = self._alpha_override.to(dtype=color_tau.dtype)

        if self.depth_head and 'depth' in params_tau and params_tau['depth'] is not None:
            depth_tau = params_tau['depth'].to(dtype=color_tau.dtype)
            with torch.no_grad():
                self._depth_mean = depth_tau.mean().item()
        else:
            depth_tau = None

        # ============================================================
        # Debug / monitoring stats
        # ============================================================
        with torch.no_grad():
            self._temporal_stats['tau_mean'] = tau_t.mean().item()
            self._temporal_stats['offset_abs_mean'] = offset_tau.abs().mean().item()
            self._temporal_stats['offset_abs_max'] = offset_tau.abs().max().item()
            if flow_01 is not None:
                with torch.no_grad():
                    try:
                        fl = self._flow_to_gaussian_grid(
                            flow_01 * tau_t.view(-1, 1, 1, 1).to(flow_01.dtype),
                            ps_h, ps_w)
                        # offset is in ps-grid cells (1 cell = 2 full-res px when
                        # the unshuffle factor is 2); report both raw and /2.
                        self._temporal_stats['offset_needed_raw'] = fl.abs().mean().item()
                        self._temporal_stats['offset_needed_half'] = (fl.abs().mean().item() / 2.0)
                    except Exception:
                        pass
            if hasattr(self, 'current_w_map') and self.current_w_map is not None:
                self._temporal_stats['aow_mean'] = self.current_w_map.mean().item()
                self._temporal_stats['aow_max'] = self.current_w_map.max().item()
            self._temporal_stats['cov0_mean'] = cov_0.mean().item()
            self._temporal_stats['covN_mean'] = cov_N.mean().item()
            self._temporal_stats['cov_tau_mean'] = cov_tau.mean().item()
            self._temporal_stats['cra_entropy'] = (
                -cra_weights * torch.log(cra_weights.clamp_min(1e-8))
            ).sum(dim=-1).mean().item()
            if self.opacity_head:
                self._temporal_stats['alpha_mean'] = opacity.mean().item()
                self._temporal_stats['alpha_min'] = opacity.min().item()
                self._temporal_stats['alpha_max'] = opacity.max().item()

        return self._render_gaussian_params(
            color_tau, cov_tau, xyz_tau, opacity,
            scale_h, scale_w, H, W,
            dense_tau or dense_0 or dense_N, debug_tag='motion',
            alpha_pow=self.alpha_pow, depth_all=depth_tau,
        )

    def arm_warp_pair(self):
        """Ask the next forward to cache the two FUSED endpoint candidates.

        Returns (c0, c1), both [B,1,H,W] luma, where
            c0 = max(Y(warp(V0)), warp(I0))   and   c1 = max(Y(warp(VN)), warp(IN))
        i.e. exactly the target's own fusion rule applied to each endpoint warp.
        Caching the plain visible warps instead (the first version) put the
        selection loss in direct conflict with the fusion objective: it pulled
        the output towards the visible-only warp and cost 4.65 dB of ->tgt.
        """
        self._warp_pair = None
        self._warp_pair_armed = True

    def get_warp_pair(self):
        return self._warp_pair

    def get_mask_map(self):
        return self._mask_map

    def clear_mask_map(self):
        self._mask_map = None

    def get_alpha_router(self):
        """(alpha, c0, c1) of the last forward, for the router supervision."""
        return self._ar_cache

    def clear_alpha_router(self):
        self._ar_cache = None

    @staticmethod
    def _luma(x):
        """BT.601 luma, [B,3,H,W] -> [B,1,H,W] (same rule as kornia)."""
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def compute_flow_res_sup(self, f_mid_0, f_mid_1, vis_gt):
        """Privileged supervision of the residual flow (training only).

        The residual head is supposed to correct the linear-motion assumption,
        but photometric self-supervision left it stuck at |res| ~ 0.8 px while
        the required correction is up to 6 px. The reason it never learned:
        the only gradient path was through a warp compared to a target that the
        fused average already matches well, so "don't move" was a local optimum.

        At training time the intermediate frame is known, so SpyNet can be run
        A -> middle and N -> middle directly. Those flows are ~30% more accurate
        than the half-flow (measured: 0.1133 vs 0.1628 motion RMSE), which makes
        the *target* for the residual exact and analytically available:

            flow_warp(A, -(t*flow_01 + res_0))  should equal  flow_warp(A, -F_Amid)
            =>  res_0 = F_Amid - t*flow_01
            =>  res_N = F_Nmid - (1-t)*flow_10

        Reliability is taken from the oracle warp's own photometric error, so
        pixels where even the privileged flow is wrong carry no weight.
        """
        if self._flow_cache is None or not self.residual_flow:
            return None
        flow_01, flow_10, flow_res, vis_0, vis_N, tau = self._flow_cache
        if flow_res is None:
            return None
        B = vis_0.shape[0]
        t = tau.to(vis_0.dtype).reshape(-1, 1, 1, 1)
        if t.numel() == 1:
            t = t.expand(B, 1, 1, 1)

        res_0 = flow_res[:, 0:2].to(vis_0.dtype)
        res_N = flow_res[:, 2:4].to(vis_N.dtype)
        if res_0.shape[-2:] != flow_01.shape[-2:]:
            res_0 = F.interpolate(res_0, size=flow_01.shape[-2:],
                                  mode='bilinear', align_corners=False)
            res_N = F.interpolate(res_N, size=flow_10.shape[-2:],
                                  mode='bilinear', align_corners=False)

        # flow_res already carries res_sign (applied at the head output), so
        # the target is the plain deviation from constant velocity.
        tgt_0 = (f_mid_0.to(vis_0.dtype) - t * flow_01)
        tgt_N = (f_mid_1.to(vis_N.dtype) - (1.0 - t) * flow_10)

        with torch.no_grad():
            w_a = flow_warp(vis_0, -f_mid_0.to(vis_0.dtype))
            w_n = flow_warp(vis_N, -f_mid_1.to(vis_N.dtype))
            e_a = (w_a - vis_gt).abs().mean(dim=1, keepdim=True)
            e_n = (w_n - vis_gt).abs().mean(dim=1, keepdim=True)
            g_a = torch.exp(-e_a / 0.05)
            g_n = torch.exp(-e_n / 0.05)
            mag_a = tgt_0.norm(dim=1, keepdim=True) / 6.0
            mag_n = tgt_N.norm(dim=1, keepdim=True) / 6.0
            # The frame average is dominated by slowly moving pixels, where a
            # zero residual already scores perfectly; that is why the head
            # stopped at a small constant in r46/r47. Weight by motion so the
            # object that actually needs the correction drives the fit.
            w_a = g_a * (1.0 + 8.0 * mag_a.clamp(0.0, 1.0))
            w_n = g_n * (1.0 + 8.0 * mag_n.clamp(0.0, 1.0))

        d_a = (res_0 - tgt_0).abs().mean(dim=1, keepdim=True) / 6.0
        d_n = (res_N - tgt_N).abs().mean(dim=1, keepdim=True) / 6.0
        num = (d_a * w_a).sum() + (d_n * w_n).sum()
        den = w_a.sum() + w_n.sum()
        self._flow_res_stats = {
            'res_mag': float(res_0.abs().mean() + res_N.abs().mean()),
            'tgt_mag': float(tgt_0.abs().mean() + tgt_N.abs().mean()),
        }
        return num / den.clamp(min=1e-6)

    def get_flow_res_stats(self):
        return getattr(self, '_flow_res_stats', {})

    def get_ep_pair(self):
        """The fused endpoint images the flow was measured on (or None)."""
        return getattr(self, '_ep_pair', None)

    @staticmethod
    def _maxy_fuse(v, i):
        """max-Y fusion, chroma from the visible branch.

        Mirrors experiments/diag/probe_compare.py:ftgt (kornia BT.601) without
        pulling kornia into the model: the target the network is trained
        against is built with exactly this rule, so the warp-and-fuse base is
        bit-identical to the target construction in static regions.
        """
        def _rgb2ycc(x):
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            return y, (b - y) * 0.565, (r - y) * 0.713

        vy, vcb, vcr = _rgb2ycc(v)
        iy, _, _ = _rgb2ycc(i)
        y = torch.max(vy, iy)
        return torch.cat([y + 1.403 * vcr,
                          y - 0.344 * vcb - 0.714 * vcr,
                          y + 1.773 * vcb], dim=1).clamp(0.0, 1.0)

    @staticmethod
    def _maxy_fuse_corrected(v, i, c):
        """max-Y fusion with a learned pull toward the mean.

        c is [B,1,H,W] in (0,1); c=0 reproduces _maxy_fuse exactly.
        """
        def _rgb2ycc(x):
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            return y, (b - y) * 0.565, (r - y) * 0.713

        vy, vcb, vcr = _rgb2ycc(v)
        iy, _, _ = _rgb2ycc(i)
        y = torch.max(vy, iy) - 0.5 * c * (vy - iy).abs()
        return torch.cat([y + 1.403 * vcr,
                          y - 0.344 * vcb - 0.714 * vcr,
                          y + 1.773 * vcb], dim=1).clamp(0.0, 1.0)

    @staticmethod
    def _maxy_fuse_routed(v, i, c):
        """max-Y fusion where c is a flip probability, not a softness.

        c in (0,1) per pixel; c = 0 reproduces _maxy_fuse bit-exactly, c = 1
        swaps the choice.  The effective weight on the visible branch is
        w = sel + c*(1 - 2*sel), so it covers all of [0,1] and the min-value of
        the two branches is reachable -- which the softening form cannot do.
        """
        def _rgb2ycc(x):
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            return y, (b - y) * 0.565, (r - y) * 0.713

        vy, vcb, vcr = _rgb2ycc(v)
        iy, _, _ = _rgb2ycc(i)
        sel = (vy >= iy).to(vy.dtype)
        we = sel + c * (1.0 - 2.0 * sel)
        y = we * vy + (1.0 - we) * iy
        return torch.cat([y + 1.403 * vcr,
                          y - 0.344 * vcb - 0.714 * vcr,
                          y + 1.773 * vcb], dim=1).clamp(0.0, 1.0)

    @staticmethod
    def _swap_chroma(a, b):
        """Keep the luminance of `a`, take CbCr from `b` (same BT.601 rule as
        _maxy_fuse, so the two are interchangeable)."""
        def _to(x):
            r, g, bl = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = 0.299 * r + 0.587 * g + 0.114 * bl
            return y, (bl - y) * 0.565, (r - y) * 0.713

        ya, _, _ = _to(a)
        _, cb, cr = _to(b)
        return torch.cat([ya + 1.403 * cr,
                          ya - 0.344 * cb - 0.714 * cr,
                          ya + 1.773 * cb], dim=1).clamp(0.0, 1.0)

    def forward(self, vis_0, ir_0, vis_N, ir_N, scale, tau):
        """
        Forward pass: produce fused HR frame at time τ between anchor frames.

        Args:
            vis_0: Visible anchor frame 0 [B, 3, H, W].
            ir_0: Infrared anchor frame 0 [B, 3, H, W].
            vis_N: Visible anchor frame N [B, 3, H, W].
            ir_N: Infrared anchor frame N [B, 3, H, W].
            scale: Tuple (scale_h, scale_w) or Tensor.
            tau: Temporal position in (0, 1). Scalar or Tensor [B].

        Returns:
            Fused HR image at time τ [B, 3, H*s_h, W*s_w].
        """
        # Fresh opacity regularizer accumulator for this forward pass.
        self._alpha_regs = []
        self._ir_mid = None
        self._ir_mask = None
        self._vis_mid = None

        # Handle scale format
        if isinstance(scale, torch.Tensor):
            if scale.dim() == 2:
                scale_h = float(scale[0, 0])
                scale_w = float(scale[0, 1])
            else:
                scale_h = float(scale[0])
                scale_w = float(scale[0])
        elif isinstance(scale, (tuple, list)):
            scale_h, scale_w = float(scale[0]), float(scale[1])
        else:
            scale_h = scale_w = float(scale)

        # Keep tau as tensor for per-sample temporal blending
        if not isinstance(tau, torch.Tensor):
            tau = torch.tensor(tau, dtype=torch.float32, device=vis_0.device)

        lr_h, lr_w = vis_0.shape[2], vis_0.shape[3]

        # --- Step 1: Optical flow estimation (on visible frames) ---
        self._ifnet_cands = None
        # One flow field for both modalities is wrong when the visible pair and
        # the infrared pair disagree about what moved, and they do: smoke drifts
        # in the visible band while the heat source behind it stays put, and a
        # defocused visible pair produces a large spurious displacement that the
        # infrared does not have. Scoring the infrared anchors' own midpoint:
        # warping with the visible flow gives 20.48 dB, worse than not warping at
        # all (23.07), while the infrared's own flow gives 25.85.
        ir_flow_01 = ir_flow_10 = None
        if self.rife is not None:
            if self.vis_mid_from_rife:
                flow_01, flow_10, self._vis_mid = self.rife(
                    vis_0, vis_N, tau, return_image=True)
            else:
                flow_01, flow_10 = self.rife(vis_0, vis_N, tau)
            self._temporal_stats['rife_flow_abs'] = flow_01.abs().mean().item()
            if self.flow_per_modality:
                _need_mask = self.ir_mid_mask_blend > 0
                _need_img = getattr(self, 'ir_mid_from_rife', False)
                _ir_out = self.rife(ir_0, ir_N, tau,
                                    return_mask=_need_mask, return_image=_need_img)
                ir_flow_01, ir_flow_10 = _ir_out[0], _ir_out[1]
                _k = 2
                if _need_mask:
                    self._ir_mask = _ir_out[_k]
                    _k += 1
                if _need_img:
                    self._ir_mid_rife = _ir_out[_k]
                self._temporal_stats['ir_flow_abs'] = ir_flow_01.abs().mean().item()
        elif self.use_ifnet:
            _f, _m = self.ifnet(vis_0, vis_N)
            _tt = tau.reshape(-1).to(vis_0.dtype)
            if _tt.numel() == 1:
                _tt = _tt.expand(vis_0.shape[0])
            _tt = _tt.view(-1, 1, 1, 1)
            # Everything downstream assumes displacement = tau * flow, so divide
            # the tau-time displacement back out. -t*flow_01 then reproduces
            # _f[:, 0:2] exactly, and the renderer/aux heads keep their contract.
            flow_01 = -_f[:, 0:2] / _tt.clamp(min=1e-3)
            flow_10 = -_f[:, 2:4] / (1.0 - _tt).clamp(min=1e-3)
            self._ifnet_mask = _m
            self._temporal_stats['ifnet_flow_abs'] = _f.abs().mean().item()
        else:
            with torch.no_grad() if not self.spynet.training else torch.enable_grad():
                flow_01 = self.spynet(vis_0, vis_N)  # frame 0 → frame N
                flow_10 = self.spynet(vis_N, vis_0)  # frame N → frame 0

        # --- Step 1b: externally supplied flow (pretrained RIFE, cached) ---
        # RIFE-4.9's exported weights are the only motion model in this project
        # that was not trained from scratch on 30 clips. Its two output grids are
        # already pixel displacements, so they enter at the same place SpyNet's
        # flow does and everything downstream (residual head, renderer, aux) is
        # unchanged. Set model.flow_override = (flow_01, flow_10) to activate.
        _ov = getattr(self, 'flow_override', None)
        if _ov is not None:
            flow_01, flow_10 = _ov
            self._temporal_stats['flow_override'] = 1.0

        # --- Step 2: Encode both modalities at both time steps ---
        feat_vis_0, feat_ir_0 = self.encode(vis_0, ir_0)
        feat_vis_N, feat_ir_N = self.encode(vis_N, ir_N)

        # --- Step 2b: the three task modules (models/mm_tri.py) --------------
        # Ordered as the physics runs: correct the motion field (BFEC), then
        # build the two tau-generators of the frame (TSM), then let the layer
        # stack use both (BFF-T, applied further down where `base` exists).
        # BFEC runs HERE, before Step 3 rescales the flows, because that is the
        # only point where the visible and infrared flows share a grid.
        self._tri_med = None
        self._tri_T = None
        self._tri_du = None
        if self.tri_module:
            if self.tri is None:
                self.tri = TriModalTemporal(
                    ch=int(feat_vis_0.shape[1]), **self._tri_args)
                self.tri = self.tri.to(feat_vis_0.device)
                print('[tri] built lazily: ch=%d layers=%d hidden=%d' % (
                    feat_vis_0.shape[1], self._tri_args['layers'],
                    self._tri_args['hidden']))
            elif int(feat_vis_0.shape[1]) != self.tri.ch:
                raise RuntimeError(
                    'tri was built for %d encoder channels but got %d; set '
                    'tri_ch in the config (its parameters are already in the '
                    'optimizer, so silently rebuilding would orphan them)'
                    % (self.tri.ch, int(feat_vis_0.shape[1])))
            flow_01, flow_10, self._tri_med = self.tri.correct_flow(
                vis_0, vis_N, ir_0, ir_N, flow_01, flow_10,
                ir_flow_01, ir_flow_10, tau)
            self._tri_focus = getattr(self.tri.bfec, '_focus', None)
            self._tri_T, self._tri_du, _od = self.tri.generators(
                feat_vis_0, feat_vis_N, tau)
            self._temporal_stats['tri_du_abs'] = self._tri_du.abs().mean().item()
            self._temporal_stats['tri_T_mean'] = self._tri_T.mean().item()
            self._temporal_stats['tri_med_mean'] = self._tri_med.mean().item()

        # --- Step 2c: forward-backward consistency of the delivered geometry --
        # e = |f01 + warp(f10, f01)| needs no target, so it is the only
        # reference telling a displacement whether it can be trusted.  Measured
        # per modality (the two bands disagree about what moved), then
        # normalised into a partition of unity across them; that routing only
        # exists when both modalities are observed at the same instant.
        self._fb = None
        self._fb_gate = None
        # With flow_on_fused the flow that will actually move content is the one
        # measured on the FUSED frames (Step 4c), which does not exist yet.  The
        # check is deferred to Step 4d so it grades the geometry in use, not the
        # visible-anchor geometry that was discarded.
        if self.fb_check and not self.flow_on_fused:
            with torch.autocast('cuda', enabled=False):
                self._fb = self.fb_checker(
                    flow_01.float(), flow_10.float(),
                    None if ir_flow_01 is None else ir_flow_01.float(),
                    None if ir_flow_10 is None else ir_flow_10.float())

        # --- Step 2d: repair the flow where the cycle does not close ---
        # A vector at the frame border often describes content that has already
        # left the image; there is no correspondence to measure, only an
        # extrapolation.  Measured on the bus: 12-36 px where the structure
        # moved 92 px.  Diffusion of trusted neighbours is crude but it removes
        # the extrapolated vectors instead of letting them place content.
        if self.flow_fill and self._fb is not None:
            from models.flow_fill import fill_flow
            with torch.autocast('cuda', enabled=False):
                c = self._fb['conf'].float()
                cr = self._fb['w_rev_vis'].float()
                flow_01, f1 = fill_flow(flow_01.float(), c, self.flow_fill_thr,
                                        self.flow_fill_iters, self.flow_fill_scale)
                flow_10, f2 = fill_flow(flow_10.float(), cr, self.flow_fill_thr,
                                        self.flow_fill_iters, self.flow_fill_scale)
                if ir_flow_01 is not None:
                    ir_flow_01, _ = fill_flow(ir_flow_01.float(), c,
                                              self.flow_fill_thr,
                                              self.flow_fill_iters,
                                              self.flow_fill_scale)
                    ir_flow_10, _ = fill_flow(ir_flow_10.float(), cr,
                                              self.flow_fill_thr,
                                              self.flow_fill_iters,
                                              self.flow_fill_scale)
            self._temporal_stats['flow_fill_frac'] = max(f1, f2)

        # --- Step 3: Adapt flow to feature resolution ---
        # Features are same resolution as input (encoder preserves spatial dims)
        if feat_vis_0.shape[2:] != flow_01.shape[2:]:
            fh, fw = feat_vis_0.shape[2], feat_vis_0.shape[3]
            scale_x = fw / flow_01.shape[3]
            scale_y = fh / flow_01.shape[2]
            flow_01 = F.interpolate(flow_01, size=(fh, fw), mode='bilinear', align_corners=True)
            flow_01[:, 0] *= scale_x
            flow_01[:, 1] *= scale_y
            flow_10 = F.interpolate(flow_10, size=(fh, fw), mode='bilinear', align_corners=True)
            flow_10[:, 0] *= scale_x
            flow_10[:, 1] *= scale_y

        # --- Step 4: Cross-modal fusion at the two anchor frames ---
        # The region hint, applied as an attention on the OTHER modality's
        # features: where this modality's own motion cannot be estimated, the
        # other one says where to look, and its features get boosted there so
        # the fusion head actually reads them.  Gate starts at 0.
        if self.tri_module and self._tri_focus is not None and self.hint_proj is not None:
            g = self.focus_gate.to(feat_ir_0.dtype)
            hw = feat_ir_0.shape[-2:]
            hv = F.interpolate(self._tri_focus['vis'], size=hw, mode='bilinear',
                               align_corners=False)
            hi = F.interpolate(self._tri_focus['ir'], size=hw, mode='bilinear',
                               align_corners=False)
            # deltas are computed from the unmodified pair, then applied, so the
            # two directions cannot read each other's update
            dv0 = self.hint_proj['vis'](torch.cat([feat_vis_0, feat_ir_0], dim=1))
            dvN = self.hint_proj['vis'](torch.cat([feat_vis_N, feat_ir_N], dim=1))
            di0 = self.hint_proj['ir'](torch.cat([feat_ir_0, feat_vis_0], dim=1))
            diN = self.hint_proj['ir'](torch.cat([feat_ir_N, feat_vis_N], dim=1))
            feat_vis_0 = feat_vis_0 + g * hv * dv0
            feat_vis_N = feat_vis_N + g * hv * dvN
            feat_ir_0 = feat_ir_0 + g * hi * di0
            feat_ir_N = feat_ir_N + g * hi * diN

        feat_fused_0 = self.fusion(feat_vis_0, feat_ir_0)   # F_0
        feat_fused_N = self.fusion(feat_vis_N, feat_ir_N)   # F_N

        # --- Step 4c: re-estimate the flow on the FUSED endpoint frames ------
        # The two bands disagree about what moved (smoke drifts in the visible
        # band while the heat source behind it does not; a defocused visible
        # pair invents a displacement the infrared does not have), so the flow
        # measured on the visible anchors is not the flow that carries the
        # fused content.  Fuse each endpoint FIRST with the same max-Y rule the
        # target uses, then let the frozen RIFE measure the displacement
        # between those two fused frames.  Downstream -- CGM, residual head,
        # renderer -- then moves one image instead of two disagreeing ones.
        self._ep_pair = None
        _cache_0, _cache_N = vis_0, vis_N
        if self.flow_on_fused:
            if self.rife is None:
                raise RuntimeError('flow_on_fused needs the frozen RIFE provider')
            with torch.no_grad():
                ep0 = self._maxy_fuse(vis_0, ir_0).detach()
                epN = self._maxy_fuse(vis_N, ir_N).detach()
                _fl = self.rife(ep0, epN, tau)
                flow_01, flow_10 = _fl[0], _fl[1]
                # one flow now: it already lives on the fused image
                ir_flow_01 = ir_flow_10 = None
            self._ep_pair = (ep0, epN)
            _cache_0, _cache_N = ep0, epN
            self._flow_fused_abs = flow_01.abs().mean().item()

        # --- Step 4b: residual correction to the frozen optical flow ---
        # Downstream, motion is treated as constant-velocity linear (displacement
        # = tau * flow). The flow net is frozen and cannot fix its own error or
        # the non-linear motion it never modelled, so a small head predicts the
        # deviation. Zero-initialized, hence a no-op at step 0.
        flow_res = None
        if getattr(self, "flow_calib", False) and self.flow_calib_net is not None:
            # fp32: the candidate grid is sub-pixel and fp16 collapses it
            with torch.autocast("cuda", enabled=False):
                flow_res = self.flow_calib_net(
                    vis_0.float(), vis_N.float(), ir_0.float(), ir_N.float(),
                    flow_01.float(), flow_10.float(), tau)
            flow_res = flow_res.to(feat_fused_0.dtype)
            if self._flow_cache_armed:
                self._flow_cache_armed = False
                self._flow_cache = (flow_01, flow_10, flow_res,
                                    _cache_0, _cache_N, tau)
        elif self.residual_flow:
            B = feat_fused_0.shape[0]
            tau_t = tau.to(feat_fused_0.dtype).reshape(-1)
            if tau_t.numel() == 1:
                tau_t = tau_t.expand(B)
            tau_map = tau_t.view(B, 1, 1, 1).expand(
                B, 1, feat_fused_0.shape[2], feat_fused_0.shape[3])
            # Apply the sign ONCE here so that `flow_res` always means an
            # additive correction to tau*flow, for every consumer below
            # (CGM, Gaussian centres, self-supervision, pixel warp). Applying
            # it at only some call sites made the feature warp and the pixel
            # warp move in opposite directions when res_sign_negative=True.
            flow_res = self.res_sign * self.flow_residual_head(
                feat_fused_0, feat_fused_N, flow_01, flow_10, tau_map)

            # --- Step 4d: forward-backward consistency of the FUSED flow -----
            # e = |f01 + warp(f10, f01)| needs no target, so it is the one
            # reference that says whether a displacement can be trusted.  It is
            # evaluated on the fused-anchor flow (not on the learned residual:
            # the residual is a tau-local correction with no reverse partner,
            # so feeding it into the cycle would charge it twice).
            if self.fb_check and self._fb is None:
                with torch.autocast('cuda', enabled=False):
                    self._fb = self.fb_checker(
                        flow_01.float(), flow_10.float(), None, None)

            # Hand the tensors to compute_flow_selfsup(); disarm immediately so
            # an optional second (tau2) render cannot overwrite the cache and
            # leave a stale graph alive across steps.
            if self._flow_cache_armed:
                self._flow_cache_armed = False
                self._flow_cache = (flow_01, flow_10, flow_res,
                                    _cache_0, _cache_N, tau)

        # --- Step 5: AOW (Motion-Aware Adaptive Offset Window) ---
        # SIREN scores endpoint fused features, yielding a per-pixel window size
        # map W_map. Later offset is scaled: dmu_tau = dmu_tilde ⊙ W_map.
        if hasattr(self, 'window_scorer'):
            v_map = self.window_scorer(feat_fused_0, feat_fused_N)  # [B, 10, H, W]
            w_map = torch.sum(v_map * self.window_bank, dim=1, keepdim=True)  # [B, 1, H, W]
            # Keep the raw SIREN window for the AOW regularizer (below). The
            # regularizer should only push the *learned* window toward 1; the
            # deterministic motion modulation (no_grad) must stay untouched.
            self.current_w_map_raw = w_map

            # ---- Motion-aware window modulation ----
            # The tanh-limited offset alone moves a Gaussian at most ~2px, but a
            # moving object may need 10-30px. Since the paper forbids driving xyz
            # with flow directly, we enlarge the offset window where optical flow
            # is large so the offset can span the true displacement.
            with torch.no_grad():
                flow_mag = torch.max(
                    flow_01.norm(dim=1, keepdim=True),
                    flow_10.norm(dim=1, keepdim=True),
                )  # [B,1,H,W]
                if flow_mag.shape[-2:] != w_map.shape[-2:]:
                    flow_mag = F.interpolate(flow_mag, size=w_map.shape[-2:],
                                             mode='bilinear', align_corners=False)
                # Normalized motion strength in [0,1], reused by the AOW
                # regularizer to relax the window cap per pixel. Detached: it is
                # a conditioning signal only, never a gradient path to the flow.
                self.current_motion_norm = (
                    flow_mag / self.motion_window_flow_ref
                ).clamp(0.0, 1.0).detach()
                motion_factor = 1.0 + self.motion_window_gain * (
                    flow_mag / self.motion_window_flow_ref
                )
                motion_factor = motion_factor.clamp(1.0, self.motion_window_max)
                w_map = w_map * motion_factor
            self.current_w_map = w_map

        # --- Step 6: CGM on fused endpoint features -> F_tau ---
        feat_fused_tau = self.temporal_attn(
            feat_fused_0, feat_fused_N, flow_01, flow_10, tau, self.occ_threshold,
            flow_res=(flow_res if self.flow_res_apply != 'fused' else None)
        )

        # ---- Warped-pixel injection ----
        # The CGM reconstructs the intermediate frame from warped *features*;
        # warping the *pixels* is measurably better geometrically, so offer both
        # and let the network decide how much of the pixel-space geometry to use.
        if self.warp_inject:
            t = tau.to(vis_0.dtype).reshape(-1, 1, 1, 1)
            if t.numel() == 1:
                t = t.expand(vis_0.shape[0], 1, 1, 1)
            _f01 = flow_01 if ir_flow_01 is None else ir_flow_01
            _f10 = flow_10 if ir_flow_10 is None else ir_flow_10
            wv = 0.5 * (flow_warp(vis_0, -t * flow_01)
                        + flow_warp(vis_N, -(1.0 - t) * flow_10))
            wi = 0.5 * (flow_warp(ir_0, -t * _f01)
                        + flow_warp(ir_N, -(1.0 - t) * _f10))
            inj = self.warp_inject_conv(torch.cat([wv, wi], dim=1))
            if inj.shape[-2:] != feat_fused_tau.shape[-2:]:
                inj = F.interpolate(inj, size=feat_fused_tau.shape[-2:],
                                    mode='bilinear', align_corners=False)
            feat_fused_tau = feat_fused_tau + inj
            with torch.no_grad():
                self._warp_inject_abs = inj.abs().mean().item()

        self._temporal_reg_loss = None
        self._temporal_stats = {}
        cgm_stats = dict(getattr(self.temporal_attn, '_debug_stats', {}))
        for k, v in cgm_stats.items():
            self._temporal_stats[f'temporal_{k}'] = v
        self._aux_outputs = {}

        # --- Step 6b: Auxiliary reconstruction of intermediate-time modalities ---
        # Reconstruct Vi_tau and IR_tau from the fused F_tau feature. Supervision
        # against the real intermediate frames (vis_gt / ir_gt) forces F_tau to
        # keep BOTH modalities' content, preventing modal fade-out in the fusion.
        #
        # Motion-weighted supervision: the reconstruction loss is weighted per
        # pixel by the optical-flow magnitude (normalized). Background regions
        # (tiny flow) barely change and contribute little, so the model focuses
        # on reconstructing the actually-moving regions where temporal fusion
        # matters most.
        if self.training or getattr(self, 'compute_aux', True):
            aux_vis = self.aux_vis_decoder(feat_fused_tau)
            aux_ir = self.aux_ir_decoder(feat_fused_tau)
            self._aux_outputs['vis_tau'] = aux_vis
            self._aux_outputs['ir_tau'] = aux_ir
            # Per-pixel motion weight in [0,1]: normalized average of the two
            # bidirectional flows, upsampled to the aux output resolution.
            with torch.no_grad():
                f_01 = F.interpolate(flow_01, size=feat_fused_tau.shape[-2:],
                                     mode='bilinear', align_corners=True)
                f_10 = F.interpolate(flow_10, size=feat_fused_tau.shape[-2:],
                                     mode='bilinear', align_corners=True)
                mag = (0.5 * (f_01.norm(dim=1, keepdim=True)
                              + f_10.norm(dim=1, keepdim=True)))  # [B,1,H,W]
                w = mag / (mag.flatten(1).max(dim=1).values.view(-1, 1, 1, 1) + 1e-6)
                self._aux_outputs['motion_weight'] = w.clamp(0, 1)

        # --- Step 7: Gaussian rendering ---
        if self.gaussian_render_mode == 'motion':
            output = self._render_motion_gaussians(
                feat_fused_0, feat_fused_N, flow_01, flow_10,
                scale_h, scale_w, lr_h, lr_w, tau=tau,
                feat_fused_tau=feat_fused_tau,
                # the renderer moves the ORIGINAL anchors, so a residual learned
                # on the fused images must not be added here
                flow_res=(flow_res if self.flow_res_apply in ('endpoints', 'both')
                          else None)
            )
            self._gauss_raw = output
        else:
            # Backward-compatible path: render directly from the CGM feature.
            output = self._render_gaussians(feat_fused_tau, scale_h, scale_w, lr_h, lr_w, tau=tau)
        # ---- Warp-and-fuse base + learned residual ----
        # out = warpT + res_head([render, warpT, Wv, Wi]); res_head's last conv
        # is zero-initialised, so step 0 is exactly the measured-best baseline
        # warpT and training can only move away from it by improving the loss.
        if self.warp_residual:
            t = tau.to(output.dtype).reshape(-1, 1, 1, 1)
            if t.numel() == 1:
                t = t.expand(output.shape[0], 1, 1, 1)
            if flow_res is not None and self.flow_res_apply in ('endpoints', 'both'):
                # Apply the corrected displacement to the base warp as well.
                # Up to now the residual only reached the attention branch, so
                # the pixels actually shown never saw the correction. With the
                # privileged supervision in compute_flow_res_sup() the head now
                # has an exact target, so this is where it pays off.
                tt = t.to(vis_0.dtype)
                r0 = flow_res[:, 0:2].to(vis_0.dtype)
                rn = flow_res[:, 2:4].to(vis_N.dtype)
                d0 = -(tt * flow_01 + r0)
                dn = -((1.0 - tt) * flow_10 + rn)
            else:
                d0 = -t * flow_01
                dn = -(1.0 - t) * flow_10
            if self._tri_du is not None:
                # TSM's parabolic displacement: the one motion shape a linear
                # model cannot express. It vanishes at both anchors, so the
                # anchor warps stay exact.
                du = self._tri_du.to(d0.dtype)
                if du.shape[-2:] != d0.shape[-2:]:
                    du = F.interpolate(du, size=d0.shape[-2:],
                                       mode='bilinear', align_corners=False)
                if self.tri_du_mode == 'diff':
                    # Difference mode.  Common mode (both warps moved the same
                    # way) is a global translation of the rendered frame, which
                    # the photometric loss barely sees: measured, 1 px common
                    # costs 0.19 dB while 1 px differential costs 2.38 dB, a
                    # 12.8x observability gap -- and |du| duly stayed at 0.01 px
                    # through training.
                    d0 = d0 - du
                    dn = dn + du
                else:
                    d0 = d0 - du
                    dn = dn - du
            w0 = flow_warp(vis_0, d0)
            wn = flow_warp(vis_N, dn)
            # flow_res is the residual head's correction, learned in the visible
            # feature space; it is not applied to the infrared, which carries its
            # own displacement instead.
            if ir_flow_01 is not None:
                ir_d0 = -t * ir_flow_01
                ir_dn = -(1.0 - t) * ir_flow_10
            else:
                ir_d0, ir_dn = d0, dn
            i0 = flow_warp(ir_0, ir_d0)
            inn = flow_warp(ir_N, ir_dn)
            if w0.shape[-2:] != output.shape[-2:]:
                w0 = F.interpolate(w0, size=output.shape[-2:],
                                   mode='bilinear', align_corners=False)
                wn = F.interpolate(wn, size=output.shape[-2:],
                                   mode='bilinear', align_corners=False)
                i0 = F.interpolate(i0, size=output.shape[-2:],
                                   mode='bilinear', align_corners=False)
                inn = F.interpolate(inn, size=output.shape[-2:],
                                    mode='bilinear', align_corners=False)
            # The infrared anchors warped to tau with the infrared's own flow.
            # Under the regression route the decoder otherwise supplies an
            # infrared channel that never saw a displacement at all, which is
            # why it scores below a plain average of the two anchors.
            if self.ir_mid_mask_blend > 0 and self._ir_mask is not None:
                # RIFE's mask says which anchor explains each pixel; the plain
                # average says 50/50 everywhere, which is exactly a double
                # exposure wherever one of the two warps is occluded.
                _w = self._ir_mask
                if _w.shape[-2:] != i0.shape[-2:]:
                    _w = F.interpolate(_w, size=i0.shape[-2:],
                                       mode='bilinear', align_corners=False)
                _c = self.ir_mid_mask_blend
                _w = ((1.0 - _c) * 0.5 + _c * _w).clamp(0.0, 1.0)
                self._ir_mid = _w * i0 + (1.0 - _w) * inn
            elif getattr(self, '_ir_mid_rife', None) is not None:
                # RIFE's own infrared answer. A regression of the middle frame,
                # not a blend of two displaced copies, so it does not carry the
                # double exposure the linear average below is made of.
                self._ir_mid = self._ir_mid_rife
            else:
                self._ir_mid = 0.5 * (i0 + inn)
            if self.ifnet_out:
                # Kept for the mask-selected output below: fuse each endpoint
                # with the target's own max-Y rule first, then let the learned
                # mask choose a surface. Averaging first and masking afterwards
                # would just move the ghost, not remove it.
                self._ifnet_cands = (w0, wn, i0, inn)
            # the two individual warps are handed to the residual head (not just
            # their average) so it can detect occlusion: where one direction is
            # invalid the average is a double exposure and the residual has to
            # undo it, which needs to know which side is trustworthy.
            if self.mask_router:
                # Same two candidates the alpha-router sees, plus each warp's
                # own luma: the head has to tell WHICH SURFACE owns the pixel,
                # and that is visible as a coherent region, not as a response.
                yv0 = torch.max(self._luma(w0), i0[:, 0:1])
                yvN = torch.max(self._luma(wn), inn[:, 0:1])
                dg = yvN - yv0
                with torch.no_grad():
                    mag = (flow_01.norm(dim=1, keepdim=True).to(yv0.dtype)
                           + flow_10.norm(dim=1, keepdim=True).to(yv0.dtype))
                    if mag.shape[-2:] != yv0.shape[-2:]:
                        mag = F.interpolate(mag, size=yv0.shape[-2:],
                                            mode='bilinear', align_corners=False)
                    mag = (mag / (mag.amax(dim=(2, 3), keepdim=True)
                                  + 1e-6)).clamp(0.0, 1.0)
                # Decided at HALF resolution. The layer assignment is a region
                # property ("this block is the car"), so half res costs nothing
                # in accuracy and 4x less activation; the full-res version
                # OOMed at step 245 with 10.15/10.57 GiB allocated.
                inp = torch.cat([yv0, yvN, dg, dg.abs(), self._luma(output),
                                 mag, self._luma(w0), self._luma(wn)], dim=1)
                hh = max(inp.shape[-2] // 2, 1)
                ww = max(inp.shape[-1] // 2, 1)
                inp_h = F.interpolate(inp, size=(hh, ww), mode='bilinear',
                                      align_corners=False)
                h = self.mask_head(inp_h)
                # Evidence is pooled to the SAME resolution as the trunk
                # feature: deciding per pixel let the choice alternate inside a
                # single glyph and split it between the two endpoints.
                ev = F.interpolate(torch.cat([yv0, yvN, dg], dim=1),
                                   size=h.shape[-2:], mode='area')
                m_s = torch.sigmoid(self.mask_refine(torch.cat([h, ev], dim=1)))
                if self.mask_smooth > 1:
                    k = self.mask_smooth
                    m_s = F.avg_pool2d(
                        F.pad(m_s, (k // 2,) * 4, mode='replicate'), k, stride=1)
                m_up = F.interpolate(m_s, size=inp.shape[-2:],
                                     mode='bilinear', align_corners=False)
                if self.mask_ste:
                    # forward: hard 0/1 -> the composite is a single endpoint and
                    # a double image is structurally impossible. backward: the
                    # soft mask still receives the gradient, so the head learns
                    # WHICH endpoint, never a compromise between them.
                    m = m_up + ((m_up > 0.5).to(m_up.dtype) - m_up).detach()
                else:
                    m = m_up
                wv = m * w0 + (1.0 - m) * wn
                wi = m * i0 + (1.0 - m) * inn
                base = self._maxy_fuse(wv, wi)
                self._mask_map = m
                self._temporal_stats['mask_mean'] = m.mean().item()
                self._temporal_stats['mask_std'] = m.std().item()
                self._temporal_stats['mask_ext'] = (
                    (m < 0.1) | (m > 0.9)).to(m.dtype).mean().item()
            elif self.alpha_router:
                # Per-endpoint fused luminance: exactly the candidates the
                # target's own rule would produce from each anchor.
                yv0 = torch.max(self._luma(w0), i0[:, 0:1])
                yvN = torch.max(self._luma(wn), inn[:, 0:1])
                dg = yvN - yv0
                with torch.no_grad():
                    mag = (flow_01.norm(dim=1, keepdim=True).to(yv0.dtype)
                           + flow_10.norm(dim=1, keepdim=True).to(yv0.dtype))
                    if mag.shape[-2:] != yv0.shape[-2:]:
                        mag = F.interpolate(mag, size=yv0.shape[-2:],
                                            mode='bilinear', align_corners=False)
                    mag = (mag / (mag.amax(dim=(2, 3), keepdim=True)
                                  + 1e-6)).clamp(0.0, 1.0)
                alpha = torch.sigmoid(self.ar_head(torch.cat(
                    [yv0, yvN, dg, dg.abs(), self._luma(output), mag], dim=1)))
                wv = alpha * w0 + (1.0 - alpha) * wn
                wi = alpha * i0 + (1.0 - alpha) * inn
                base = self._maxy_fuse(wv, wi)
                self._ar_cache = (alpha, yv0, yvN)
                self._temporal_stats['ar_alpha_mean'] = alpha.mean().item()
                self._temporal_stats['ar_alpha_std'] = alpha.std().item()
                self._temporal_stats['ar_dg_mean'] = dg.abs().mean().item()
            else:
                wv = 0.5 * (w0 + wn)
                wi = 0.5 * (i0 + inn)
                # 'mean' anchors on the visible warp mean only, which is the
                # naive baseline; see patch_basefuse.py for the 8.3 dB gap.
                if self.unc_route:
                    vy, iy = self._luma(wv), self._luma(wi)
                    vy0, vyN = self._luma(w0), self._luma(wn)
                    iy0, iyN = self._luma(i0), self._luma(inn)
                    if vy0.shape[-2:] != vy.shape[-2:]:
                        def _up(z):
                            return F.interpolate(z, size=vy.shape[-2:],
                                                 mode='bilinear',
                                                 align_corners=False)
                        vy0, vyN, iy0, iyN = _up(vy0), _up(vyN), _up(iy0), _up(iyN)
                    d = vy - iy
                    # cross-anchor disagreement: the one runtime signal with
                    # real top-1% precision against the flip label (AUC 0.734)
                    u_v = (vy0 - vyN).abs()
                    u_i = (iy0 - iyN).abs()
                    tv = (tau if torch.is_tensor(tau)
                          else torch.tensor(float(tau), device=vy.device))
                    tv = tv.to(vy.dtype).reshape(-1, 1, 1, 1)
                    # anchors carry no interpolation error, so the router must
                    # be silent there: envelope vanishes at tau = 0 and 1
                    env = 4.0 * tv * (1.0 - tv)
                    c = (torch.sigmoid(self.ur_head(torch.cat(
                        [vy, iy, d, d.abs(), u_v, u_i, u_v - u_i], dim=1)))
                        * self.ur_gate * env)
                    base = self._maxy_fuse_routed(wv, wi, c)
                    self._temporal_stats['ur_c_mean'] = c.mean().item()
                    self._temporal_stats['ur_c_max'] = c.max().item()
                    self._temporal_stats['ur_flip_frac'] = (
                        (c > 0.5).to(c.dtype).mean().item())
                elif self.max_correct:
                    vy, iy = self._luma(wv), self._luma(wi)
                    d = vy - iy
                    u = (self._luma(w0) - self._luma(wn)).abs()
                    if u.shape[-2:] != vy.shape[-2:]:
                        u = F.interpolate(u, size=vy.shape[-2:], mode='bilinear',
                                          align_corners=False)
                        d = vy - iy
                    c = (torch.sigmoid(self.maxcorr_head(
                        torch.cat([vy, iy, d, d.abs(), u], dim=1)))
                        * self.maxcorr_head_gate)
                    base = self._maxy_fuse_corrected(wv, wi, c)
                    self._temporal_stats['maxcorr_mean'] = c.mean().item()
                else:
                    base = (wv if self.base_fuse == 'mean'
                            else self._maxy_fuse(wv, wi))
            if self.tri is not None and self._tri_T is not None:
                # BFF-T: replace "one modality wins this pixel" with a
                # depth-ordered stack. Zero-gated residual around `base`, so at
                # init this is the baseline bit-exactly.
                base = self.tri.fuse(
                    w0, wn, i0, inn, feat_vis_0, feat_vis_N, tau,
                    self._tri_T, self._tri_med, base,
                    prev_F=self._tri_prev_F)
                self._temporal_stats.update(getattr(self.tri, 'stats', {}))
            self._warp_base = base
            # The residual, one application, on the fused frame.  `_warp_base`
            # stays pure so the ablation ladder in the paper remains
            # base -> +flow residual -> +res_head -> +sub-pixel refine.
            base_f = base
            if flow_res is not None and self.flow_res_apply in ('fused', 'both'):
                r_c = 0.5 * (flow_res[:, 0:2].to(base.dtype)
                             + flow_res[:, 2:4].to(base.dtype))
                base_f = flow_warp(base, -r_c)
                self._temporal_stats['flow_res_fused_abs'] = r_c.abs().mean().item()
            # kept for the ablation ladder: the four stages of the output path
            # are all readable off one forward pass
            self._base_f = base_f
            if self._warp_pair_armed:
                # Y-space fused candidates: each endpoint warp passed through
                # the target's own max-Y rule. The selection loss then asks
                # "which endpoint, after fusion, is the right frame?" -- it
                # can no longer trade the infrared channel away to win.
                self._warp_pair = (
                    torch.max(self._luma(w0), i0[:, 0:1]),
                    torch.max(self._luma(wn), inn[:, 0:1]),
                )
                self._warp_pair_armed = False
            res = self.res_head(torch.cat([output, base_f, w0, wn, i0, inn], dim=1))
            if self.res_bandlimit > 1:
                k = self.res_bandlimit
                res = F.interpolate(
                    F.adaptive_avg_pool2d(res, (max(res.shape[-2] // k, 1),
                                                max(res.shape[-1] // k, 1))),
                    size=res.shape[-2:], mode='bilinear', align_corners=False)
            # Which branch the residual is anchored on decides what the output
            # *is*. Anchoring on `base` (the warp mean) makes the Gaussian render
            # a mere input channel and it is never supervised to produce an
            # image; anchoring on the render makes it the generator and the head
            # only a colour/detail corrector.
            _anchor = output if getattr(self, 'res_anchor_gauss', False) else base_f
            output = (_anchor + res).clamp(0.0, 1.0)
            if self.chroma_from_base:
                output = self._swap_chroma(output, base_f)
            if getattr(self, 'y_hard_fuse', False) and self._ir_mid is not None:
                _yi = self._ir_mid.clamp(0.0, 1.0).to(output.dtype)
                if _yi.shape[-2:] != output.shape[-2:]:
                    _yi = F.interpolate(_yi, size=output.shape[-2:],
                                        mode='bilinear', align_corners=False)
                output = self._maxy_fuse(output, _yi)
                self._temporal_stats['y_hard_fuse'] = 1.0
            self._temporal_stats['res_abs_mean'] = res.abs().mean().item()
            self._temporal_stats['res_frac'] = (res.abs().mean()
                                                / base.abs().mean().clamp(min=1e-6)).item()

        # ---- Flow-warp residual gate ----
        if self.warp_blend:
            t = tau.to(output.dtype).reshape(-1, 1, 1, 1)
            if t.numel() == 1:
                t = t.expand(output.shape[0], 1, 1, 1)
            warp_0 = flow_warp(vis_0, -t * flow_01)
            warp_N = flow_warp(vis_N, -(1.0 - t) * flow_10)
            warp_ref = 0.5 * (warp_0 + warp_N)
            if warp_ref.shape[-2:] != output.shape[-2:]:
                warp_ref = F.interpolate(warp_ref, size=output.shape[-2:],
                                         mode='bilinear', align_corners=False)
            if self.warp_gate_mode == 'motion':
                mag = torch.max(flow_01.norm(dim=1, keepdim=True),
                                flow_10.norm(dim=1, keepdim=True))
                if mag.shape[-2:] != output.shape[-2:]:
                    mag = F.interpolate(mag, size=output.shape[-2:],
                                        mode='bilinear', align_corners=False)
                gate = (mag / self.warp_motion_ref).clamp(0.0, self.warp_gate_max)
            else:
                gate = torch.sigmoid(self.warp_gate(torch.cat([output, warp_ref], dim=1)))
            output = (1.0 - gate) * output + gate * warp_ref
            self._temporal_stats['warp_gate_mean'] = gate.mean().item()
            self._warp_gate = gate

        # ---- IFNet output: pick a surface, do not average two ----
        # RIFE's rule at the end of its IFNet: merged = warped0 * mask +
        # warped1 * (1 - mask), with the mask learned, not fixed at 0.5.
        if self.ifnet_out and self._ifnet_cands is not None:
            w0_, wn_, i0_, inn_ = self._ifnet_cands
            m_ = self._ifnet_mask.to(w0_.dtype)
            if m_.shape[-2:] != w0_.shape[-2:]:
                m_ = F.interpolate(m_, size=w0_.shape[-2:], mode='bilinear',
                                   align_corners=False)
            t0_ = self._maxy_fuse(w0_, i0_)
            tn_ = self._maxy_fuse(wn_, inn_)
            sel = m_ * t0_ + (1.0 - m_) * tn_
            if sel.shape[-2:] != output.shape[-2:]:
                sel = F.interpolate(sel, size=output.shape[-2:],
                                    mode='bilinear', align_corners=False)
            # output*0.0 keeps the Gaussian branch inside the autograd graph:
            # it contributes nothing to the picture, but DDP still requires
            # every parameter to take part in the reduction.
            output = (sel + output * 0.0).clamp(0.0, 1.0)
            self._temporal_stats['ifnet_out'] = 1.0
            self._temporal_stats['ifnet_mask_mean'] = m_.mean().item()
            self._temporal_stats['ifnet_mask_std'] = m_.std().item()
            self._temporal_stats['ifnet_mask_ext'] = (
                (m_ < 0.1) | (m_ > 0.9)).to(m_.dtype).mean().item()

        # ---- Regression output: do not average the two anchors ----
        # Everything above returns ``base + res``, and ``base`` is a weighted mean
        # of the two warped anchors. A weighted mean of two displaced copies *is*
        # a translucent blend wherever they disagree, so this path cannot remove
        # the ghost however the weights are learned. Measured: zeroing the
        # residual head gains +0.68 dB / -0.037 LPIPS, sweeping the Gaussian
        # kernel area by 16x changes the frame by less than 1%, and
        # corr(res, T-base) is only ~0.2.
        # RIFE does not average either: it regresses the middle frame. The two
        # aux decoders are this model's regression path, supervised directly
        # against the real middle frames, so route the output through them.
        if os.environ.get('OVERFIT_REGRESS_OUT', '0') == '1':
            _av = (self._vis_mid if self._vis_mid is not None
                   else self._aux_outputs.get('vis_tau'))
            _ai = self._aux_outputs.get('ir_tau')
            if _av is not None and _ai is not None:
                _ai_u = _ai.clamp(0.0, 1.0)
                if self.ir_mid_warp_blend > 0 and self._ir_mid is not None:
                    _m = self._ir_mid.clamp(0.0, 1.0)
                    if _m.shape[-2:] != _ai_u.shape[-2:]:
                        _m = F.interpolate(_m, size=_ai_u.shape[-2:],
                                           mode='bilinear', align_corners=False)
                    _ai_u = ((1.0 - self.ir_mid_warp_blend) * _ai_u
                             + self.ir_mid_warp_blend * _m)
                if _av.shape[-2:] != _ai_u.shape[-2:]:
                    _av = F.interpolate(_av, size=_ai_u.shape[-2:],
                                        mode='bilinear', align_corners=False)
                output = (self._maxy_fuse(_av.clamp(0.0, 1.0), _ai_u)
                          # keep the rendered branch inside the graph with zero
                          # weight: it no longer produces the output, but DDP with
                          # static_graph=True demands every parameter take part in
                          # the reduction. Its gradient is exactly zero from here,
                          # i.e. the Gaussian head is frozen while the regression
                          # path is being established.
                          + output * 0.0)
                self._temporal_stats['regress_out'] = 1.0

        # ---- Layer-assignment refine (inference-time, no training needed) ----
        # Ten rounds of learned routers collapsed to 0.5 because the cues do not
        # identify the correct layer when judged against the target. Judged
        # against the CURRENT OUTPUT they do: the render already knows where the
        # moving object is, so |warp - output| separates foreground from
        # background. Box-smooth that comparison at 5 px -- the scale at which
        # the oracle layer map itself is coherent (74%) -- and keep the better
        # warp. Measured on the 5 large-motion clips:
        #     model   42.1% ghost / 0.733 sharp_mot / 19.312 dB
        #     mu=0.2  39.7% / 0.748 / 19.071   (xmodal cue)
        #     mu=0.0  37.9% / 0.733 / 18.706   (render cue, 17 px)
        mu = getattr(self, 'refine_mu', 0.0)
        if mu > 0:
            tr = tau.to(output.dtype).reshape(-1, 1, 1, 1)
            if tr.numel() == 1:
                tr = tr.expand(output.shape[0], 1, 1, 1)
            w0 = flow_warp(vis_0, -tr * flow_01)
            wN = flow_warp(vis_N, -(1.0 - tr) * flow_10)
            _f01 = flow_01 if ir_flow_01 is None else ir_flow_01
            _f10 = flow_10 if ir_flow_10 is None else ir_flow_10
            i0w = flow_warp(ir_0, -tr * _f01)
            iNw = flow_warp(ir_N, -(1.0 - tr) * _f10)
            if w0.shape[-2:] != output.shape[-2:]:
                sz = output.shape[-2:]
                w0 = F.interpolate(w0, size=sz, mode='bilinear', align_corners=False)
                wN = F.interpolate(wN, size=sz, mode='bilinear', align_corners=False)
                i0w = F.interpolate(i0w, size=sz, mode='bilinear', align_corners=False)
                iNw = F.interpolate(iNw, size=sz, mode='bilinear', align_corners=False)
            c0 = self._maxy_fuse(w0, i0w)
            c1 = self._maxy_fuse(wN, iNw)
            if getattr(self, 'refine_cue', 'xmodal') == 'xmodal':
                s = (torch.abs(self._luma(wN) - self._luma(iNw))
                     - torch.abs(self._luma(w0) - self._luma(i0w)))
                sc = 5
            else:
                s = ((c1 - output).abs().mean(1, keepdim=True)
                     - (c0 - output).abs().mean(1, keepdim=True))
                sc = 17
            k = torch.ones(1, 1, sc, sc, device=s.device, dtype=s.dtype)
            s = F.conv2d(F.pad(s, (sc // 2,) * 4, mode='reflect'), k)
            pick = torch.where(s >= 0, c0, c1)
            # Gate the swap on double-exposure evidence: in static regions the
            # warps are upsampled and softer than the render, so replacing the
            # output there only costs sharp_sta (0.965 -> 0.899) for nothing.
            # Normalise by an in-batch high quantile so there is no magic
            # threshold to tune per clip.
            mo = (vis_0 - vis_N).abs().mean(1, keepdim=True)
            if mo.shape[-2:] != output.shape[-2:]:
                mo = F.interpolate(mo, size=output.shape[-2:],
                                   mode='bilinear', align_corners=False)
            mo = F.conv2d(F.pad(mo, (4,) * 4, mode='reflect'),
                          torch.ones(1, 1, 9, 9, device=mo.device, dtype=mo.dtype))
            q = torch.quantile(mo.flatten(), 0.90).clamp(min=1e-6)
            gate = (mo / (getattr(self, 'refine_gate_ref', 1.5) * q)).clamp(0.0, 1.0)
            w = gate * mu
            output = (1.0 - w) * output + w * pick
            self._temporal_stats['refine_gate_mean'] = gate.mean().item()
            self._temporal_stats['refine_pick_frac'] = (s >= 0).float().mean().item()

        # --- Sub-pixel residual refinement ---
        # The residual to the target is spatially varying (a global shift
        # recovers 0.011 dB, a per-pixel flow 0.651) and sub-pixel
        # throughout.  The head predicts that flow from the output and the
        # two warped anchors; training supervises it with the flow RIFE
        # estimates between the output and the true middle frame.
        if getattr(self, 'flow_cascade', False) and 'w0' in locals():
            with torch.autocast('cuda', enabled=False):
                # which modality won this pixel under the max-Y rule decides
                # whose correction the output owes
                yv = (0.299 * w0[:, 0:1] + 0.587 * w0[:, 1:2] + 0.114 * w0[:, 2:3])
                yi = (0.299 * wn[:, 0:1] + 0.587 * wn[:, 1:2] + 0.114 * wn[:, 2:3])
                sel = (yv >= yi).float()
                d_res, d_c, d_f = self.cascade_net(
                    output.float(), w0.float(), wn.float(),
                    vis_0.float(), vis_N.float(), ir_0.float(), ir_N.float(),
                    flow_01.float(), flow_10.float(), tau, sel)
            d_res, d_c = d_res.to(output.dtype), d_c.to(output.dtype)
            self._res_coarse = d_c
        elif getattr(self, 'residual_refine', False) and 'w0' in locals():
            conf = None
            if self._fb is not None:
                conf = self._fb['conf'].to(output.dtype)
                if conf.shape[-2:] != output.shape[-2:]:
                    conf = F.interpolate(conf, size=output.shape[-2:],
                                         mode='bilinear', align_corners=False)
                # One reference, two uses: an input channel for the head, and
                # (in train.py) the per-pixel weight of its target.
                self._fb_conf = conf.detach()
                # Gate: fully open where the cycle says the two ends disagree
                # about the motion, fully shut where they already agree.
                c = conf.detach().float()
                gate = ((self.fb_gate_hi - c)
                        / max(self.fb_gate_hi - self.fb_gate_lo, 1e-6)).clamp(0.0, 1.0)
                self._fb_gate = gate.to(output.dtype)
                st = self._temporal_stats
                st['fb_err_vis'] = float(self._fb['err_vis'].mean())
                st['fb_conf'] = float(self._fb['conf'].mean())
                st['fb_occl_vis'] = float(self._fb['occl_vis'].mean())
                st['fb_gate'] = float(gate.mean())
                if 'err_ir' in self._fb:
                    st['fb_err_ir'] = float(self._fb['err_ir'].mean())
                    st['fb_occl_ir'] = float(self._fb['occl_ir'].mean())
                    st['fb_route'] = float(self._fb['route'].mean())
            cf = None if conf is None else conf.float()
            with torch.autocast('cuda', enabled=False):
                if getattr(self, 'hyperbolic_refine', False):
                    aw = None
                    if self.hyp_anchor_w and self._fb is not None:
                        wv = self._fb['w_vis'].float()
                        wr = self._fb.get('w_rev_vis')
                        if wr is not None:
                            # Never calibrated, so only the ratio is used and the
                            # refiner clamps it into [0.2, 0.8]; an earlier hard
                            # selection on the same numbers collapsed at -10 dB.
                            aw = wv / (wv + wr.float() + 1e-6)
                    g = None if self._fb_gate is None else self._fb_gate.float()
                    d_res = self.refine_net(output.float(), w0.float(),
                                            wn.float(), cf, anchor_w=aw, gate=g)
                    # the loss must see the ball point, not the gated one: the
                    # gate is the weight, and teaching a pre-compensated field
                    # asks the head to divide by it.
                    self._res_raw = self.refine_net._p_raw
                    st = self._temporal_stats
                    st['hyp_gap'] = float((self.refine_net._p_a
                                           - self.refine_net._p_n).norm(1).mean())
                    st['hyp_abs'] = float(d_res.norm(dim=1).mean())
                    st['hyp_w'] = float(aw.mean()) if aw is not None else 0.5
                else:
                    d_res = self.refine_net(output.float(), w0.float(),
                                            wn.float(), conf)
            d_res = d_res.to(output.dtype)
            if (getattr(self, '_fb_gate', None) is not None
                    and not getattr(self, 'hyperbolic_refine', False)):
                # Spending the correction only where the cycle is broken: on
                # clean geometry the target is 0.14 px and warping by it costs
                # +0.0007 of error, measured.  The hyperbolic head applies the
                # same gate inside, as a fraction of its geodesic budget.
                d_res = d_res * self._fb_gate
            # detach: this copy only feeds the RIFE target, which is built
            # under no_grad.  Keeping the live tensor here held a second
            # full graph and pushed the cards to 10.9 / 11.26 GB, where the
            # last few iterations of an epoch stalled on allocation.
            self._pre_refine = output.detach()
            self._res_pred = d_res
            output = flow_warp(output, -d_res)

        if hasattr(self, '_debug_stats'):
            self._debug_stats.update(self._temporal_stats)

        return output

    def get_temporal_regularization(self):
        """Return the latest differentiable temporal anti-collapse loss."""
        return self._temporal_reg_loss

    def get_cov_regularization(self):
        """Opacity binarization + coverage-floor regularizer (ghosting fix).

        The renderer normalizes by the weight sum, so rendering is a weighted
        average of every Gaussian covering a pixel. Averaging a road Gaussian
        and a car Gaussian yields a half-transparent car edge, and no
        photometric loss can distinguish that from a correct opaque edge unless
        the per-Gaussian alpha is driven to the boundary.

        Returns a scalar tensor:
            4a(1-a)            penalise in-between alphas (push towards 0/1)
            + 0.1*relu(0.6-ā)  safety floor: stop alpha collapsing to 0, which
                               would make every pixel "low coverage" and route
                               the whole image through the 5x5 blur fill.
        """
        if not self.opacity_head or not getattr(self, '_alpha_regs', None):
            return None
        half_pen = torch.stack(self._alpha_regs).mean()
        a_mean = self._alpha_mean if self._alpha_mean is not None else 1.0
        floor_pen = torch.relu(torch.as_tensor(
            0.6 - a_mean, device=half_pen.device, dtype=half_pen.dtype))
        return half_pen + 0.1 * floor_pen

    def arm_flow_selfsup(self):
        """Ask the next forward() to cache what compute_flow_selfsup() needs."""
        self._flow_cache_armed = bool(self.residual_flow)

    def compute_flow_selfsup(self, vis_gt):
        """Self-supervised correction loss for the residual flow head.

        The pipeline moves content with a constant-velocity assumption: the
        displacement from the intermediate time back to endpoint 0 is just
        tau * flow_01. Measured on five large-motion clips (frame gap 8):

            warp(V0, -0.5*F01)            |err| 0.1628
            warp(V0, -1.0*F(0 -> GT))     |err| 0.1133

        so ~0.05 of error is purely the linear-motion assumption, and the
        frozen flow net can never fix it. ResidualFlowHead predicts exactly
        that deviation but had no supervision: the photometric loss does not
        tell the head which way to move content, and being zero-initialised it
        was a no-op, so it never moved at all. This closes the loop:

            pred_0 = warp(V0, -(tau*F01 + res_0))
            pred_N = warp(VN, -((1-tau)*F10 + res_N))
            L = sum(w * (|pred_0 - gt| + |pred_N - gt|)) / (sum(w0) + sum(wN))

        w = (1 + gain * min(|F|/ref, 1)) * in_bounds: static background, where
        the warp is already right and the term is mostly noise, nearly drops
        out; pixels whose source falls outside the frame are masked.

        Returns None when the head is disabled or nothing was cached.
        """
        cache = getattr(self, '_flow_cache', None)
        self._flow_cache = None
        if cache is None or not self.residual_flow:
            return None

        flow_01, flow_10, flow_res, vis_0, vis_N, tau = cache
        B, _, H, W = vis_0.shape
        t = tau.to(vis_0.dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(B)
        t = t.view(B, 1, 1, 1)

        res_0 = flow_res[:, 0:2]
        res_N = flow_res[:, 2:4]

        # Backward-warp convention: flow_warp(x, f) samples x at p + f, so the
        # forward displacement tau*flow + residual is negated here.
        flow_0t = -(t * flow_01 + res_0)
        flow_1t = -((1.0 - t) * flow_10 + res_N)
        pred_0 = flow_warp(vis_0, flow_0t)
        pred_N = flow_warp(vis_N, flow_1t)

        gt = vis_gt
        if gt.shape[-2:] != pred_0.shape[-2:]:
            gt = F.interpolate(gt, size=pred_0.shape[-2:],
                               mode='bilinear', align_corners=False)

        with torch.no_grad():
            # In-bounds mask: a source pixel outside the frame carries no info.
            ys = torch.arange(H, device=vis_0.device, dtype=vis_0.dtype).view(1, 1, H, 1)
            xs = torch.arange(W, device=vis_0.device, dtype=vis_0.dtype).view(1, 1, 1, W)
            inb = []
            for fl in (flow_0t, flow_1t):
                sy = ys + fl[:, 1:2]
                sx = xs + fl[:, 0:1]
                inb.append(((sy >= 0) & (sy <= H - 1) &
                            (sx >= 0) & (sx <= W - 1)).to(vis_0.dtype))
            mag = torch.max(flow_01.norm(dim=1, keepdim=True),
                            flow_10.norm(dim=1, keepdim=True))
            motion = (mag / max(self.flow_sup_motion_ref, 1e-6)).clamp(0.0, 1.0)
            w_base = 1.0 + self.flow_sup_motion_gain * motion

        w0 = w_base * inb[0]
        wN = w_base * inb[1]
        denom = w0.sum() + wN.sum() + 1e-6
        loss = ((pred_0 - gt).abs() * w0).sum() + ((pred_N - gt).abs() * wN).sum()
        loss = loss / denom

        with torch.no_grad():
            self._temporal_stats['flow_res_abs_mean'] = res_0.abs().mean().item()
            self._temporal_stats['flow_res_abs_max'] = res_0.abs().max().item()
            self._temporal_stats['flow_sup_w_mean'] = (w0.mean() + wN.mean()).item() * 0.5
            # Endpoint->middle warp error with and without the learned residual:
            # an apples-to-apples monitor of what the head is actually buying.
            base = flow_warp(vis_0, -t * flow_01)
            self._temporal_stats['flow_err_base'] = (base - gt).abs().mean().item()
            with_res = flow_warp(vis_0, -(t * flow_01.detach() + res_0.detach()))
            self._temporal_stats['flow_err_res'] = (with_res - gt).abs().mean().item()
        return loss

    def get_aow_regularization(self):
        """Regularize the learned AOW window map.

        How much window a region needs depends on how much it moves. Static
        background wants ~1 (a wider window only lets the offset wander and
        blurs the result), while a fast moving region wants the full range so
        the offset can span the real displacement.

        The original (w - 1).abs().mean() cannot express that. w is a softmax
        mixture over {1..10}, so it is always >= 1 and the abs() never binds:
        the term is just (w - 1).mean(), a constant pull towards the smallest
        window that fights large motion head-on.

        Modes:
            l1           - legacy (w - 1).abs().mean(), kept for ablation.
            hinge        - relu(w - cap): window is free below a global cap.
            motion_hinge - relu(w - allowed(motion)), where allowed ramps from
                1 to cap with the normalized flow magnitude. Static pixels are
                still pushed to 1, moving ones may open the window as far as
                they need. This is the default.
        """
        # Regularize the *raw learned* window only; the motion modulation is
        # deterministic and must not be pulled back toward 1 by the loss.
        w_map = getattr(self, 'current_w_map_raw', None)
        if w_map is None:
            return None

        if self.aow_penalty == 'l1':
            return (w_map - 1.0).abs().mean()

        if self.aow_penalty == 'hinge':
            return torch.relu(w_map - self.aow_window_cap).mean()

        # motion_hinge (default)
        motion = getattr(self, 'current_motion_norm', None)
        if motion is None:
            # No flow available (e.g. first step); fall back to the global cap.
            return torch.relu(w_map - self.aow_window_cap).mean()
        if motion.shape[-2:] != w_map.shape[-2:]:
            motion = F.interpolate(motion, size=w_map.shape[-2:],
                                   mode='bilinear', align_corners=False)
        allowed = 1.0 + (self.aow_window_cap - 1.0) * motion
        return torch.relu(w_map - allowed).mean()

    def get_aux_outputs(self):
        """Return latest auxiliary visible/infrared reconstructions (removed)."""
        return self._aux_outputs
