"""Add a temporal-consistency loss (GT-anchored first-difference matching).

Why this form
-------------
The three candidates were:
  1. adjacent-tau output consistency anchored on the GT temporal derivative
  2. differentiable forward-backward flow consistency
  3. Gaussian-parameter temporal smoothing

(2) is impossible as written: fb_err is computed entirely from the *frozen*
SpyNet, so a loss on it yields no gradient. (3) is only a proxy — smooth
parameters do not guarantee a smooth image, and it can suppress real
acceleration.

So we implement (1). For the same triplet we render tau_k and tau_{k+1}, both of
which correspond to REAL ground-truth frames, and match the temporal difference:

    L_tc = | [f(tau2) - f(tau1)]_Y  -  [T(tau2) - T(tau1)]_Y |,   T = max(Y_vis, Y_ir)

This is the temporal counterpart of the existing spatial Sobel loss: static
regions are pushed to zero difference (kills flicker), moving regions may move
as much as the ground truth does (no over-smoothing).
"""
import io
import re
import sys

GF = '/home/zeyang/code/GaussianFusion'
DS = f'{GF}/datasets/m3svd_temporal_fusion.py'
TR = f'{GF}/train.py'
CFG = f'{GF}/configs/train/train-m3svd-fusion.yaml'
DBG = f'{GF}/configs/train/train-dbg.yaml'


def must_replace(s, old, new, tag, count=1):
    if old not in s:
        raise SystemExit(f'ANCHOR MISSING [{tag}]')
    if new in s:
        print(f'  skip (already patched): {tag}')
        return s
    print(f'  ok: {tag}')
    return s.replace(old, new, count)


# ---------------------------------------------------------------- dataset
s = io.open(DS, encoding='utf-8').read()

s = must_replace(
    s,
    """        k = random.randint(1, N - 1)
        tau = k / N""",
    """        k = random.randint(1, N - 1)
        tau = k / N
        # Neighbouring instant for the temporal-consistency loss. k2 also maps
        # to a REAL ground-truth frame, so the temporal difference target is
        # measured, not fabricated.
        k2 = k + 1 if k + 1 <= N - 1 else k - 1
        tau2 = k2 / N""",
    'ds: k2/tau2')

s = must_replace(
    s,
    """        vis_gt = self._load_frame(self.vis_modality, video_id, i + k)
        ir_gt = self._load_frame(self.ir_modality, video_id, i + k)""",
    """        vis_gt = self._load_frame(self.vis_modality, video_id, i + k)
        ir_gt = self._load_frame(self.ir_modality, video_id, i + k)
        vis_gt2 = self._load_frame(self.vis_modality, video_id, i + k2)
        ir_gt2 = self._load_frame(self.ir_modality, video_id, i + k2)""",
    'ds: load gt2')

s = must_replace(
    s,
    """        vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt = self._spatial_sample(
            [vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt]
        )""",
    """        vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, vis_gt2, ir_gt2 = self._spatial_sample(
            [vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, vis_gt2, ir_gt2]
        )""",
    'ds: spatial_sample gt2')

s = must_replace(
    s,
    """            vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt = self._augment(
                vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt
            )""",
    """            vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, vis_gt2, ir_gt2 = self._augment(
                vis_0, ir_0, vis_N, ir_N, vis_gt, ir_gt, vis_gt2, ir_gt2
            )""",
    'ds: augment gt2')

s = must_replace(
    s,
    """            'tau': torch.tensor(tau, dtype=torch.float32),""",
    """            'vis_gt2': vis_gt2,
            'ir_gt2': ir_gt2,
            'tau': torch.tensor(tau, dtype=torch.float32),
            'tau2': torch.tensor(tau2, dtype=torch.float32),""",
    'ds: return keys')

io.open(DS, 'w', encoding='utf-8').write(s)

# ---------------------------------------------------------------- train.py
s = io.open(TR, encoding='utf-8').read()

s = must_replace(
    s,
    """                 lambda_aow=0.0, lambda_edge=0.0, edge_gamma=1.0, channels=3):""",
    """                 lambda_aow=0.0, lambda_edge=0.0, edge_gamma=1.0,
                 lambda_tc=0.0, channels=3):""",
    'train: FusionLoss signature')

s = must_replace(
    s,
    """        self.lambda_edge = lambda_edge""",
    """        self.lambda_edge = lambda_edge
        # Temporal consistency: match the frame-to-frame difference of the
        # output against that of the target. Temporal counterpart of loss_grad.
        self.lambda_tc = lambda_tc""",
    'train: store lambda_tc')

s = must_replace(
    s,
    """    def forward(self, fused, vis_gt, ir_gt, temporal_loss=None, aux_outputs=None,
                aow_loss=None):""",
    """    def forward(self, fused, vis_gt, ir_gt, temporal_loss=None, aux_outputs=None,
                aow_loss=None, fused2=None, vis_gt2=None, ir_gt2=None):""",
    'train: forward signature')

s = must_replace(
    s,
    """        loss_aow = fused.new_tensor(0.0)""",
    """        # ==========================================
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

        loss_aow = fused.new_tensor(0.0)""",
    'train: tc loss body')

s = must_replace(
    s,
    """            'loss_temporal': temporal_loss.detach().item(),""",
    """            'loss_temporal': temporal_loss.detach().item(),
            'loss_tc': loss_tc.detach().item(),""",
    'train: log loss_tc')

s = must_replace(
    s,
    """        lambda_edge=config.get('lambda_edge', 0.0),""",
    """        lambda_edge=config.get('lambda_edge', 0.0),
        lambda_tc=config.get('lambda_tc', 0.0),""",
    'train: criterion lambda_tc')

s = must_replace(
    s,
    """            f'lambda_aow={criterion.lambda_aow}')""",
    """            f'lambda_aow={criterion.lambda_aow}, '
            f'lambda_tc={criterion.lambda_tc}')""",
    'train: log weights')

# Averager containers (train + val)
s = s.replace("""        'loss_temporal': Averager(),""",
              """        'loss_temporal': Averager(),
        'loss_tc': Averager(),""")

# ---- train loop
s = must_replace(
    s,
    """        tau = batch['tau'].to(device, non_blocking=True)
        scale = batch['scale'].to(device, non_blocking=True)""",
    """        tau = batch['tau'].to(device, non_blocking=True)
        scale = batch['scale'].to(device, non_blocking=True)
        tau2 = batch['tau2'].to(device, non_blocking=True) if 'tau2' in batch else None
        vis_gt2 = batch['vis_gt2'].to(device, non_blocking=True) if 'vis_gt2' in batch else None
        ir_gt2 = batch['ir_gt2'].to(device, non_blocking=True) if 'ir_gt2' in batch else None""",
    'train: load tau2 batch')

s = must_replace(
    s,
    """            temporal_loss = raw_model.get_temporal_regularization() if hasattr(raw_model, 'get_temporal_regularization') else None
            aux_outputs = raw_model.get_aux_outputs() if hasattr(raw_model, 'get_aux_outputs') else None
            aow_loss = raw_model.get_aow_regularization() if hasattr(raw_model, 'get_aow_regularization') else None""",
    """            temporal_loss = raw_model.get_temporal_regularization() if hasattr(raw_model, 'get_temporal_regularization') else None
            aux_outputs = raw_model.get_aux_outputs() if hasattr(raw_model, 'get_aux_outputs') else None
            aow_loss = raw_model.get_aow_regularization() if hasattr(raw_model, 'get_aow_regularization') else None
            # Second render at the neighbouring tau. get_aux_outputs() returned
            # the dict object of the first pass, and the next forward rebinds
            # self._aux_outputs, so the reference above stays valid.
            if criterion.lambda_tc > 0 and tau2 is not None:
                fused2 = model(vis_0, ir_0, vis_N, ir_N, scale=scale, tau=tau2)
            else:
                fused2 = None""",
    'train: second forward')

s = must_replace(
    s,
    """            loss, loss_dict = criterion(fused, vis_gt, ir_gt,
                                       temporal_loss=temporal_loss,
                                       aux_outputs=aux_outputs,
                                       aow_loss=aow_loss)""",
    """            loss, loss_dict = criterion(fused, vis_gt, ir_gt,
                                       temporal_loss=temporal_loss,
                                       aux_outputs=aux_outputs,
                                       aow_loss=aow_loss,
                                       fused2=fused2, vis_gt2=vis_gt2, ir_gt2=ir_gt2)""",
    'train: criterion call')

# ---- val loop
s = must_replace(
    s,
    """        aow_loss = model.get_aow_regularization() if hasattr(model, 'get_aow_regularization') else None
        loss, loss_dict = criterion(fused, vis_gt, ir_gt,
                       temporal_loss=temporal_loss,
                       aux_outputs=aux_outputs,
                       aow_loss=aow_loss)""",
    """        aow_loss = model.get_aow_regularization() if hasattr(model, 'get_aow_regularization') else None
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
                       fused2=fused2, vis_gt2=vis_gt2, ir_gt2=ir_gt2)""",
    'val: second forward + criterion')

io.open(TR, 'w', encoding='utf-8').write(s)

# ---------------------------------------------------------------- configs
for path, weight in ((CFG, '1.0'), (DBG, '1.0')):
    s = io.open(path, encoding='utf-8').read()
    if re.search(r'(?m)^lambda_tc:', s):
        print(f'  skip (already patched): {path}')
    else:
        s = re.sub(r'(?m)^(lambda_edge:.*)$',
                   r'\1\nlambda_tc: ' + weight +
                   '                # 时间一致性：相邻 tau 输出差分匹配目标差分（治闪烁）',
                   s, count=1)
        io.open(path, 'w', encoding='utf-8').write(s)
        print(f'  ok: {path} lambda_tc={weight}')

import ast
for p in (DS, TR):
    ast.parse(io.open(p, encoding='utf-8').read())
print('SYNTAX OK')
