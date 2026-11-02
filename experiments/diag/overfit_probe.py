"""过拟合冻结原因探针：逐 10 步打印渲染管线内部状态。"""
import os
import sys

import torch
import torch.nn.functional as F

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **{k: v for k, v in kw.items() if k != 'device_type'})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models.gaussian_fusion as gf
from overfit_single import build_model
from train import FusionLoss

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

state = {}
orig_proj = gf.project_gaussians_2d


def wrapped(means2d, L, H, W, tb, clip=0.01):
    out = orig_proj(means2d, L, H, W, tb, clip)
    xys, depths, radii, conics, nth = out
    state['nth'] = int(nth.sum().item())
    state['radii_max'] = float(radii.max().item())
    state['xys_finite'] = bool(torch.isfinite(xys).all().item())
    state['xys_absmax'] = float(xys.abs().max().item())
    state['means_finite'] = bool(torch.isfinite(means2d).all().item())
    state['L_finite'] = bool(torch.isfinite(L).all().item())
    return out


gf.project_gaussians_2d = wrapped

SEED = int(os.environ.get('SEED', '0'))
STEPS = int(os.environ.get('STEPS', '300'))
torch.manual_seed(SEED)
import random as _r
_r.seed(SEED)
print('SEED =', SEED, '| STEPS =', STEPS)

device = torch.device('cuda')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
model = build_model().to(device)
model.train()

sample = torch.load('/home/zeyang/code/GaussianFusion/overfit_single/sample.pt')
b = {k: sample[k].unsqueeze(0).to(device) for k in KEYS}
tau = sample['tau'].to(device)
scale = sample['scale'].unsqueeze(0).to(device)

criterion = FusionLoss(lambda_int=1.0, lambda_color=1.0, lambda_grad=2.0,
                       lambda_temporal=0.0, lambda_aux_vis=1.0,
                       lambda_aux_ir=1.0, lambda_aow=0.0)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=1e-3)
EVAL_SWITCH = os.environ.get('EVAL_SWITCH', '0') == '1'
COSINE = os.environ.get('COSINE', '0') == '1'
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6000, eta_min=1e-4) if COSINE else None
print('EVAL_SWITCH =', EVAL_SWITCH, '| COSINE =', COSINE)

print('step | total   int     grad    | fused mean   std  | nth    radii  w_map(mean/min/max)      | finite')
for step in range(1, STEPS + 1):
    opt.zero_grad(set_to_none=True)
    fused = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
                  scale=scale, tau=tau)
    aux = model.get_aux_outputs()
    loss, ld = criterion(fused, b['vis_gt'], b['ir_gt'],
                         temporal_loss=model.get_temporal_regularization(),
                         aux_outputs=aux, aow_loss=model.get_aow_regularization())
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    opt.step()
    if sched is not None:
        sched.step()
    if EVAL_SWITCH and step % 25 == 0:
        model.eval()
        with torch.no_grad():
            _ = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
                      scale=scale, tau=tau)
        model.train()

    if step % 25 == 0 or step == 1:
        w = getattr(model, 'current_w_map', None)
        ws = ('n/a' if w is None else
              f'{w.mean().item():.2f}/{w.min().item():.2f}/{w.max().item():.2f}')
        print(f'{step:4d} | {ld["loss_total"]:.4f} {ld["loss_int"]:.4f} {ld["loss_grad"]:.4f} | '
              f'{fused.mean().item():.4f} {fused.std().item():.4f} | '
              f'{state.get("nth", 0):6d} {state.get("radii_max", 0):5.2f} {ws:20s} | '
              f'means={state.get("means_finite")} L={state.get("L_finite")} '
              f'xys={state.get("xys_finite")} xysmax={state.get("xys_absmax", 0):.1f} '
              f'gnorm={gn.item():.2e}', flush=True)

print(f'SUMMARY seed={SEED} nth={state.get("nth", 0)} xysmax={state.get("xys_absmax", 0):.1f} '
      f'fused_mean={fused.mean().item():.4f} fused_std={fused.std().item():.4f} '
      f'int={ld["loss_int"]:.4f} grad={ld["loss_grad"]:.4f} total={ld["loss_total"]:.4f} '
      f'{"EXPLODED(输出恒为0)" if state.get("nth", 0) == 0 else "alive"}')
