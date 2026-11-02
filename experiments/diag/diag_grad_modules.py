"""逐模块梯度诊断：定位高斯渲染路径上哪一段梯度断了。"""
import os
import re
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

if not hasattr(torch.amp, 'custom_fwd'):
    _f = torch.cuda.amp.custom_fwd
    torch.amp.custom_fwd = lambda fwd=None, **kw: _f(fwd, **{k: v for k, v in kw.items() if k != 'device_type'})
    _b = torch.cuda.amp.custom_bwd
    torch.amp.custom_bwd = lambda inp=None, out=None, **kw: _b(inp, out, **{k: v for k, v in kw.items() if k != 'device_type'})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overfit_single import build_model

KEYS = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']

device = torch.device('cuda')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
model = build_model().to(device)
model.train()

sample = torch.load('/home/zeyang/code/GaussianFusion/overfit_single/sample.pt')
b = {k: sample[k].unsqueeze(0).to(device) for k in KEYS}
tau = sample['tau'].to(device)
scale = sample['scale'].unsqueeze(0).to(device)

fused = model(b['vis_anchor0'], b['ir_anchor0'], b['vis_anchor1'], b['ir_anchor1'],
              scale=scale, tau=tau)
loss = F.l1_loss(fused, b['vis_gt'])
loss.backward()
torch.cuda.synchronize()

groups = defaultdict(lambda: [0, 0, 0.0])   # name -> [n_params, n_with_grad, total_abs_grad]
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    top = name.split('.')[0]
    g = groups[top]
    g[0] += 1
    if p.grad is not None and p.grad.abs().sum().item() > 0:
        g[1] += 1
        g[2] += p.grad.abs().sum().item()

print(f'{"module":28s} {"params":>7s} {"with_grad":>10s} {"sum|grad|":>12s}')
for k, (n, ng, s) in sorted(groups.items(), key=lambda kv: kv[1][0], reverse=True):
    flag = '' if ng == n else ('  <-- 部分/全部无梯度' if ng == 0 else '  <-- 部分无梯度')
    print(f'{k:28s} {n:7d} {ng:10d} {s:12.4e}{flag}')

print('\n--- 高斯渲染相关参数明细 ---')
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    if not re.match(r'^(color|cov|cra|multiscale_offset|flow_residual|window|.*head.*)', name):
        continue
    g = p.grad
    gs = 0.0 if g is None else g.abs().sum().item()
    print(f'  {name:52s} |grad|={gs:.3e}')
