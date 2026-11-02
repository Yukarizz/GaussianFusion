"""Reproduce the double-forward in-place error with anomaly detection on.

train.py does `fused = model(tau)` then `fused2 = model(tau2)` and backprops
through both. With the full config that dies with
  "one of the variables needed for gradient computation has been modified by an
   inplace operation: [torch.cuda.FloatTensor [730, 3]] is at version 3"

This runs the exact same two forwards + backward with autograd anomaly
detection so the offending op is printed.

Usage: python repro_tc_anomaly.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
import yaml
from torch.utils.data import DataLoader

import datasets
import models
import train as T

torch.autograd.set_detect_anomaly(True)

cfg = yaml.safe_load(open('configs/train/train-m3svd-fusion.yaml'))
ds = datasets.make(cfg['train_dataset'], {'augment': False})
batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))

dev = 'cuda'
model = models.make(cfg['model']).to(dev).train()
crit = T.FusionLoss(
    lambda_int=cfg.get('lambda_int', 1.0),
    lambda_color=cfg.get('lambda_color', 1.0),
    lambda_grad=cfg.get('lambda_grad', 2.0),
    lambda_aux_vis=cfg.get('lambda_aux_vis', 0.0),
    lambda_aux_ir=cfg.get('lambda_aux_ir', 0.0),
    lambda_aow=cfg.get('lambda_aow', 0.0),
    lambda_edge=cfg.get('lambda_edge', 0.0),
    lambda_tc=cfg.get('lambda_tc', 0.0),
)

v0 = batch['vis_anchor0'].to(dev)
i0 = batch['ir_anchor0'].to(dev)
vN = batch['vis_anchor1'].to(dev)
iN = batch['ir_anchor1'].to(dev)
vg = batch['vis_gt'].to(dev)
ig = batch['ir_gt'].to(dev)
vg2 = batch['vis_gt2'].to(dev)
ig2 = batch['ir_gt2'].to(dev)
tau = batch['tau'].to(dev)
tau2 = batch['tau2'].to(dev)
scale = batch['scale'].to(dev)

print('gau_dict version before:', model.gau_dict._version)
f1 = model(v0, i0, vN, iN, scale=scale, tau=tau)
print('after forward 1        :', model.gau_dict._version)
aux = model.get_aux_outputs()
f2 = model(v0, i0, vN, iN, scale=scale, tau=tau2)
print('after forward 2        :', model.gau_dict._version)

loss, d = crit(f1, vg, ig, aux_outputs=aux, fused2=f2, vis_gt2=vg2, ir_gt2=ig2)
print('loss', round(d['loss_total'], 4), 'tc', round(d['loss_tc'], 5))
loss.backward()
print('backward OK')
