"""Verify the temporal-consistency term end to end and report its magnitude.

Builds the model + FusionLoss exactly like train.py, runs both taus on a real
batch, and prints every loss component so we can pick a sane lambda_tc.

Usage: python verify_tc.py [lambda_tc]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / 'train.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

import torch
import yaml
from torch.utils.data import DataLoader

import datasets
import models
import train as T

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
CKPT = sys.argv[2] if len(sys.argv) > 2 else None
cfg = yaml.safe_load(open('configs/train/train-m3svd-fusion.yaml'))
cfg['batch_size'] = 4

ds = datasets.make(cfg['train_dataset'], {'augment': False})
loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

model = models.make(cfg['model']).cuda().eval()
if CKPT:
    ck = torch.load(CKPT, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    miss = model.load_state_dict(sd, strict=False)
    print(f'loaded {CKPT} (missing={len(miss.missing_keys)})')
crit = T.FusionLoss(
    lambda_int=cfg.get('lambda_int', 1.0),
    lambda_color=cfg.get('lambda_color', 1.0),
    lambda_grad=cfg.get('lambda_grad', 2.0),
    lambda_aux_vis=cfg.get('lambda_aux_vis', 0.0),
    lambda_aux_ir=cfg.get('lambda_aux_ir', 0.0),
    lambda_aow=cfg.get('lambda_aow', 0.0),
    lambda_edge=cfg.get('lambda_edge', 0.0),
    lambda_tc=lam,
)

batch = next(iter(loader))
v0 = batch['vis_anchor0'].cuda()
i0 = batch['ir_anchor0'].cuda()
vN = batch['vis_anchor1'].cuda()
iN = batch['ir_anchor1'].cuda()
vg = batch['vis_gt'].cuda()
ig = batch['ir_gt'].cuda()
vg2 = batch['vis_gt2'].cuda()
ig2 = batch['ir_gt2'].cuda()
tau = batch['tau'].cuda()
tau2 = batch['tau2'].cuda()
scale = batch['scale'].cuda()

print('tau  =', [round(float(t), 3) for t in tau])
print('tau2 =', [round(float(t), 3) for t in tau2])

with torch.no_grad():
    f1 = model(v0, i0, vN, iN, scale=scale, tau=tau)
    aux = model.get_aux_outputs()
    f2 = model(v0, i0, vN, iN, scale=scale, tau=tau2)
    loss, d = crit(f1, vg, ig, aux_outputs=aux, fused2=f2, vis_gt2=vg2, ir_gt2=ig2)

print(f'\n{"component":<14} {"value":>9} {"weighted":>9}')
print('-' * 36)
w = {'loss_int': cfg.get('lambda_int', 1.0), 'loss_color': cfg.get('lambda_color', 1.0),
     'loss_grad': cfg.get('lambda_grad', 2.0), 'loss_tc': lam,
     'loss_aux_vis': cfg.get('lambda_aux_vis', 0.0),
     'loss_aux_ir': cfg.get('lambda_aux_ir', 0.0)}
for k in ('loss_int', 'loss_color', 'loss_grad', 'loss_aux_vis', 'loss_aux_ir', 'loss_tc'):
    print(f'{k:<14} {d[k]:>9.5f} {d[k] * w[k]:>9.5f}')
print(f'{"loss_total":<14} {d["loss_total"]:>9.5f}')

# what does a *zero* consistency term look like? compare the two outputs directly
with torch.no_grad():
    diff = (f2 - f1).abs().mean().item()
    tdiff = (vg2 - vg).abs().mean().item()
print(f'\n|f(tau2)-f(tau1)| mean = {diff:.5f}')
print(f'|gt(tau2)-gt(tau1)| mean = {tdiff:.5f}   (should be similar; tc penalises the gap)')
