"""Single-GPU probe: which trainable parameters receive no gradient?

Runs a real forward/backward with the real loss and the real dataset, then
lists every trainable parameter whose gradient is missing or exactly zero.
If the encoder's later residual blocks show up here, the model itself is
leaving capacity unused (not a DDP artefact).

Usage: python diag_grad2.py [config]
"""
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import yaml  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import datasets  # noqa: E402
from models import make  # noqa: E402
from train import FusionLoss  # noqa: E402

cfg_path = sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-fusion.yaml'
cfg = yaml.safe_load(open(cfg_path))

ds = datasets.make(cfg['train_dataset'])
dl = DataLoader(ds, batch_size=2, num_workers=2, shuffle=False)
b = next(iter(dl))

dev = 'cuda'
model = make(cfg['model']).to(dev).train()

def T(x):
    return x.unsqueeze(0).to(dev) if x.dim() == 3 else x.to(dev)

out = model(T(b['vis_anchor0']), T(b['ir_anchor0']),
            T(b['vis_anchor1']), T(b['ir_anchor1']),
            scale=T(b['scale']), tau=T(b['tau']))

crit = FusionLoss(lambda_int=cfg.get('lambda_int', 1.0),
                  lambda_color=cfg.get('lambda_color', 1.0),
                  lambda_grad=cfg.get('lambda_grad', 2.0),
                  lambda_temporal=0.0,
                  lambda_aux_vis=cfg.get('lambda_aux_vis', 0.0),
                  lambda_aux_ir=cfg.get('lambda_aux_ir', 0.0),
                  lambda_aow=cfg.get('lambda_aow', 0.0),
                  lambda_edge=cfg.get('lambda_edge', 0.0),
                  edge_gamma=cfg.get('edge_gamma', 1.0))
loss, ld = crit(out, T(b['vis_gt']), T(b['ir_gt']),
                temporal_loss=model.get_temporal_regularization(),
                aux_outputs=model.get_aux_outputs(),
                aow_loss=model.get_aow_regularization())
loss.backward()

print('loss:', {k: round(v, 4) for k, v in ld.items()})
print()
none_grad, zero_grad = [], []
for i, (n, p) in enumerate(model.named_parameters()):
    if not p.requires_grad:
        continue
    if p.grad is None:
        none_grad.append((i, n, tuple(p.shape)))
    elif p.grad.abs().sum().item() == 0:
        zero_grad.append((i, n, tuple(p.shape)))

print(f'trainable params: {sum(1 for _, p in model.named_parameters() if p.requires_grad)}')
print(f'grad is None      : {len(none_grad)}')
for x in none_grad[:40]:
    print('   ', x)
print(f'grad exactly zero : {len(zero_grad)}')
for x in zero_grad[:40]:
    print('   ', x)
