"""Which submodules are invoked more than once inside a single forward?

DDP marks a parameter "ready" once per backward graph contribution, so a
module whose weights are used by two different call sites in the same forward
makes the DDP backward fail with "Expected to mark a variable ready only
once".  Call the model once and count every submodule invocation.

Usage: python diag_calls.py [config]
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

cfg_path = sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-fusion.yaml'
cfg = yaml.safe_load(open(cfg_path))

ds = datasets.make(cfg['train_dataset'])
dl = DataLoader(ds, batch_size=1, num_workers=0, shuffle=False)
b = next(iter(dl))

model = make(cfg['model']).cuda().train()

counts = {}
handles = []


def make_hook(name):
    def hook(mod, inp, out):
        counts[name] = counts.get(name, 0) + 1
    return hook


for name, mod in model.named_modules():
    if name:
        handles.append(mod.register_forward_hook(make_hook(name)))


def T(x):
    return x.unsqueeze(0).cuda() if x.dim() == 3 else x.cuda()


with torch.no_grad():
    model(T(b['vis_anchor0']), T(b['ir_anchor0']),
          T(b['vis_anchor1']), T(b['ir_anchor1']),
          scale=T(b['scale']), tau=T(b['tau']))

for h in handles:
    h.remove()

multi = {k: v for k, v in counts.items() if v > 1}
print(f'modules called: {len(counts)}   called more than once: {len(multi)}')
print()
for k, v in sorted(multi.items(), key=lambda kv: -kv[1]):
    print(f'{v:>3}x  {k}')

# which *leaf* modules (own parameters) are the offenders
print()
print('--- leaf modules with own params, called >1 ---')
for k, v in sorted(multi.items(), key=lambda kv: -kv[1]):
    mod = model.get_submodule(k) if hasattr(model, 'get_submodule') else dict(model.named_modules())[k]
    n_p = sum(p.numel() for p in mod.parameters(recurse=False))
    if n_p:
        print(f'{v:>3}x  {k}   ({n_p} params)')
