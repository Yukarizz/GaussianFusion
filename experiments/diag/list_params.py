"""Which parameters never receive a gradient (DDP refused to run)?"""
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import yaml  # noqa: E402
from models import make  # noqa: E402

cfg = yaml.safe_load(open('configs/train/train-m3svd-fusion.yaml'))
m = make(cfg['model'])

target = {0, 1} | set(range(114, 126))
for i, (n, p) in enumerate(m.named_parameters()):
    flag = ' <<< NO GRAD' if i in target else ''
    if i in target or not p.requires_grad:
        print(f'{i:>4} {n:<60} {tuple(p.shape)} '
              f'{"trainable" if p.requires_grad else "FROZEN"}{flag}')

print()
print('total params:', sum(1 for _ in m.named_parameters()))
print('frozen      :', sum(1 for _, p in m.named_parameters() if not p.requires_grad))
