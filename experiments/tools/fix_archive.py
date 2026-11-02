"""Fix the one-level-deep nesting introduced while moving directories
(ARC/<name>/<name>/... -> ARC/<name>/...)."""
import os
import shutil

ARC = '/home/zeyang/code/GaussianFusion/archive/2026-10-27'
fixed = []

for name in sorted(os.listdir(ARC)):
    outer = os.path.join(ARC, name)
    inner = os.path.join(outer, name)
    if not os.path.isdir(outer) or not os.path.isdir(inner):
        continue
    entries = os.listdir(outer)
    if entries != [name]:
        continue  # keep anything that already has real content alongside
    for sub in os.listdir(inner):
        s = os.path.join(inner, sub)
        d = os.path.join(outer, sub)
        if os.path.exists(d):
            continue
        shutil.move(s, d)
    os.rmdir(inner)
    fixed.append(name)

print('flattened:', fixed if fixed else 'nothing')
for n in ('ovf2_E_noshift', 'ovf2_A_base', 'p1_base', 'overfit_single'):
    p = os.path.join(ARC, n)
    if os.path.isdir(p):
        print(n, '->', sorted(os.listdir(p))[:8])
