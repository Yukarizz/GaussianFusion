"""Promote color_shift from an env-var hack to a real model/config option.

- GaussianFusion.__init__ gains a `color_shift` argument (default 2.0 = the
  legacy behaviour); the env var still wins so the overfit harness can flip it.
- overfit_single.build_model passes it through.
- the real training YAML sets color_shift: 0.0 (the fix validated by exp E).
"""
import io
import re

ROOT = '/home/zeyang/code/GaussianFusion'

# ---- 1) model -------------------------------------------------------------
P = f'{ROOT}/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

old_sig = "                 cov_temperature=10.0,\n                 cra_temperature=10.0):"
new_sig = ("            cov_temperature=10.0,\n"
           "            cra_temperature=10.0,\n"
           "            color_shift=2.0):")
if new_sig in s:
    print('model signature already patched')
else:
    if old_sig not in s:
        raise SystemExit('model signature anchor not found')
    s = s.replace(old_sig, new_sig, 1)
    print('model signature patched')

old_attr = "self.color_shift = float(os.environ.get('OVERFIT_COLOR_SHIFT', '2.0'))"
new_attr = ("self.color_shift = float(os.environ.get('OVERFIT_COLOR_SHIFT',\n"
            "                                             str(color_shift)))")
if old_attr in s:
    s = s.replace(old_attr, new_attr, 1)
    print('model attribute patched')
else:
    print('model attribute already ok')

io.open(P, 'w', encoding='utf-8').write(s)

# ---- 2) overfit harness ---------------------------------------------------
P = f'{ROOT}/overfit_single.py'
s = io.open(P, encoding='utf-8').read()
anchor = "            'cra_temperature': float(os.environ.get('OVERFIT_CRA_TEMP', '10')),"
if "'color_shift'" not in s:
    if anchor not in s:
        raise SystemExit('overfit anchor not found')
    s = s.replace(
        anchor,
        anchor + "\n            'color_shift': float(os.environ.get('OVERFIT_COLOR_SHIFT', '0.0')),",
        1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('overfit_single patched')
else:
    print('overfit_single already ok')

# ---- 3) training config ----------------------------------------------------
P = f'{ROOT}/configs/train/train-m3svd-fusion.yaml'
s = io.open(P, encoding='utf-8').read()
if 'color_shift' not in s:
    anchor = "    cov_temperature: 10.0\n    cra_temperature: 10.0"
    if anchor not in s:
        raise SystemExit('yaml anchor not found')
    s = s.replace(anchor, anchor + "\n    # 颜色头 sigmoid(logits - shift)：shift=2.0 会把 logits(std~2.4, 极值±38)\n"
                  "    # 压成近二值噪声，导致每高斯颜色变成空间噪声 -> 渲染糊。\n"
                  "    # 实测 shift=0 时单样本 PSNR(对融合目标) 21.38 dB，shift=2.0 仅 12.41 dB。\n"
                  "    color_shift: 0.0", 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('yaml patched')
else:
    print('yaml already ok')
