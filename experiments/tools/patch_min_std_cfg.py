"""Make min_std_base a real config option (same treatment as color_shift),
so the validated "sharper Gaussians" setting can be used by the real training
run instead of an env var.

H experiment result: min_std_base 0.5 -> +5.96 dB over alpha blending,
0.96 dB from the theoretical ceiling (E with 0.85 was 1.25 dB away).
"""
import io
import ast

ROOT = '/home/zeyang/code/GaussianFusion'

# ---- model ---------------------------------------------------------------
P = f'{ROOT}/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

if 'min_std_base=0.85' not in s:
    old = ("                 cov_temperature=10.0,\n"
           "                 cra_temperature=10.0,\n"
           "                 color_shift=2.0):")
    new = ("                 cov_temperature=10.0,\n"
           "                 cra_temperature=10.0,\n"
           "                 color_shift=2.0,\n"
           "                 min_std_base=0.85):")
    if old in s:
        s = s.replace(old, new, 1)
        print('signature patched')
    else:
        print('SIGNATURE NOT FOUND')

    old = "self.min_std_base = float(os.environ.get('OVERFIT_MIN_STD_BASE', '0.85'))"
    new = ("self.min_std_base = float(os.environ.get('OVERFIT_MIN_STD_BASE',\n"
           "                                             str(min_std_base)))")
    if old in s:
        s = s.replace(old, new, 1)
        print('attribute patched')
    else:
        print('ATTRIBUTE NOT FOUND')

    io.open(P, 'w', encoding='utf-8').write(s)
ast.parse(io.open(P, encoding='utf-8').read())
print('model SYNTAX OK')

# ---- training yaml -------------------------------------------------------
P = f'{ROOT}/configs/train/train-m3svd-fusion.yaml'
s = io.open(P, encoding='utf-8').read()
if 'min_std_base' not in s:
    anchor = "    color_shift: 0.0"
    s = s.replace(anchor, anchor
                  + "\n    # 高斯标准差下限（输出像素）。网格间距只有 2px，下限 0.85 会让每个高斯\n"
                  + "    # 覆盖约 3 倍间距 -> 过度重叠 -> 糊。降到 0.5 后单样本实测：\n"
                  + "    # 对融合目标 PSNR 21.38->21.68 dB，距理论上限 1.25->0.96 dB。\n"
                  + "    min_std_base: 0.5", 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('yaml patched')
else:
    print('yaml already ok')

# ---- overfit harness: pass it through ----------------------------------
P = f'{ROOT}/experiments/overfit_single.py'
s = io.open(P, encoding='utf-8').read()
if "'min_std_base'" not in s:
    anchor = "            'color_shift': float(os.environ.get('OVERFIT_COLOR_SHIFT', '0.0')),"
    s = s.replace(anchor, anchor
                  + "\n            'min_std_base': float(os.environ.get('OVERFIT_MIN_STD_BASE', '0.85')),", 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('overfit harness patched')
else:
    print('overfit harness already ok')

# ---- compare_ckpts: script moved into experiments/ ----------------------
P = f'{ROOT}/experiments/compare_ckpts.py'
s = io.open(P, encoding='utf-8').read()
old = "os.path.join(ROOT, 'overfit_single.py')"
new = "os.path.join(ROOT, 'experiments', 'overfit_single.py')"
if old in s:
    s = s.replace(old, new, 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('compare_ckpts path fixed')
else:
    print('compare_ckpts path already ok')
