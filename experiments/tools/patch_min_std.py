"""Make the minimum Gaussian std configurable.

The renderer clamps the Cholesky diagonal to min_std = 0.85 / 1.0 px while the
Gaussian grid spacing is only 2 px, so every Gaussian covers ~3x its own
spacing -> heavy overlap -> blurred output.  Exposing the floor lets us test
smaller, sharper Gaussians without touching the rest of the pipeline.

Also add a learnable global covariance scale so the model can widen/narrow its
Gaussians on its own.
"""
import io
import ast

P = '/home/zeyang/code/GaussianFusion/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

# 1) attributes in __init__
anchor = ("self.color_shift = float(os.environ.get('OVERFIT_COLOR_SHIFT',\n"
          "                                             str(color_shift)))")
if 'min_std_base' not in s:
    assert anchor in s, 'color_shift anchor missing'
    s = s.replace(
        anchor,
        anchor
        + "\n        # 高斯标准差下限（输出像素）。默认 0.85/1.0 与 2px 网格间距相比过大，\n"
        + "        # 每个高斯会覆盖约 3 倍间距 -> 过度重叠 -> 糊。可调以测试更锐的方案。\n"
        + "        self.min_std_base = float(os.environ.get('OVERFIT_MIN_STD_BASE', '0.85'))\n"
        + "        # 全局协方差缩放（可学习）：让模型自行决定高斯该多大\n"
        + "        self.cov_scale = nn.Parameter(torch.tensor(\n"
        + "            float(os.environ.get('OVERFIT_COV_SCALE_INIT', '1.0'))))",
        1)
    print('init patched')

# 2) renderer uses the configurable floor
old = ("            min_std_w = max(0.85, 0.5 * scale_w)\n"
       "            min_std_h = max(1.0, 0.5 * scale_h)")
new = ("            min_std_w = max(self.min_std_base, 0.5 * scale_w)\n"
       "            min_std_h = max(self.min_std_base * 1.18, 0.5 * scale_h)")
if old in s:
    s = s.replace(old, new, 1)
    print('renderer patched')
else:
    print('renderer pattern not found (already patched?)')

io.open(P, 'w', encoding='utf-8').write(s)
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
