"""Tidy the GaussianFusion work dir: move every experiment artefact (logs,
overfit output dirs, throw-away diagnostics, stray pngs) into archive/, and
collect the images that actually matter into results_viz/.

Nothing is deleted - everything is moved, so the tree can be restored.
Files in use by a running job (save/, the live training log) are left alone.
"""
import io
import os
import shutil
import subprocess

ROOT = '/home/zeyang/code/GaussianFusion'
ARC = os.path.join(ROOT, 'archive', '2026-10-27')
VIZ = os.path.join(ROOT, 'results_viz')
os.makedirs(ARC, exist_ok=True)
os.makedirs(VIZ, exist_ok=True)

LIVE = ('save/', 'archive/', 'results_viz/', 'train_e_v1.log')

out = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                     capture_output=True, text=True).stdout
items = [l[3:].strip() for l in out.splitlines() if l.startswith('?? ')]

moved, skipped = [], []
for p in items:
    if p.startswith(LIVE):
        skipped.append(p)
        continue
    src = os.path.join(ROOT, p)
    if not os.path.exists(src):
        continue
    dst = os.path.join(ARC, p)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    moved.append(p)

print(f'moved {len(moved)} entries into {ARC}')
if skipped:
    print(f'skipped (in use): {skipped}')

# ---- collect the images worth looking at -------------------------------
WANT = {
    'ovf2_A_base/step_02000.png': 'A_baseline_shift2.png',
    'ovf2_B_covtemp/step_02000.png': 'B_covtemp10.png',
    'ovf2_D_offmax1/step_02000.png': 'D_offsetmax1_collapsed.png',
    'ovf2_E_noshift/step_02000.png': 'E_BEST_colorshift0.png',
    'ovf2_F_edge/step_02000.png': 'F_edgeloss1.0.png',
    'ovf2_G_edge025/step_02000.png': 'G_edgeloss0.25.png',
    'compare_preds.png': 'compare_A_B_E.png',
    'colgrid_ovf2_A_base.png': 'diag_colourgrid_noise.png',
}
for rel, name in WANT.items():
    src = os.path.join(ARC, rel)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(VIZ, name))
        print('viz ->', name)
    else:
        print('MISSING', rel)

# ---- a written summary of every experiment ---------------------------
SUMMARY = """# GaussianFusion 插帧实验结果汇总

> 生成时间：2026-10-27  |  硬件：3 x RTX 2080 Ti (11GB, sm_75) |  数据：M3SVD 单样本过拟合 (2000 步)

## 前提：gsplat 架构 bug（已修复）

扩展原本只编译了 sm_86（3090），在 2080Ti (sm_75) 上 kernel 不执行且**不报错**，
光栅化输出恒为 0 —— 项目里 `p1_base` ~ `p5_edge05`、`ovf_*` 那一批实验的日志
开头其实都印着这条警告，但结果被当成有效数据了。已用 nvcc 11.7 以
`TORCH_CUDA_ARCH_LIST=7.5` 重编译，以下所有数据都是修复后重跑的。

## 指标总表

| 实验 | 配置 | PSNR→GT | PSNR→融合目标 | 梯度比(锐度) | 边缘PSNR | 拉普拉斯比 |
|---|---|---|---|---|---|---|
| — | alpha-blend（朴素基线） | 19.86 | 16.11 | 0.878 | 13.52 | 0.570 |
| A | baseline（color_shift=2.0） | 11.92 | 12.41 | 0.497 | 7.95 | 0.072 |
| B | +cov/cra 温度=10 | 12.50 | 12.18 | **0.101** | 8.50 | 0.024 |
| D | offset_max=1 | 15.65 | 16.55 | 0.051 | 11.95 | 0.000 |
| **E** | **color_shift=0** | 15.56 | **21.38** | **0.905** | **11.98** | **0.433** |
| F | E + edge loss 1.0 | 12.63 | 14.92 | 1.060 | 8.41 | 0.556 |
| G | E + edge loss 0.25 | 13.42 | 16.09 | 1.032 | 8.72 | 0.585 |

* 梯度比 = 输出梯度能量 / GT 梯度能量，1.0 表示和真实一样锐
* 拉普拉斯比 = 拉普拉斯方差比，衡量高频细节
* 边缘PSNR = 只在 GT 梯度最高的 10% 像素上算

## 结论

1. **`cov_temperature` / `cra_temperature` 是负收益，已关闭。**
   温度让字典 softmax 坍缩到先验的**最大值** `[2.36, 0.84, 2.23]`，
   12544 个高斯共用同一个协方差（unique=1），半径从 6 涨到 7，
   锐度比从 0.497 掉到 0.101，辅助重建从 31 dB 崩到 16 dB。
   注释里假设的"权重均匀 → 协方差恒为 0"与实际相反。

2. **真正的根因是颜色头的 sigmoid 饱和。**
   `color = sigmoid(logits - 2.0)`，而 logits 的 std=2.4、极值 -20~+38，
   被压成近二值 → 每个高斯的颜色变成空间噪声（相邻像素平滑度 0.886，
   真实图像 0.226）→ 半径 6~7px（网格间距只有 2px）的高斯把噪声平均掉 → 糊。
   去掉 -2.0 偏移后：锐度比 0.497 → 0.905，PSNR(对融合目标) 12.41 → 21.38 dB。

3. **edge loss 是清晰的 trade-off，不划算。**
   权重 0.25 / 1.0 都能把锐度比拉到 1.03 / 1.06（比 GT 还锐），
   但整体 PSNR 掉 5~6 dB、边缘 PSNR 掉 3 dB。E 本身的 0.905 已经够锐。

4. **offset_max=16 是必要的工程修复**（0 会发散 → 高斯飞出画布 → 输出全 0），
   但收紧到 1 会让模型塌成常数灰。

5. **渲染通路本身没问题**：把 GT 颜色直接灌进高斯网格能到 24.51 dB
   （上采样上限 26.28 dB）。瓶颈在特征→颜色的映射，不在光栅化。

## 可视化

`results_viz/` 目录（横向 6 格：vis_0 | vis_N | vis_gt | blend | pred | 误差图）：

| 文件 | 内容 |
|---|---|
| `E_BEST_colorshift0.png` | **当前最优**（color_shift=0） |
| `G_edgeloss0.25.png` | 锐度最高但精度掉 5 dB |
| `F_edgeloss1.0.png` | edge loss 权重 1.0 |
| `B_covtemp10.png` | 协方差温度 → 全糊 |
| `D_offsetmax1_collapsed.png` | 坍缩成常数灰 |
| `A_baseline_shift2.png` | 修复前基线 |
| `compare_A_B_E.png` | A / B / E 三者并排 |
| `diag_colourgrid_noise.png` | 诊断图：颜色网格是空间噪声 |

## 正式训练

`save/run_e_v1/`（配置 = E：color_shift=0、cov/cra 温度=0、offset_max=16、lambda_edge=0）
"""
io.open(os.path.join(VIZ, 'RESULTS.md'), 'w', encoding='utf-8').write(SUMMARY)
print('wrote results_viz/RESULTS.md')
