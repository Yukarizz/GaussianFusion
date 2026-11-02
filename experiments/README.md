# experiments

所有实验/诊断/评估脚本。产物统一放 `results_viz/`，历史垃圾放 `archive/<日期>/`。

> 每个脚本都从 `__file__` 向上找 `train.py` 定位项目根，因此可以随意移动。

## train/ — 训练与过拟合框架

| 文件 | 说明 |
|---|---|
| `overfit_single.py` | overfit_single.py — GaussianFusion 单样本过拟合实验 |

## eval/ — 评估与视频生成

| 文件 | 说明 |
|---|---|
| `eval_metrics.py` | Quantitative evaluation of a GaussianFusion checkpoint on the M3SVD test split. |
| `make_compare_clip.py` | Make a comparison MP4 for a moving-object clip: baseline vs temporal smoothing. |
| `make_video.py` | Encode a fused frame directory to MP4 (and optionally GIF) for a fair look. |
| `smoke_gsplat.py` | Check that gsplat's CUDA kernels actually run on this GPU (sm_75 / 2080 Ti). |

## diag/ — 诊断（一次性排查，留作复现）

| 文件 | 说明 |
|---|---|
| `analyze_pred.py` | Why is the model 8 dB below naive alpha blending?  Separate the possible |
| `compare_ckpts.py` | Sharpness-focused evaluation of several checkpoints. |
| `diag_bigmotion.py` | Pick the largest-motion test pairs and dump anchors | GT | blend | model. |
| `diag_calls.py` | Which submodules are invoked more than once inside a single forward? |
| `diag_color_sat.py` | Is the colour head saturated?  colour = sigmoid(logits - 2.0); if |logits-2| |
| `diag_cov.py` | Diagnose whether the covariance prior bank actually produces varying |
| `diag_feat.py` | Is the feature map that feeds the colour head spatially coherent? |
| `diag_flicker.py` | Decompose temporal flicker into (a) demo anchor switching and (b) model jitter. |
| `diag_flicker_map.py` | Locate the flicker: temporal variance inside regions that are static. |
| `diag_flicker_type.py` | What kind of flicker is it? Frame-level statistics across a fused sequence. |
| `diag_flow_quality.py` | Is the ghosting inherited from the frozen optical flow? |
| `diag_fusion_gap.py` | Side-by-side dump: anchors | GT | fusion target | model | blend | error maps. |
| `diag_gif_palette.py` | Is the flicker the model, or the GIF encoder? |
| `diag_grad2.py` | Single-GPU probe: which trainable parameters receive no gradient? |
| `diag_grad_modules.py` | 逐模块梯度诊断：定位高斯渲染路径上哪一段梯度断了。 |
| `diag_grain.py` | How grainy is the output, and does the grain move between frames? |
| `diag_isolate.py` | 隔离实验：模型路径 vs 直接调用，定位 project kernel 输出全零的原因。 |
| `diag_offset_cap.py` | Does the Gaussian offset cap cause the ghosting on fast-moving objects? |
| `diag_policies.py` | Compare anchor policies for temporal interpolation: flicker vs fidelity. |
| `diag_render.py` | 诊断脚本：打印高斯渲染管线的中间值，定位 radii=0 的原因。 |
| `diag_render_path.py` | Bisect the render pipeline: is the error in the *colour regression* (the |
| `diag_resolution.py` | Does the model degrade at full resolution vs the 224x224 crops it trained on? |
| `diag_target_cost.py` | How much does the fusion target itself cost in visual fidelity? |
| `diag_vs_target.py` | Model output vs its own supervision target: how much detail is lost? |
| `dump_suv_gt.py` | Dump GT vs fused frames for the moving-SUV clip, cropped to the road band. |
| `dump_suv_zoom.py` | Zoom on the moving car: GT | fusion target | model | flow-warped anchor. |
| `eval_overfit_ckpt.py` | 从过拟合 checkpoint 复算指标并输出最终对比图（统一口径）。 |
| `find_motion_videos.py` | Rank M3SVD test videos by motion, and dump a contact sheet to spot vehicles. |
| `list_params.py` | Which parameters never receive a gradient (DDP refused to run)? |
| `overfit_probe.py` | 过拟合冻结原因探针：逐 10 步打印渲染管线内部状态。 |
| `render_ceiling.py` | Upper-bound test of the render path: feed the GROUND TRUTH colours onto the |
| `render_lab.py` | 渲染实验室：定位 GaussianFusion 输出"边缘不锐利"的真正瓶颈。 |
| `render_lab2.py` | 渲染实验室 v2：定量定位"边缘不锐利"的瓶颈。 |
| `repro_tc_anomaly.py` | Reproduce the double-forward in-place error with anomaly detection on. |
| `save_colgrid.py` | Visualise the per-Gaussian colour grid vs the GT, to see whether the |
| `sweep_cov.py` | Free (no training) probe: how does output sharpness / PSNR respond to the |
| `sweep_occ_gamma.py` | Sweep occlusions-mask steepness at inference on the moving-SUV clip. |
| `verify_tc.py` | Verify the temporal-consistency term end to end and report its magnitude. |

## tools/ — 补丁脚本（可复现每一步改动）

| 文件 | 说明 |
|---|---|
| `debug_probe.sh` |  |
| `fix_archive.py` | Fix the one-level-deep nesting introduced while moving directories |
| `fix_sig.py` |  |
| `fix_train_py.py` |  |
| `fix_train_py2.py` |  |
| `gsplat_build.sh` |  |
| `patch_broadcast_buffers.py` | DDP: disable buffer broadcasting. |
| `patch_color_shift.py` | Make the colour head's sigmoid shift configurable. |
| `patch_color_shift2.py` | Promote color_shift from an env-var hack to a real model/config option. |
| `patch_cov_scale.py` |  |
| `patch_ddp.py` | Make DDP actually use one GPU per rank. |
| `patch_ddp2.py` | Two fixes so DDP can actually run: |
| `patch_demo_mp4.py` | Add MP4 output to demo_fusion.py. |
| `patch_encoder_split.py` | Give the infrared branch its own encoder body. |
| `patch_min_std.py` | Make the minimum Gaussian std configurable. |
| `patch_min_std_cfg.py` | Make min_std_base a real config option (same treatment as color_shift), |
| `patch_shellcrash.py` | Patch ShellCrash clash_modify.sh so routing-mark can be disabled. |
| `patch_static_graph.py` | Make the model DDP-safe for torch 1.13. |
| `patch_static_toggle.py` | Make DDP's static_graph switchable. |
| `patch_temporal_consistency.py` | Add a temporal-consistency loss (GT-anchored first-difference matching). |
| `tidy_repo.py` | Tidy the GaussianFusion work dir: move every experiment artefact (logs, |

## 常用命令

```bash
cd /home/zeyang/code/GaussianFusion
source /opt/anaconda3/etc/profile.d/conda.sh && conda activate gaussianfusion

# 精度（120 样本，对融合目标 / 对可见光 GT / 锐度）
python experiments/eval/eval_metrics.py --model save/run_tc_v1/best.pth --n_per_video 4 --interval 4 --gpu 0

# 闪烁：静止区时间方差（越小越好）
python experiments/diag/diag_flicker_map.py --model save/run_tc_v1/best.pth --videos 0114_1551,0114_1609 --gpu 1

# 闪烁：颗粒噪声（hf noise / grain flicker）
python experiments/diag/diag_grain.py --model save/run_tc_v1/best.pth --videos 0114_1551,0114_1609 --gpu 1

# 大运动双影检验
python experiments/diag/diag_bigmotion.py --model save/run_tc_v1/best.pth --n 4 --interval 8 --gpu 1 --out results_viz/bm.png

# 出对比视频（MP4 精确时基；GIF 装不下 60fps）
python experiments/eval/make_compare_clip.py --model save/run_tc_v1/best.pth --video 0112_1732 --start 172 --seconds 3 --gpu 2 --out results_viz/suv
```

## 目录约定

```
experiments/
├── train/     过拟合框架 + 固定测试样本
├── eval/      评估 / 视频导出 / gsplat 自检
├── diag/      诊断脚本（每个都由一次具体排查产生）
└── tools/     全部补丁脚本
archive/<date>/  历史日志、旧视频、旧实验产物（只归档不删）
results_viz/     关键可视化 + 报告（RESULTS*.md）
save/            训练产出（run_*）
```
