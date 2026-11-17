# GaussianFusion @ Athena 环境说明

## 路径
| 内容 | 路径 |
|---|---|
| 项目代码 | `/home/athena/code/GaussianFusion` |
| gsplat（本地编译版） | `/home/athena/code/gsplat` |
| RIFE 权重 | `/home/athena/vfi/rife49.onnx` |
| 数据集 M3SVD (119G) | `/home/athena/code/GaussianFusion/data/M3SVD` |
| 预训练缓存 | `~/.cache/torch/hub/checkpoints`（spynet / alexnet / resnet18） |

## 环境
- Miniconda: `/home/athena/miniconda3`（已 `conda init bash`）
- 环境名: `gaussianfusion`（Python 3.9）
- torch `1.13.0+cu117` / torchvision `0.14.0+cu117`
- numpy `1.24.0`（**不要升到 2.x**，torch 1.13 / basicsr 会挂）
- basicsr `1.3.4.9`、kornia `0.7.3`、onnx/onnx2torch `1.19.1/1.5.15`、
  tensorboardX `2.6.2.2`、jaxtyping `0.2.36`、timm `1.0.15`、lpips `0.1.4`
- gsplat：原仓库的 `csrc.so` 依赖更高版本 glibc，Athena(20.04) 加载不了，
  已用系统 CUDA 11.8 针对 sm_75 重新编译。
  环境里通过 `site-packages/athena_gsplat.pth` 指向 `/home/athena/code/gsplat`。

重建 gsplat 用：
```bash
cd /home/athena/code/gsplat
CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=7.5 \
/home/athena/miniconda3/envs/gaussianfusion/bin/python setup.py build_ext --inplace
```

## 怎么跑
```bash
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

# 直接跑训练脚本（路径已改好）
bash run_shared.sh

# 或手动
python train.py --config configs/train/train-m3svd-shared.yaml \
  --save_dir save/run_xxx --gpu 0 --batch_size 2 --wandb_offline
```

## 与 Beta 的差异
- 路径 `/home/zeyang` → `/home/athena`，`/opt/anaconda3` → `/home/athena/miniconda3`
  （改过的文件原样备份为 `*.athena_bak`）
- 硬件：3× RTX 2080 Ti 11G（与 Beta 同型号），驱动 535.183.06，
  36 核 / 62G 内存，home 盘剩约 1.2T
- 共享机器（另有 jding 用户），训练前先看 `nvidia-smi` 挑空闲卡

## 已验证
- `train.py` 完整跑通：14532 样本加载正常，gsplat CUDA 算子正常，
  batch=1 约 1.03 s/it，total loss 从 2.0 起正常下降
