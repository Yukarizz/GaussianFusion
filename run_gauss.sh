#!/usr/bin/env bash
# Round 32: the Gaussian render is the generator.
#   output = gauss_render + res_head([render, warp-base, w0, wn, i0, inn])
# NOT the regression path: OVERFIT_REGRESS_OUT must stay 0, otherwise the
# model discards the render and this run measures the thing we are replacing.
set -e
exec 9>/tmp/run_gauss.lock
flock -n 9 || { echo "another run_gauss is already active"; exit 1; }

cd /home/athena/code/GaussianFusion
source /home/athena/miniconda3/etc/profile.d/conda.sh
set +u
conda activate gaussianfusion
set -u

export OVERFIT_REGRESS_OUT=0
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

python train.py \
  --config configs/train/train-m3svd-gauss.yaml \
  --save_dir save/run_gauss_v1 \
  --init_weights save/init_gauss.pth \
  --gpu 0 \
  --batch_size ${BATCH:-2} \
  --wandb_offline \
  > save/run_gauss_v1.log 2>&1
