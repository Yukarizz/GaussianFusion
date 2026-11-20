#!/bin/bash
# Warm-start the calibration run from the v2 checkpoint: the three task modules
# and focus are already trained, only the new search-based calibrator has to
# learn.  Same DDP layout as run_tri_ddp.sh, with --init_weights added.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29583
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export DDP_FIND_UNUSED=0
export NCCL_IB_DISABLE=1

NGPU=3
CFG=configs/train/train-m3svd-tri-calib.yaml
SAVE=save/run_tri_calib
INIT=save/run_tri_v2/best.pth
mkdir -p "$SAVE"

for ((RANK=0; RANK<NGPU; RANK++)); do
  CUDA_VISIBLE_DEVICES=$RANK RANK=$RANK LOCAL_RANK=0 WORLD_SIZE=$NGPU \
  python train.py \
      --config "$CFG" \
      --save_dir "$SAVE" \
      --gpu 0 \
      --batch_size 2 \
      --wandb_offline \
      --init_weights "$INIT" \
      > "$SAVE/rank${RANK}.log" 2>&1 &
  echo "launched rank $RANK"
done
wait
