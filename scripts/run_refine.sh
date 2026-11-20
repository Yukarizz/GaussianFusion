#!/bin/bash
# Sub-pixel residual refinement: warm start from v2 (30.659) so the ONLY new
# module is the refiner.  The calib checkpoint cannot be used: it has no
# flow_residual_head (that config took the flow_calib branch), so warm-starting
# from it would leave a randomly initialised head live in the output path.
#
# Supervision is RIFE(out, GT) at t=0.5.  No SpyNet.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29584
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
# Every run so far has wedged in the last ~10 iterations of an epoch, with the
# main thread spinning in NCCL.  Stopping short of that point lets the epoch
# finish normally and the checkpoint be written; the cause is still unknown.
export MAX_STEPS=${MAX_STEPS:-4000}

NGPU=3
CFG=configs/train/train-m3svd-tri-refine.yaml
SAVE=save/run_tri_refine
INIT=save/run_tri_v2/best.pth
mkdir -p "$SAVE"

for ((RANK=0; RANK<NGPU; RANK++)); do
  CUDA_VISIBLE_DEVICES=$RANK RANK=$RANK LOCAL_RANK=0 WORLD_SIZE=$NGPU \
  python train.py \
      --config "$CFG" \
      --save_dir "$SAVE" \
      --gpu 0 \
      --batch_size 1 \
      --wandb_offline \
      --init_weights "$INIT" \
      > "$SAVE/rank${RANK}.log" 2>&1 &
  echo "launched rank $RANK"
done
wait
