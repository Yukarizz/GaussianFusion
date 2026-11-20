#!/bin/bash
# Hyperbolic re-parameterisation of the sub-pixel refiner.
#
# Same warm start as the fbcons run (run_tri_v2, 30.659), same schedule, same
# losses, same lambda_res -- so the ONLY difference from `run_tri_fbcons` is the
# head and the space its target lives in.  Everything the head learns comes from
# the same target signal: RIFE(out_pre, GT) at t = 0.5.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29587
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export MAX_STEPS=${MAX_STEPS:-4000}

NGPU=3
CFG=${CFG:-configs/train/train-m3svd-tri-hyp.yaml}
SAVE=${SAVE:-save/run_tri_hyp}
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
