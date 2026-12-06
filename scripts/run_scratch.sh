#!/bin/bash
# The current model trained end to end from random init -- no --init_weights,
# no MAX_STEPS, no frozen stage.
#
# Budget is the repository's own from-scratch baseline (archive/launchers/
# run_base2_ddp.sh: 3 epochs, no init_weights, ~70 min -> 30.601 / 0.9469 /
# 27.939 / 0.0288), so the two runs are comparable epoch for epoch and the only
# difference is the architecture.
#
# Everything trains together: backbone, tri modules, BFEC gate, the forward-
# backward checker (no parameters), the focus gate and the hyperbolic refiner.
# The only fixed component is RIFE, which is an ONNX inference model producing
# the anchor flow for both training and evaluation -- it is an input, not a
# stage of the network being trained.
#
# What to expect: at step 0 the floor still holds (base = maxY(avg), res_head is
# zero-initialised, the refiner's last layer is 1e-3), so the model starts at
# the naive-fusion line and has to earn everything above it.
set -e
source /home/athena/miniconda3/etc/profile.d/conda.sh
conda activate gaussianfusion
cd /home/athena/code/GaussianFusion

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29588
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1

NGPU=3
CFG=${CFG:-configs/train/train-m3svd-tri-hyp035.yaml}
SAVE=${SAVE:-save/run_scratch_hyp035}
RESUME=${RESUME:-}
mkdir -p "$SAVE"

for ((RANK=0; RANK<NGPU; RANK++)); do
  CUDA_VISIBLE_DEVICES=$RANK RANK=$RANK LOCAL_RANK=0 WORLD_SIZE=$NGPU \
  python train.py \
      --config "$CFG" \
      --save_dir "$SAVE" \
      --gpu 0 \
      --batch_size ${BATCH:-1} \
      --wandb_offline \
      ${RESUME:+--resume "$RESUME"} \
      >> "$SAVE/rank${RANK}.log" 2>&1 &
  echo "launched rank $RANK"
done
wait
