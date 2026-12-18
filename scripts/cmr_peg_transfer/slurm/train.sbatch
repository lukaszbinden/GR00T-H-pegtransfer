#!/bin/bash
# Fine-tunes GR00T-H-N1.7 on the realigned CMR Versius peg-transfer data (train episodes only), one node, 8 GPUs.
#
#   sbatch scripts/cmr_peg_transfer/slurm/train.sbatch                      # the full run
#   sbatch --export=ALL,NAME=smoke,MAX_STEPS=20,SAVE_STEPS=10 --time=00:30:00 scripts/cmr_peg_transfer/slurm/train.sbatch
#
# A job that ends at the time limit is continued by submitting the same command again: training resumes from
# the last checkpoint in the output folder.
#
# Overridable (sbatch --export=ALL,KEY=value,...):
#   NAME            run name; outputs go to $WH/outputs/$NAME                      (cmr_peg_transfer_p005_n17)
#   MAX_STEPS, SAVE_STEPS, SAVE_TOTAL_LIMIT, GLOBAL_BATCH_SIZE, LEARNING_RATE, WARMUP_RATIO, NUM_WORKERS
#   DATASET, BASE_MODEL (env.sh), USE_WANDB=1 (also needs WANDB_MODE=online and a W&B login), EXTRA_ARGS
#SBATCH --job-name=gr00th.train
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --no-requeue
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
set -euo pipefail
source "${ENV_SH:-${SLURM_SUBMIT_DIR:-.}/scripts/cmr_peg_transfer/slurm/env.sh}"

NAME=${NAME:-cmr_peg_transfer_p005_n17}
NUM_GPUS=${NUM_GPUS:-8}
MAX_STEPS=${MAX_STEPS:-20000}
SAVE_STEPS=${SAVE_STEPS:-1000}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-20}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-32}
LEARNING_RATE=${LEARNING_RATE:-2e-5}
WARMUP_RATIO=${WARMUP_RATIO:-0.0}
NUM_WORKERS=${NUM_WORKERS:-4}
OUT=$WH/outputs/$NAME
WANDB_FLAG=; [ "${USE_WANDB:-0}" = 1 ] && WANDB_FLAG="--use-wandb"

for f in meta/info.json meta/stats.json meta/temporal_stats.json meta/conversion.json; do
  [ -f "$DATASET/$f" ] || { echo "ERROR: $DATASET/$f is missing; run prep_data.sbatch first"; exit 1; }
done
[ -f "$BASE_MODEL/config.json" ] || { echo "ERROR: no checkpoint at $BASE_MODEL"; exit 1; }
# A finished run is left alone: resuming it would train one more step, save checkpoint-<MAX_STEPS+1>
# and, through the checkpoint limit, delete the oldest checkpoint.
[ -d "$OUT/checkpoint-$MAX_STEPS" ] && { echo "run $NAME already reached step $MAX_STEPS; nothing to do"; exit 0; }
mkdir -p "$OUT"
echo "run $NAME: $MAX_STEPS steps, batch $GLOBAL_BATCH_SIZE on $NUM_GPUS GPUs, lr $LEARNING_RATE"
echo "dataset $DATASET (train split)"
echo "base    $BASE_MODEL"
echo "output  $OUT"
echo "commit  $(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" status --porcelain | wc -l) uncommitted files)"

# Image sizes, rotation, colour jitter and the state dropout are those of GR00T-H's own training
# (open_h/gr00t_h_config.yaml): the model never saw the proprioceptive state of cmr_versius.
srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
  set -euo pipefail
  ulimit -n 65536
  $REPO/.venv/bin/torchrun --nproc_per_node=$NUM_GPUS --master_port=\$((20000 + SLURM_JOB_ID % 20000)) \
    gr00t/experiment/launch_finetune.py \
    --base-model-path $BASE_MODEL \
    --dataset-path $DATASET \
    --embodiment-tag CMR_VERSIUS \
    --include-splits train \
    --num-gpus $NUM_GPUS \
    --global-batch-size $GLOBAL_BATCH_SIZE \
    --learning-rate $LEARNING_RATE \
    --warmup-ratio $WARMUP_RATIO \
    --max-steps $MAX_STEPS \
    --save-steps $SAVE_STEPS \
    --save-total-limit $SAVE_TOTAL_LIMIT \
    --dataloader-num-workers $NUM_WORKERS \
    --image-size 236 414 \
    --image-crop-size 224 392 \
    --random-rotation-angle 5 \
    --color-jitter-params brightness 0.12 contrast 0.15 saturation 0.15 hue 0.02 \
    --state-dropout-prob-per-embodiment cmr_versius 1.0 \
    --output-dir $OUT $WANDB_FLAG ${EXTRA_ARGS:-}
"
echo "train done"
