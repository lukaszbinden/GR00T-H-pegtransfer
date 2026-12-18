#!/bin/bash
# Open-loop evaluation of every checkpoint of a run on the validation episodes (checkpoint selection).
# One process per GPU, checkpoints dealt out among them; finished checkpoints are skipped on a rerun.
#
#   sbatch scripts/cmr_peg_transfer/slurm/eval_val.sbatch
#   sbatch --export=ALL,TAG=smoke,STEPS="1000 2000",EPISODES="4 6" --time=00:30:00 scripts/cmr_peg_transfer/slurm/eval_val.sbatch
#
# Variables: NAME (run), TAG (result folder name), STEPS, EPISODES, ACTION_HORIZON, NUM_GPUS.
# HF_TOKEN must be set in the submitting shell (the backbone's tokenizer asks the Hub); it is never printed.
#SBATCH --job-name=gr00th.evalval
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
set -euo pipefail
source "${ENV_SH:-${SLURM_SUBMIT_DIR:-.}/scripts/cmr_peg_transfer/slurm/env.sh}"

NAME=${NAME:-cmr_peg_transfer_p005_n17}
TAG=${TAG:-open_loop_val}
NUM_GPUS=${NUM_GPUS:-8}
ACTION_HORIZON=${ACTION_HORIZON:-16}
RUN=$WH/outputs/$NAME
OUT=$WH/eval/$NAME/$TAG
EXTRA=""
[ -n "${STEPS:-}" ] && EXTRA="$EXTRA --steps $STEPS"
[ -n "${EPISODES:-}" ] && EXTRA="$EXTRA --episodes $EPISODES"
mkdir -p "$OUT"
echo "run $RUN -> $OUT (horizon $ACTION_HORIZON, $NUM_GPUS GPUs) $EXTRA"

srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
  set -uo pipefail
  fail=0
  for i in \$(seq 0 \$(($NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=\$i $PY scripts/cmr_peg_transfer/open_loop_eval_val.py \
      --run-dir $RUN --dataset-path $DATASET --output-dir $OUT --action-horizon $ACTION_HORIZON \
      --shard \$i --num-shards $NUM_GPUS $EXTRA > $OUT/shard_\$i.log 2>&1 &
  done
  for job in \$(jobs -p); do wait \$job || fail=1; done
  grep -h -E '^checkpoint-[0-9]+: n16' $OUT/shard_*.log | cut -c1-200
  [ \$fail = 0 ] || { echo 'ERROR: a shard failed'; tail -n 30 $OUT/shard_*.log; exit 1; }
  $PY scripts/cmr_peg_transfer/open_loop_eval_val.py --summarize --output-dir $OUT
"
echo "eval done"
