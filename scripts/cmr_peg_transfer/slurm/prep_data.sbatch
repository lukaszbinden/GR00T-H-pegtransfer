#!/bin/bash
# Builds the GR00T copy of the realigned CMR peg-transfer root and its normalization statistics:
#   1. convert_realigned_to_gr00t.py: LeRobot v3.0 -> v2.1, one 480p video per episode, pairing check
#   2. gr00t/data/stats.py: meta/stats.json and meta/relative_stats.json  (train episodes only)
#   3. launch_finetune.py --calculate-norm-stats: meta/temporal_stats.json  (train episodes only)
# Overridable: SRC_ROOT, DATASET, SPLIT_MANIFEST, PROMPT_TABLE (env.sh), MAX_EPISODES (smoke test),
#   STEPS (default "convert stats"; "verify" re-runs the checks on an existing dataset).
#   sbatch scripts/cmr_peg_transfer/slurm/prep_data.sbatch
#SBATCH --job-name=gr00th.prep
#SBATCH --partition=batch_short,batch,backfill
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
STEPS=${STEPS:-convert stats}
echo "source  $SRC_ROOT"
echo "dataset $DATASET"
echo "steps   $STEPS"

if [[ " $STEPS " == *" convert "* ]]; then
  srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
    set -euo pipefail
    $PY scripts/cmr_peg_transfer/convert_realigned_to_gr00t.py \
      --src $SRC_ROOT --dst $DATASET --split-manifest $SPLIT_MANIFEST ${PROMPT_TABLE:+--compare-prompt-table $PROMPT_TABLE} \
      --workers \$(( \$(nproc) < 96 ? \$(nproc) : 96 )) ${MAX_EPISODES:+--max-episodes $MAX_EPISODES}
  "
fi

if [[ " $STEPS " == *" verify "* ]]; then   # re-run the checks on an existing dataset
  srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
    set -euo pipefail
    $PY scripts/cmr_peg_transfer/convert_realigned_to_gr00t.py --verify-only \
      --src $SRC_ROOT --dst $DATASET --split-manifest $SPLIT_MANIFEST ${PROMPT_TABLE:+--compare-prompt-table $PROMPT_TABLE} \
      --workers \$(( \$(nproc) < 96 ? \$(nproc) : 96 ))
  "
fi

if [[ " $STEPS " == *" stats "* ]]; then
  srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
    set -euo pipefail
    $PY gr00t/data/stats.py --dataset-path $DATASET --embodiment-tag CMR_VERSIUS --include-splits train
    $PY gr00t/experiment/launch_finetune.py --base-model-path $BASE_MODEL --dataset-path $DATASET \
      --embodiment-tag CMR_VERSIUS --include-splits train --calculate-norm-stats
    ls -la $DATASET/meta
  "
fi
echo "prep done"
