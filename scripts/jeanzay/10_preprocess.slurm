#!/bin/bash
#SBATCH --job-name=dalm-preproc
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.out
#SBATCH --partition=prepost
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --array=0-2                  # one task per masking strategy

source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"

STRAT=${MASK_STRATEGIES[$SLURM_ARRAY_TASK_ID]}
echo "preprocessing for strategy: $STRAT"

python -m dalm.pretrain.preprocess \
    --corpus-dir "$DALM_DATA/corpus" \
    --cache-dir  "$DALM_CACHE" \
    --base-model "$BASE_MODEL" \
    --mask-strategy "$STRAT" \
    --chunk-size "$CHUNK_SIZE" \
    --num-workers "$SLURM_CPUS_PER_TASK"
