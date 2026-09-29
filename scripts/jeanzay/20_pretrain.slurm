#!/bin/bash
#SBATCH --job-name=dalm-pretrain
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.out
## account: passed by submit_all.sh (-A $DALM_ACCOUNT). If you sbatch this file
## directly, add:  --account=<your_alloc>@v100
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=10
#SBATCH --time=20:00:00
#SBATCH --hint=nomultithread
#SBATCH --array=0-2                  # one MLM checkpoint per masking strategy

source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"

STRAT=${MASK_STRATEGIES[$SLURM_ARRAY_TASK_ID]}
DATA_DIR="$DALM_CACHE/final/${BASE_MODEL##*/}-${STRAT}-c${CHUNK_SIZE}"

srun python -m dalm.pretrain.run_pretrain \
    --data-dir "$DATA_DIR" \
    --base-model "$BASE_MODEL" \
    --mask-strategy "$STRAT" \
    --mask-choice weighted_random \
    --chunk-size "$CHUNK_SIZE" \
    --batch-size 16 --grad-accum 16 --num-epochs 10 --lr 2e-5 \
    --output-dir "$DALM_DATA/checkpoints" \
    --run-name "mlm-${STRAT}" \
    --distributed
