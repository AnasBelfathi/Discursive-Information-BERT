#!/bin/bash
#SBATCH --job-name=dalm-scratch
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.out
## account: pass --account=<your_alloc>@a100 on the sbatch command line
#SBATCH --constraint=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --hint=nomultithread
#SBATCH --array=0-2                  # one MLM checkpoint per masking strategy
#
# "Scratch" setting of the ICAIL paper: same architecture/masking pipeline as
# 20_pretrain.slurm, but random-initialised weights (--from-scratch) instead of
# starting from bert-base-uncased. Needs the SAME preprocessed cache as 20_ (job 10),
# so run this against the FULL corpus (DALM_MAX_DOCS="" in env.sh), not the reduced one.
#
# 8x A100 (vs 4x V100 for the continual run): grad-accum halved (8 vs 16) to keep
# the same effective batch size (16*8*8=1024) -> apples-to-apples comparison, just faster.

export DALM_ARCH=a100   # A100 nodes need the AMD-tuned module tree (see env.sh)
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"

STRAT=${MASK_STRATEGIES[$SLURM_ARRAY_TASK_ID]}
DATA_DIR="$DALM_CACHE/final/${BASE_MODEL##*/}-${STRAT}-c${CHUNK_SIZE}"

srun python -m dalm.pretrain.run_pretrain \
    --data-dir "$DATA_DIR" \
    --base-model "$BASE_MODEL" \
    --mask-strategy "$STRAT" \
    --mask-choice weighted_random \
    --chunk-size "$CHUNK_SIZE" \
    --batch-size 16 --grad-accum 8 --num-epochs 10 --lr 2e-5 \
    --output-dir "$DALM_DATA/checkpoints" \
    --run-name "scratch-mlm-${STRAT}" \
    --from-scratch \
    --distributed
