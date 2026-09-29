#!/bin/bash
#SBATCH --job-name=dalm-rr-scratch
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.out
## account: pass --account=<your_alloc>@v100 (or @a100) on the sbatch command line
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=06:00:00
#SBATCH --hint=nomultithread
#SBATCH --array=0-11                 # 3 masking strategies x 4 position schemes
#
# Fine-tuning grid on top of the "Scratch" MLM checkpoints (job 21). Same recipe
# as 30_finetune_rr.slurm, exp names prefixed `scratch-` so they sit next to the
# continual results in the same logdir for aggregate/error_analysis.

source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"

N_POS=${#POSITION_SCHEMES[@]}
STRAT=${MASK_STRATEGIES[$(( SLURM_ARRAY_TASK_ID / N_POS ))]}
POS=${POSITION_SCHEMES[$(( SLURM_ARRAY_TASK_ID % N_POS ))]}

BASE="$DALM_DATA/checkpoints/scratch-mlm-${STRAT}/final"
EXP="scratch-${STRAT}__pos-${POS}"

srun python -m dalm.finetune.run_rr \
    --base-model "$BASE" \
    --rr-dir "$DALM_DATA/data/rr" \
    --position-scheme "$POS" \
    --exp-name "$EXP" \
    --seeds 1 2 3 4 5 \
    --epochs 20 --batch-size 16 --lr 3e-5 --max-seq-len 128 \
    --output-dir "$DALM_DATA/logs/rr"
