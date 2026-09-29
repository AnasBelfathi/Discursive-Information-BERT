#!/bin/bash
#SBATCH --job-name=dalm-hibert
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.out
## account: pass --account=<your_alloc>@v100 on the sbatch command line
#SBATCH --constraint=v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=20:00:00
#SBATCH --hint=nomultithread
#SBATCH --array=0-11                 # 3 masking strategies x 4 position schemes (same grid as flat)
#
# Secondary axis: sliding-window hierarchical encoder (lex-glue HierarchicalBert
# style), window +/-3 sentences, one example per sentence (~29k train examples,
# similar order of magnitude to the flat model) -> far fewer epochs needed than
# the earlier per-block design.

source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"

N_POS=${#POSITION_SCHEMES[@]}
STRAT=${MASK_STRATEGIES[$(( SLURM_ARRAY_TASK_ID / N_POS ))]}
POS=${POSITION_SCHEMES[$(( SLURM_ARRAY_TASK_ID % N_POS ))]}

BASE="$DALM_DATA/checkpoints/mlm-${STRAT}/final"
EXP="hibert-${STRAT}__pos-${POS}-w3"

srun python -m dalm.finetune.run_hibert \
    --base-model "$BASE" \
    --rr-dir "$DALM_DATA/data/rr" \
    --position-scheme "$POS" --doc-window 3 --doc-layers 2 \
    --exp-name "$EXP" \
    --seeds 1 2 3 4 5 \
    --epochs 5 --batch-size 16 --grad-accum 1 \
    --max-seq-len 64 \
    --output-dir "$DALM_DATA/logs/rr"
