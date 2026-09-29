#!/usr/bin/env bash
# Launch the "Scratch" axis (random-init pretraining + fine-tuning, on A100),
# reusing the FULL-corpus preprocessed cache already built by job 10.
#
#   cd $WORK/discourse-legal-masking/scripts/jeanzay && bash submit_scratch.sh
#
# Prerequisite: job 00+10 already ran on the full corpus (DALM_MAX_DOCS="" in
# env.sh) — job 21 reads the exact same $DALM_CACHE/final/... as job 20.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
cd "$DALM_HOME"
mkdir -p logs/slurm

if [[ -z "${DALM_ACCOUNT_A100:-}" ]]; then
    echo "set DALM_ACCOUNT_A100 in scripts/jeanzay/env.sh first" >&2
    exit 1
fi
if [[ -z "$(ls -A "$DALM_CACHE/final" 2>/dev/null)" ]]; then
    echo "no preprocessed cache under $DALM_CACHE/final — run job 00+10 on the" >&2
    echo "full corpus first (they're shared with the continual pretraining run)." >&2
    exit 1
fi

A100=(--account "$DALM_ACCOUNT_A100")
V100=(--account "$DALM_ACCOUNT")
echo "repo        : $DALM_HOME"
echo "account a100: $DALM_ACCOUNT_A100 (pretraining, job 21)"
echo "account v100: $DALM_ACCOUNT (fine-tuning, job 31)"
echo

S=scripts/jeanzay
J_SCR=$(sbatch "${A100[@]}" --parsable "$S/21_pretrain_scratch.slurm")
echo "21 scratch pretrain : $J_SCR"
J_RR=$(sbatch  "${V100[@]}" --parsable --dependency=afterok:$J_SCR "$S/31_finetune_rr_scratch.slurm")
echo "31 scratch fine-tune: $J_RR"

echo
echo "monitor : squeue -u \$USER"
echo "results : python -m dalm.eval.aggregate --logdir \$DALM_DATA/logs/rr --baseline default__pos-none"
echo "          (scratch-* experiments sit next to the continual ones)"
