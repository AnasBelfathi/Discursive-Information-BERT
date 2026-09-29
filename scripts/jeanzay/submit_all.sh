#!/usr/bin/env bash
# Chain the whole study with SLURM dependencies.
#   cd $WORK/discourse-legal-masking/scripts/jeanzay && bash submit_all.sh
#
# Account is taken from env.sh ($DALM_ACCOUNT) and passed to the GPU jobs.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"      # .../scripts/jeanzay  (before any cd)
source "$HERE/env.sh"                      # sets DALM_*, module load, cd's to DALM_HOME
cd "$DALM_HOME"                            # submit from the repo root
mkdir -p logs/slurm

if [[ -z "${DALM_ACCOUNT:-}" || "${DALM_ACCOUNT}" == xxx@* ]]; then
    echo "set DALM_ACCOUNT in scripts/jeanzay/env.sh first (see: idracct)" >&2
    exit 1
fi
A=(--account "$DALM_ACCOUNT")
# prepost jobs use the same account (they don't consume GPU hours). Override with
# DALM_ACCOUNT_CPU if your project has a dedicated @cpu allocation.
ACPU=(--account "${DALM_ACCOUNT_CPU:-$DALM_ACCOUNT}")
echo "repo    : $DALM_HOME"
echo "account : ${A[1]} (GPU) / ${ACPU[1]} (prepost)"
echo "corpus  : DALM_MAX_DOCS=${DALM_MAX_DOCS:-<full>}"
echo

S=scripts/jeanzay
J_DATA=$(sbatch "${ACPU[@]}" --parsable                              "$S/00_prepare_data.slurm")
echo "00 data prep    : $J_DATA"
J_PRE=$(sbatch  "${ACPU[@]}" --parsable --dependency=afterok:$J_DATA "$S/10_preprocess.slurm")
echo "10 preprocess   : $J_PRE"
J_MLM=$(sbatch  "${A[@]}" --parsable --dependency=afterok:$J_PRE "$S/20_pretrain.slurm")
echo "20 pre-training : $J_MLM"
J_RR=$(sbatch   "${A[@]}" --parsable --dependency=afterok:$J_MLM "$S/30_finetune_rr.slurm")
echo "30 fine-tune RR : $J_RR"

echo
echo "monitor : squeue -u \$USER    |    logs in $DALM_HOME/logs/slurm/"
echo "HiBERT  : sbatch ${A[*]} --dependency=afterok:$J_MLM $S/40_hibert_rr.slurm"
echo "results : python -m dalm.eval.aggregate --logdir \$DALM_DATA/logs/rr --baseline default__pos-none"
