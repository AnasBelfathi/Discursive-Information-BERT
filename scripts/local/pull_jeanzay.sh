#!/usr/bin/env bash
# Pull result files (not model weights) from Jean Zay back to this machine,
# through the Nantes bastion. Symmetric to push_jeanzay.sh.
#
#   bash scripts/local/pull_jeanzay.sh            # pull
#   bash scripts/local/pull_jeanzay.sh --dry-run   # preview
set -euo pipefail
cd "$(dirname "$0")/../.."

BASTION_USER=${BASTION_USER:?"set BASTION_USER (your university/institute SSH login)"}
BASTION_HOST=${BASTION_HOST:?"set BASTION_HOST (your bastion/jump host)"}
JZ_USER=${JZ_USER:?"set JZ_USER (your Jean Zay login)"}
JZ_WORK=${JZ_WORK:?"set JZ_WORK (your $WORK path on Jean Zay)"}
REMOTE_DATA="$JZ_WORK/dalm"
REMOTE_HOME="$JZ_WORK/discourse-legal-masking"

LOCAL_OUT=${LOCAL_OUT:-results/jeanzay}
EXTRA=${1:-}

SSH_OPTS="ssh -o 'ProxyCommand ssh ${BASTION_USER}@${BASTION_HOST} -W %h:%p'"

echo "== fine-tuning results (predict_results.json, predictions.jsonl, reports) =="
mkdir -p "$LOCAL_OUT/logs/rr"
rsync -amz --progress $EXTRA \
    -e "$SSH_OPTS" \
    --exclude='train/' \
    --include='*/' \
    --include='predict_results.json' \
    --include='predictions.jsonl' \
    --include='classification_report.txt' \
    --include='summary.json' \
    --include='run.log' \
    --exclude='*' \
    "${JZ_USER}@jean-zay.idris.fr:${REMOTE_DATA}/logs/rr/" \
    "$LOCAL_OUT/logs/rr/"

echo
echo "== pre-training logs (loss curves, no model weights) =="
mkdir -p "$LOCAL_OUT/checkpoints"
rsync -amz --progress $EXTRA \
    -e "$SSH_OPTS" \
    --include='*/' \
    --include='pretrain.log' \
    --exclude='*' \
    "${JZ_USER}@jean-zay.idris.fr:${REMOTE_DATA}/checkpoints/" \
    "$LOCAL_OUT/checkpoints/"

echo
echo "== SLURM job logs =="
mkdir -p "$LOCAL_OUT/slurm"
rsync -amz --progress $EXTRA \
    -e "$SSH_OPTS" \
    "${JZ_USER}@jean-zay.idris.fr:${REMOTE_HOME}/logs/slurm/" \
    "$LOCAL_OUT/slurm/"

echo
echo "pulled into $LOCAL_OUT/"
find "$LOCAL_OUT/logs/rr" -name predict_results.json | wc -l | xargs echo "predict_results.json files:"
