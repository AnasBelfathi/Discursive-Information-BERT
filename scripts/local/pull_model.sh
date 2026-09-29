#!/usr/bin/env bash
# Pull one MLM checkpoint's "final" folder (weights + tokenizer only, no
# optimizer state) from Jean Zay to this machine, through the Nantes bastion.
#
#   bash scripts/local/pull_model.sh mlm-tfidf
#   bash scripts/local/pull_model.sh mlm-metadiscourse
#   bash scripts/local/pull_model.sh mlm-tfidf --dry-run
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME=${1:?"usage: pull_model.sh <checkpoint-name, e.g. mlm-tfidf> [--dry-run]"}
EXTRA=${2:-}

BASTION_USER=${BASTION_USER:?"set BASTION_USER (your university/institute SSH login)"}
BASTION_HOST=${BASTION_HOST:?"set BASTION_HOST (your bastion/jump host)"}
JZ_USER=${JZ_USER:?"set JZ_USER (your Jean Zay login)"}
JZ_WORK=${JZ_WORK:?"set JZ_WORK (your $WORK path on Jean Zay)"}
REMOTE_DATA="$JZ_WORK/dalm"

LOCAL_OUT=${LOCAL_OUT:-hf_models/$NAME}
mkdir -p "$LOCAL_OUT"

SSH_OPTS="ssh -o 'ProxyCommand ssh ${BASTION_USER}@${BASTION_HOST} -W %h:%p'"

rsync -az --progress $EXTRA \
    -e "$SSH_OPTS" \
    "${JZ_USER}@jean-zay.idris.fr:${REMOTE_DATA}/checkpoints/${NAME}/final/" \
    "$LOCAL_OUT/"

echo
echo "pulled into $LOCAL_OUT/"
ls -la "$LOCAL_OUT/" 2>/dev/null || true
