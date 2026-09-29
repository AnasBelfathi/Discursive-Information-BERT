#!/usr/bin/env bash
# Sync this repo to Jean Zay through the Nantes bastion.
#   bash scripts/local/push_jeanzay.sh            # push code
#   bash scripts/local/push_jeanzay.sh --dry-run  # preview
set -euo pipefail
cd "$(dirname "$0")/../.."

BASTION_USER=${BASTION_USER:?"set BASTION_USER (your university/institute SSH login)"}
BASTION_HOST=${BASTION_HOST:?"set BASTION_HOST (your bastion/jump host)"}
JZ_USER=${JZ_USER:?"set JZ_USER (your Jean Zay login)"}
# $WORK on Jean Zay = fswork (backed up). Override: JZ_WORK=... bash push_jeanzay.sh
JZ_WORK=${JZ_WORK:?"set JZ_WORK (your $WORK path on Jean Zay)"}
DEST="$JZ_WORK/discourse-legal-masking"

EXTRA=${1:-}

rsync -az --progress $EXTRA \
    --exclude-from=.rsync-exclude \
    -e "ssh -o 'ProxyCommand ssh ${BASTION_USER}@${BASTION_HOST} -W %h:%p'" \
    ./ "${JZ_USER}@jean-zay.idris.fr:${DEST}/"

echo
echo "pushed to ${JZ_USER}@jean-zay:${DEST}"
echo "next (on a JZ login node):"
echo "  cd $DEST/scripts/jeanzay && bash setup_frontend.sh"
