#!/usr/bin/env bash
# End-to-end smoke test on a tiny corpus. CPU / Apple MPS friendly.
# Goal: prove every stage of the pipeline runs and hands off to the next.
# NOT a scientific run (1 seed, 1 epoch, ~200 docs).
#
#   bash scripts/local/smoke.sh
#
# Needs network once to fetch `bert-base-uncased`. Everything else is offline
# (the pre-training corpus is built from the rhetorical-role documents).
#
# Requires RR_RAW: a directory containing the LegalEval RR train.json/dev.json
# (see README "Data" section for where to get them), e.g.:
#   RR_RAW=data/raw/legaleval bash scripts/local/smoke.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$(pwd)

RR_RAW=${RR_RAW:?"set RR_RAW to a directory containing train.json/dev.json (LegalEval RR data, see README)"}
WORK=${WORK:-"$ROOT/.smoke"}
BASE_MODEL=${BASE_MODEL:-bert-base-uncased}

rm -rf "$WORK"
mkdir -p "$WORK"

echo "== 0. rhetorical-role data =========================================="
python -m dalm.data.prepare_rr \
    --train "$RR_RAW/train.json" \
    --dev   "$RR_RAW/dev.json" \
    --dev-as-test \
    --out-dir "$WORK/data/rr"

echo "== 0b. pre-training corpus (offline, from RR docs) =================="
python -m dalm.data.prepare_corpus \
    --source rr --rr-dir "$WORK/data/rr" --out-dir "$WORK/corpus"

for STRAT in default metadiscourse; do
  echo "== 1. preprocess ($STRAT) ========================================"
  python -m dalm.pretrain.preprocess \
      --corpus-dir "$WORK/corpus" --cache-dir "$WORK/cache" \
      --base-model "$BASE_MODEL" \
      --mask-strategy "$STRAT" --chunk-size 128 --num-workers 1

  echo "== 2. continual pre-training ($STRAT) ============================"
  python -m dalm.pretrain.run_pretrain \
      --data-dir "$WORK/cache/final/${BASE_MODEL##*/}-${STRAT}-c128" \
      --base-model "$BASE_MODEL" \
      --mask-strategy "$STRAT" --mask-choice weighted_random \
      --chunk-size 128 --batch-size 4 --grad-accum 1 --num-epochs 1 \
      --output-dir "$WORK/checkpoints" --run-name "mlm-${STRAT}"
done

MLM_META="$WORK/checkpoints/mlm-metadiscourse/final"
MLM_RAND="$WORK/checkpoints/mlm-default/final"

echo "== 3. fine-tune RR: baseline (random mask, no position) ==========="
python -m dalm.finetune.run_rr \
    --base-model "$MLM_RAND" --rr-dir "$WORK/data/rr" \
    --position-scheme none --exp-name baseline \
    --seeds 1 --epochs 1 --batch-size 8 --max-seq-len 128 \
    --output-dir "$WORK/logs/rr"

echo "== 3b. fine-tune RR: combined (metadiscourse mask + position) ====="
python -m dalm.finetune.run_rr \
    --base-model "$MLM_META" --rr-dir "$WORK/data/rr" \
    --position-scheme normalized --exp-name combined \
    --seeds 1 --epochs 1 --batch-size 8 --max-seq-len 128 \
    --output-dir "$WORK/logs/rr"

echo "== 3c. fine-tune RR: HiBERT (hierarchical, phase 2) =============="
python -m dalm.finetune.run_hibert \
    --base-model "$MLM_META" --rr-dir "$WORK/data/rr" \
    --position-scheme normalized --doc-window 3 --exp-name hibert-combined \
    --seeds 1 --epochs 1 --batch-size 2 --grad-accum 1 \
    --max-seq-len 64 --max-sentences 16 \
    --output-dir "$WORK/logs/rr"

echo "== 4. aggregate ================================================="
python -m dalm.eval.aggregate --logdir "$WORK/logs/rr" --baseline baseline

echo
echo "SMOKE OK -> artefacts under $WORK"
