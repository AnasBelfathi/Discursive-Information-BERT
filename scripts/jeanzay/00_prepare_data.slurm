#!/bin/bash
#SBATCH --job-name=dalm-data
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --partition=prepost          # CPU / network node (has internet)
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread

# Runs on a 'prepost' node because it needs internet (HF Hub).
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/jeanzay/env.sh"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

# 1) rhetorical-role data
#    --dev-as-test : dev = test set ; validation is held out from train by run_rr.
#    Drop --dev-as-test and add `--test .../test.json` if you have the LegalEval test set.
python -m dalm.data.prepare_rr \
    --train "$DALM_DATA/raw/legaleval/train.json" \
    --dev   "$DALM_DATA/raw/legaleval/dev.json" \
    --dev-as-test \
    --out-dir "$DALM_DATA/data/rr"

# 2) pre-training corpus. Controlled by env.sh:
#    DALM_CORPUS_SOURCE (lex_files|rr), DALM_SUBSETS, DALM_MAX_DOCS.
if [ "${DALM_CORPUS_SOURCE:-lex_files}" = "lex_files" ]; then
    CORPUS_ARGS=()
    [ -n "${DALM_MAX_DOCS:-}" ] && CORPUS_ARGS+=(--max-docs-per-split "${DALM_MAX_DOCS}")
    python -m dalm.data.prepare_corpus \
        --source lex_files \
        --subsets ${DALM_SUBSETS:-ecthr_cases eurlex indian_courts_cases} \
        "${CORPUS_ARGS[@]}" \
        --out-dir "$DALM_DATA/corpus"
else
    python -m dalm.data.prepare_corpus \
        --source rr --rr-dir "$DALM_DATA/data/rr" \
        --out-dir "$DALM_DATA/corpus"
fi

# 3) pre-cache the base model so compute nodes can run offline
python -c "from transformers import AutoModelForMaskedLM, AutoTokenizer; \
    [f('$BASE_MODEL') for f in (AutoModelForMaskedLM.from_pretrained, AutoTokenizer.from_pretrained)]"
