# Sourced by every Jean Zay job. Adjust to your allocation.
# Strict mode only when run non-interactively (a .slurm script), never when you
# `source` it by hand — otherwise a failing command would kill your shell.
case $- in *i*) ;; *) set -euo pipefail ;; esac

# --- allocation ------------------------------------------------------------
export DALM_ACCOUNT=${DALM_ACCOUNT:-"xxx@v100"}          # continual pretraining + fine-tuning
export DALM_ACCOUNT_A100=${DALM_ACCOUNT_A100:-"xxx@a100"} # from-scratch pretraining (job 21)

# --- paths ---------------------------------------------------------------
export DALM_HOME=${DALM_HOME:-"$WORK/discourse-legal-masking"}
export DALM_DATA=${DALM_DATA:-"$WORK/dalm"}
export DALM_CACHE=${DALM_CACHE:-"$SCRATCH/dalm/cache_dir"}
export HF_HOME=${HF_HOME:-"$WORK/.cache/huggingface"}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"$SCRATCH/.cache/hf_datasets"}
# JZ compute nodes have no internet: pre-download models/datasets on a frontend
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

# --- software ----------------------------------------------------------
export DALM_MODULE=${DALM_MODULE:-pytorch-gpu/py3/2.3.0}   # `module avail pytorch-gpu`
# A100/H100 nodes have a different CPU (AMD) than V100 nodes (Intel): loading the
# default (Intel-tuned, e.g. intel-mkl) module there crashes with "Illegal
# instruction". DALM_ARCH switches to the matching module tree first.
# Set DALM_ARCH=a100 (job scripts on A100 do this) before sourcing this file.
export DALM_ARCH=${DALM_ARCH:-}
module purge
if [ -n "$DALM_ARCH" ]; then
    module load "arch/$DALM_ARCH"
fi
module load "$DALM_MODULE"
cd "$DALM_HOME"

# `dalm` is used straight from the source tree (no pip install on JZ, to avoid
# shadowing the module's numpy/pyarrow/etc). setup_frontend.sh only adds gensim + pytest.
export PYTHONPATH="$DALM_HOME:${PYTHONPATH:-}"

export BASE_MODEL=${BASE_MODEL:-bert-base-uncased}
export CHUNK_SIZE=${CHUNK_SIZE:-512}

# Pre-training corpus for job 00:
#   lex_files -> lexlms/lex_files zips from the HF Hub (real corpus)
#   rr        -> offline, ~245 docs from the RR data (quick pipeline check only)
export DALM_CORPUS_SOURCE=${DALM_CORPUS_SOURCE:-lex_files}

# Sub-corpora (lex_files zip names). Reduced run: the 3 smaller ones.
# Full run: add courtlistener uk_courts_cases uk_legislation us_contracts us_legislation ...
export DALM_SUBSETS="${DALM_SUBSETS:-ecthr_cases eurlex indian_courts_cases}"

# Docs kept per (subset, split). "15000" = reduced run. "" = keep everything.
export DALM_MAX_DOCS=${DALM_MAX_DOCS:-15000}

# masking strategies used across the study
MASK_STRATEGIES=(default tfidf metadiscourse)
# position schemes for the fine-tuning grid
POSITION_SCHEMES=(none absolute normalized quantile)
