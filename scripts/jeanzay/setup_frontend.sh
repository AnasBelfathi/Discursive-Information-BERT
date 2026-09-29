#!/usr/bin/env bash
# Run ONCE on a Jean Zay login node.
#
# Jean Zay's `pytorch-gpu` module ALREADY provides torch, numpy (1.x!),
# transformers, datasets, scikit-learn, pandas, scipy, nltk, tqdm, pyyaml,
# tensorboard, accelerate. Reinstalling any of them via pip --user shadows the
# module's build and breaks everything (NumPy 2.x vs 1.x). So we install ONLY:
#   - gensim  (+ smart_open)   : missing, needed for the meta-discourse scorer
#   - pytest  (+ pluggy/iniconfig) : missing, for the test suite
#   - the `dalm` package itself, with --no-deps
#
#   cd $WORK/discourse-legal-masking/scripts/jeanzay
#   bash setup_frontend.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

MODULE=${DALM_MODULE:-pytorch-gpu/py3/2.3.0}   # `module avail pytorch-gpu` to list
module purge
module load "$MODULE"
echo "python: $(which python)"

export HF_HOME=${HF_HOME:-"$WORK/.cache/huggingface"}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"$SCRATCH/.cache/hf_datasets"}
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

echo
echo "== 0. remove ML packages wrongly installed in ~/.local (they shadow the module) =="
# These MUST come from the module (consistent build). Safe if already absent.
# pyarrow-hotfix lives in the (read-only) module dir — leave it, it is a no-op
# for pyarrow >= 14. We only strip ~/.local shadows.
for pkg in numpy scipy pandas scikit-learn pyarrow \
           transformers tokenizers datasets accelerate huggingface-hub safetensors; do
    python -m pip uninstall -y -q "$pkg" 2>/dev/null || true
done

echo
echo "== 1. sanity: what the module provides =="
python - <<'PY'
import importlib
mods = ["torch","numpy","transformers","datasets","sklearn","pandas","scipy",
        "pyarrow","nltk","tqdm","yaml","tensorboard","accelerate","joblib"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        bad.append(m); print(f"  {m:14s} FAIL: {type(e).__name__}: {e}")
import numpy
assert numpy.__version__.startswith("1."), \
    f"NumPy is {numpy.__version__}, expected 1.x — a stray ~/.local copy remains"
if bad:
    raise SystemExit(f"\nbroken imports from the module: {bad}\n"
                     f"try: python -m pip uninstall -y {' '.join(bad)}  then re-run")
print("  -> all module imports OK, NumPy 1.x")
PY

echo
echo "== 2. drop any stray editable/partial dalm install in ~/.local =="
python -m pip uninstall -y -q dalm 2>/dev/null || true
rm -rf ~/.local/lib/python3.11/site-packages/dalm* \
       ~/.local/lib/python3.11/site-packages/__editable__*dalm* 2>/dev/null || true

echo
echo "== 3. install only the missing deps (no dependency resolution) =="
pip install --user --no-deps --no-build-isolation gensim smart_open
pip install --user --no-deps pytest pluggy iniconfig

# dalm itself is NOT installed: it runs from the source tree via PYTHONPATH.
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

echo
echo "== 4. NLTK resources =="
python -m dalm.setup_nltk

echo
echo "== 5. pre-download base models into HF_HOME =="
python - <<'PY'
from transformers import AutoModelForMaskedLM, AutoTokenizer
for m in ["bert-base-uncased", "nlpaueb/legal-bert-base-uncased"]:
    AutoModelForMaskedLM.from_pretrained(m)
    AutoTokenizer.from_pretrained(m)
print("cached under HF_HOME")
PY

echo
echo "== 6. verify =="
python -c "import dalm.data, dalm.masking, dalm.models, gensim; print('imports OK')"
python -m pytest -q tests/

echo
echo "DONE. In every NEW shell / interactive job, first:"
echo "  source scripts/jeanzay/env.sh     # module load + PYTHONPATH"
echo "(the .slurm scripts already do this)."
