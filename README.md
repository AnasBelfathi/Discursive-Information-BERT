# Discourse-Aware Legal Masking

Code to reproduce a study combining two complementary ways of injecting
**discursive information** into BERT for legal NLP, evaluated on
**Rhetorical Role labelling** (LegalEval@SemEval2023):

| Injection | Where | How |
|---|---|---|
| **Selective masking** | MLM pre-training objective | mask *genre* (meta-discourse) or *topic* (tf-idf) words preferentially instead of random words |
| **Sentence position** | model input | add a sentence-position embedding to BERT's input embeddings |

Two architectures are covered: a flat BERT-SentPos classifier, and a
sliding-window hierarchical encoder (HiBERT, in the style of
[lex-glue's `HierarchicalBert`](https://github.com/coastalcph/lex-glue/blob/main/models/hierbert.py)).

This repo builds on and combines two prior works:

- Belfathi, A. et al. (2025). *Is Selective Masking A Key to Improving Domain
  Adaptation for Masked Language Model?* ICAIL 2025.
  [doi:10.1145/3769126.3769216](https://doi.org/10.1145/3769126.3769216)
- Belfathi, A., Hernandez, N., Monceaux, L. (2023). *Enhancing Pre-Trained
  Language Models with Sentence Position Embeddings for Rhetorical Roles
  Recognition in Legal Opinions.* ASAIL @ ICAIL 2023.
  [hal-04138121](https://hal.science/hal-04138121)

**This repo contains code only** — no trained models, no datasets, no
results. See below for where to get the data and how to reproduce the study
end to end (locally for a quick check, then at scale on an HPC cluster).

---

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m dalm.setup_nltk        # NLTK stopwords, needed by the meta-discourse scorer
```

Python ≥ 3.9. Apple Silicon `mps` is auto-detected; `fp16` only turns on for CUDA.


## Pipeline

```
0. data          dalm.data.prepare_rr          RR_data/*.jsonl        (rhetorical-role labels)
                 dalm.data.prepare_corpus      corpus/*.json          (MLM pre-training corpus)
1. preprocess    dalm.pretrain.preprocess      cache_dir/             (tokenised + importance scores)
2. pre-training  dalm.pretrain.run_pretrain    checkpoints/           (continual or --from-scratch)
3. fine-tuning   dalm.finetune.run_rr          logs/rr/<exp>/seed_*/  (flat)
                 dalm.finetune.run_hibert      logs/rr/<exp>/seed_*/  (HiBERT)
```

### Data

- **Rhetorical-role labels**: [LegalEval@SemEval2023](https://sites.google.com/view/legaleval), sub-task A.
  LabelStudio-format JSON (`train.json`, `dev.json`, optionally the shared-task
  test set) — `dalm.data.prepare_rr` expects this exact format. A copy of
  `train.json`/`dev.json` was published alongside the ASAIL 2023 paper above;
  see the paper for the current link, or request the data from the LegalEval
  organisers directly.
- **Pre-training corpus**: subsets of
  [`lexlms/lex_files`](https://huggingface.co/datasets/lexlms/lex_files)
  (ECtHR, EU, Indian case law, ...), fetched automatically by `dalm.data.prepare_corpus`.

```bash
python -m dalm.data.prepare_rr \
    --train path/to/train.json --dev path/to/dev.json --dev-as-test \
    --out-dir data/rr

python -m dalm.data.prepare_corpus --source lex_files \
    --subsets ecthr_cases eurlex indian_courts_cases \
    --max-docs-per-split 15000 --out-dir corpus
```

### Local smoke test (CPU/MPS, a few minutes)

```bash
RR_RAW=path/to/legaleval bash scripts/local/smoke.sh   # dir with train.json/dev.json
```


### Full run on a SLURM cluster

`scripts/jeanzay/` was written for [Jean Zay](http://www.idris.fr/jean-zay/)
(IDRIS/GENCI) but only depends on generic SLURM + an Anaconda-style module
providing PyTorch/Transformers — adapt `env.sh`'s module name and account
variables for another cluster.

```bash
cd scripts/jeanzay
# edit env.sh: DALM_ACCOUNT, DALM_MODULE, DALM_SUBSETS, DALM_MAX_DOCS
bash setup_frontend.sh      # once: env + NLTK + pre-download base model
bash submit_all.sh          # 00 data -> 10 preprocess -> 20 pretrain -> 30 fine-tune (flat)
bash submit_scratch.sh      # optional: from-scratch pretraining + fine-tuning
sbatch --account=$DALM_ACCOUNT scripts/jeanzay/40_hibert_rr.slurm   # optional: HiBERT axis
```

See `scripts/jeanzay/CHECKLIST.md` for a step-by-step walkthrough.

`scripts/local/push_jeanzay.sh` / `pull_jeanzay.sh` sync code and results
between a workstation and the cluster through an SSH bastion; they require
`BASTION_USER`, `BASTION_HOST`, `JZ_USER`, `JZ_WORK` to be set as environment
variables (no institution-specific defaults are baked in).

### Reading results

```bash
python -m dalm.eval.report --logdir logs/rr                 # per-axis table + narrative
python -m dalm.eval.report --logdir logs/rr --include-hibert --to-markdown > results.md
python -m dalm.eval.aggregate --logdir logs/rr --baseline default__pos-none
python -m dalm.eval.error_analysis --logdir logs/rr --exp metadiscourse__pos-normalized --vs default__pos-none
```

---

## Structure

```
dalm/
  data/       RR data prep + MLM corpus prep + dataset/collator classes
  masking/    selective-masking scoring functions (tf-idf / meta-discourse) + collator
  pretrain/   corpus preprocessing + continual/from-scratch MLM pre-training
  models/     BERT-SentPos (flat) and HiBERT (sliding-window hierarchical) architectures
  finetune/   RR fine-tuning for both architectures
  eval/       aggregation, per-axis report, error analysis
scripts/
  local/      smoke test, sync helpers (push/pull to a remote cluster)
  jeanzay/    SLURM job scripts + setup checklist
configs/      default paths and the experiment-matrix definition
tests/        offline unit tests (no network, no model download)
```

## License

Code: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), matching the
two papers above. See `LICENSE`.
