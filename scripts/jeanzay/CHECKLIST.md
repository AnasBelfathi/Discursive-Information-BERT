# Jean Zay — check-list de bout en bout

Chemins (vérifier avec `echo $WORK $SCRATCH` sur JZ) :
`JZ_USER=<your-jz-login>`, `WORK=$WORK` (sauvegardé),
`SCRATCH=$SCRATCH` (purgé 30 j).
Repo poussé dans `$WORK/discourse-legal-masking`.

---

## 0. Depuis le Mac — pousser le code

```bash
cd .../discourse-legal-masking
bash scripts/local/push_jeanzay.sh --dry-run
bash scripts/local/push_jeanzay.sh
```

## 1. Sur un nœud de login JZ — environnement (une fois)

```bash
ssh jeanzay        # (via ~/.ssh/config + bastion)
cd $WORK/discourse-legal-masking

module avail pytorch-gpu           # noter une version dispo
# si besoin, éditer la version dans scripts/jeanzay/setup_frontend.sh et env.sh

bash scripts/jeanzay/setup_frontend.sh
```

Ça fait : `module load pytorch-gpu`, `pip install --user -e ".[test]"`,
`python -m dalm.setup_nltk`, et met `bert-base-uncased` + `legal-bert` dans
`$HF_HOME` ($WORK/.cache/huggingface).

Vérif : `python -m pytest -q tests/`

## 2. Données brutes LegalEval

```bash
mkdir -p $WORK/dalm/raw/legaleval
# y déposer train.json et dev.json (format LabelStudio OpenNyAI)
# -> dev servira de test (--dev-as-test), validation = hold-out de train
```

## 3. Configurer (une fois)

- `scripts/jeanzay/env.sh` :
  - `DALM_ACCOUNT` → `idracct` pour trouver le tien (probablement `<your-group>@v100`)
  - version du module `pytorch-gpu`
  - chemins `DALM_HOME / DALM_DATA / DALM_CACHE` si différents
- Le compte est passé par `submit_all.sh` via `$DALM_ACCOUNT` (env.sh) — rien à
  éditer dans les `.slurm`. Pour un `sbatch` direct : ajoute `--account=...@v100`.
- Tailles des job arrays (si tu changes la grille) :
  `10_` et `20_` → `0-2` (3 stratégies) ; `30_` → `0-11` ; `40_` → `0-5`

## 4. Test d'un seul cas (recommandé avant la grille)

```bash
salloc --account=$DALM_ACCOUNT --gres=gpu:1 -C v100-32g --time=00:40:00 --cpus-per-task=10
source scripts/jeanzay/env.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE   # frontend/salloc a internet si besoin

python -m dalm.data.prepare_rr --train $DALM_DATA/raw/legaleval/train.json \
    --dev $DALM_DATA/raw/legaleval/dev.json --dev-as-test --out-dir $DALM_DATA/data/rr
python -m dalm.data.prepare_corpus --source lex_files --subsets eurlex \
    --max-docs-per-split 300 --out-dir $DALM_DATA/corpus_test
python -m dalm.pretrain.preprocess --corpus-dir $DALM_DATA/corpus_test \
    --cache-dir $DALM_CACHE/test --base-model bert-base-uncased \
    --mask-strategy metadiscourse --chunk-size 512 --num-workers 10
python -m dalm.pretrain.run_pretrain \
    --data-dir $DALM_CACHE/test/final/bert-base-uncased-metadiscourse-c512 \
    --base-model bert-base-uncased --mask-strategy metadiscourse \
    --num-epochs 1 --batch-size 16 --output-dir $DALM_DATA/ckpt_test --run-name t
python -m dalm.finetune.run_rr --base-model $DALM_DATA/ckpt_test/t/final \
    --rr-dir $DALM_DATA/data/rr --position-scheme normalized \
    --exp-name test --seeds 1 --epochs 2 --output-dir $DALM_DATA/logs_test
exit
```

## 5. Lancer la chaîne complète

```bash
cd $WORK/discourse-legal-masking/scripts/jeanzay
bash submit_all.sh
```

Soumet avec dépendances : `00_prepare_data` (prepost, internet) → `10_preprocess`
(prepost, ×3) → `20_pretrain` (GPU ×4, ×3) → `30_finetune_rr` (GPU, ×12, 5 seeds
chacun).

HiBERT (optionnel), après `20_` :
```bash
sbatch --dependency=afterok:<JOBID_20> 40_hibert_rr.slurm
```

## 6. Suivi

```bash
squeue -u $USER
tail -f ../../logs/slurm/dalm-*.out
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
```

## 7. Résultats (nœud de login)

```bash
cd $WORK/discourse-legal-masking
python -m dalm.eval.aggregate --logdir $DALM_DATA/logs/rr --baseline default__pos-none
python -m dalm.eval.aggregate --logdir $DALM_DATA/logs/rr --to-csv > results.csv
python -m dalm.eval.error_analysis --logdir $DALM_DATA/logs/rr \
    --exp metadiscourse__pos-normalized --vs default__pos-none
```

## 8. Rapatrier (depuis le Mac)

```bash
rsync -az --progress \
  -e 'ssh -o "ProxyCommand ssh <you>@<your-institution-bastion> -W %h:%p"' \
  <your-jz-login>@jean-zay.idris.fr:$WORK/dalm/logs/ ./results_jeanzay/
```

---

## Axe "Scratch" (from-scratch, sur A100)

Reproduit le 2ᵉ réglage du papier ICAIL (poids réinitialisés au lieu de
`bert-base-uncased`). Réutilise le cache prétraité de job 10 — donc à lancer
**après** avoir fait tourner 00+10 sur le **corpus complet** (`DALM_MAX_DOCS=""`
dans `env.sh`) :

```bash
cd $WORK/discourse-legal-masking/scripts/jeanzay
bash submit_scratch.sh
```

Soumet `21_pretrain_scratch.slurm` (8×A100, `--account=$DALM_ACCOUNT_A100`) puis
`31_finetune_rr_scratch.slurm` (mêmes 12 cellules × 5 seeds, exp names
`scratch-<stratégie>__pos-<schéma>`). Les résultats atterrissent dans le même
`logs/rr/` que le run continual → `aggregate`/`error_analysis` les voient direct.

## Rappels JZ

- Nœuds de calcul = **pas d'internet**. Tout download → nœud de login (`setup_frontend.sh`)
  ou partition `prepost` (jobs `00_`/`10_`).
- `env.sh` force `HF_HUB_OFFLINE=1` ; seul `00_` le désactive.
- Cache preprocessing sur `$SCRATCH` (purge 30 j) ; checkpoints/logs sur `$WORK`.
- Quota `$WORK` : ~63 checkpoints possibles, surveille avec `idrquota -w`.
- `--distributed` (job `20_`) utilise `idr_torch` du module `pytorch-gpu`.
