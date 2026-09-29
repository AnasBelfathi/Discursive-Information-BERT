"""Pre-process the MLM corpus: tokenise, score word importance, chunk.

Output: an on-disk 🤗 dataset per split, ready for ``dalm.pretrain.run_pretrain``:

    <cache_dir>/final/<model>-<strategy>-c<chunk>/<split>/

Usage
-----
python -m dalm.pretrain.preprocess \
    --corpus-dir corpus --cache-dir cache_dir \
    --base-model bert-base-uncased \
    --mask-strategy metadiscourse --chunk-size 512 --num-workers 8
"""
import argparse
import json
import logging
import os
from pathlib import Path

from datasets import Dataset

from dalm.masking.data_collator import DataCollatorForSelectiveMasking
from dalm.masking.scoring_functions import MASKING_STRATEGIES
from dalm.masking.tokenize_utils import group_texts, initialize_tokenizer, tokenize_function
from dalm.utils import resolve_jeanzay_model, setup_logging

logger = logging.getLogger(__name__)

SPLITS = ["train", "validation", "test"]
NEEDS_SCORING = {"random", "tfidf", "idf", "metadiscourse", "term"}


def load_corpus(corpus_dir: str) -> dict:
    out = {}
    for split in SPLITS:
        path = Path(corpus_dir) / f"{split}.json"
        if not path.exists():
            logger.warning("%s missing, skipping split", path)
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        out[split] = Dataset.from_list(rows)
        logger.info("loaded %s: %d documents", split, len(out[split]))
    return out


def doc_iter(dataset, column, batch_size=10000):
    for batch in dataset.iter(batch_size):
        for doc in batch[column]:
            yield doc


def apply_per_example(fn, batch, **kw):
    keys = list(batch.keys())
    n = len(batch[keys[0]])
    new = None
    for i in range(n):
        row = {k: batch[k][i] for k in keys}
        out = fn(row, **kw)
        if new is None:
            new = {k: [] for k in out}
        for k, v in out.items():
            new[k].append(v)
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", default="corpus")
    p.add_argument("--cache-dir", default="cache_dir")
    p.add_argument("--base-model", default="bert-base-uncased")
    p.add_argument("--mask-strategy", choices=list(MASKING_STRATEGIES), default="default")
    p.add_argument("--term-path", default=None)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-cache", action="store_true", help="force recompute")
    args = p.parse_args()

    setup_logging(logfile=os.path.join(args.cache_dir, "preprocess.log"))
    load_from_cache = not args.no_cache
    strategy = args.mask_strategy
    do_scoring = strategy in NEEDS_SCORING

    base_model = resolve_jeanzay_model(args.base_model)
    model_name = base_model.rstrip("/").split("/")[-1]
    tokenizer = initialize_tokenizer(base_model)

    cache = Path(args.cache_dir)
    for sub in ["tok", "scoring", "final"]:
        (cache / sub).mkdir(parents=True, exist_ok=True)

    datasets = load_corpus(args.corpus_dir)
    if "train" not in datasets or len(datasets["train"]) == 0:
        raise SystemExit(
            f"empty/missing train corpus at {args.corpus_dir} "
            f"— run dalm.data.prepare_corpus and check its output first"
        )
    # drop other empty splits so we don't try to save 0-row datasets
    datasets = {k: v for k, v in datasets.items() if len(v) > 0}

    # 1) tokenise -------------------------------------------------------------
    tokenized = {}
    for split, ds in datasets.items():
        tokenized[split] = ds.map(
            lambda ex: tokenize_function(tokenizer, ex),
            batched=True,
            remove_columns=list(ds.features),
            num_proc=args.num_workers,
            cache_file_name=str(cache / "tok" / f"{model_name}-{split}.arrow"),
            load_from_cache_file=load_from_cache,
        )

    collator = None
    if do_scoring:
        collator = DataCollatorForSelectiveMasking(tokenizer=tokenizer, return_tensors="pt")

        # 2) reconstruct whole words --------------------------------------
        def reconstruct(row):
            ref = collator.get_ref_tokens(row)
            _, words = collator.reconstruct_words_from_subtokens(ref)
            row["reconstructed_words"] = words
            return row

        for split in tokenized:
            tokenized[split] = tokenized[split].map(
                lambda b: apply_per_example(reconstruct, b),
                batched=True,
                num_proc=args.num_workers,
                cache_file_name=str(cache / "tok" / f"{model_name}-{split}-words.arrow"),
                load_from_cache_file=load_from_cache,
            )

        # 3) fit scorer on train ----------------------------------------
        scorer_cls = MASKING_STRATEGIES[strategy]
        scorer_kwargs = dict(
            docs=doc_iter(tokenized["train"], "reconstructed_words"),
            cache_file_prefix=str(cache / "scoring" / f"{model_name}-{strategy}-train"),
            load_from_cache_file=load_from_cache,
        )
        if strategy == "term":
            scorer_kwargs["term_path"] = args.term_path
        scorer = scorer_cls(**scorer_kwargs)

        # 4) per-word importance weights -------------------------------
        def add_weights(row):
            row["importance_weight"] = scorer.score_sequence(
                row.pop("reconstructed_words"), normalize=False
            )
            return row

        for split in tokenized:
            tokenized[split] = tokenized[split].map(
                lambda b: apply_per_example(add_weights, b),
                batched=True,
                num_proc=args.num_workers,
                remove_columns=["reconstructed_words"],
                cache_file_name=str(cache / "tok" / f"{model_name}-{split}-{strategy}-w.arrow"),
                load_from_cache_file=load_from_cache,
            )

    # 5) chunk --------------------------------------------------------------
    final_root = cache / "final" / f"{model_name}-{strategy}-c{args.chunk_size}"
    for split in tokenized:
        chunked = tokenized[split].map(
            lambda b: group_texts(b, args.chunk_size, split_importance_weights=do_scoring),
            batched=True,
            num_proc=args.num_workers,
            cache_file_name=str(cache / "tok" / f"{model_name}-{split}-{strategy}-c{args.chunk_size}.arrow"),
            load_from_cache_file=load_from_cache,
        )
        out_dir = final_root / split
        chunked.save_to_disk(str(out_dir))
        logger.info("saved %s: %d chunks -> %s", split, len(chunked), out_dir)

    logger.info("done. use --data-dir %s in run_pretrain", final_root)


if __name__ == "__main__":
    main()
