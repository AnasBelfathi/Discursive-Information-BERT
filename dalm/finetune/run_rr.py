"""Fine-tune + evaluate a BERT-SentPos model on rhetorical-role labelling.

Runs one training per seed and writes, for each seed:

    <output-dir>/<exp-name>/seed_<s>/predict_results.json
    <output-dir>/<exp-name>/seed_<s>/classification_report.txt

``predict_results.json`` keys match ``dalm.eval.aggregate`` expectations.

Usage
-----
python -m dalm.finetune.run_rr \
    --base-model checkpoints/bert-base-uncased-metadiscourse-.../final \
    --rr-dir data/rr \
    --position-scheme normalized \
    --exp-name combined \
    --seeds 1 2 3 --epochs 20 --batch-size 16 --lr 3e-5 \
    --output-dir logs/rr
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoTokenizer, Trainer, TrainingArguments

from dalm.data.rr_dataset import (
    ID2LABEL,
    LABEL2ID,
    RR_LABELS,
    RRCollator,
    RhetoricalRoleDataset,
    build_examples,
    load_rr_jsonl,
)
from dalm.models.sentpos_bert import load_sentpos_model
from dalm.utils import resolve_jeanzay_model, set_seed, setup_logging, supports_fp16

logger = logging.getLogger(__name__)


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def write_predictions(path, examples, logits, preds, labels):
    probs = _softmax(np.asarray(logits, dtype=np.float64))
    with open(path, "w") as f:
        for ex, pr, p, g in zip(examples, probs, preds, labels):
            f.write(
                json.dumps(
                    {
                        "doc_id": ex["doc_id"],
                        "sent_index": ex["sent_index"],
                        "doc_len": ex["doc_len"],
                        "sentence_position": ex["sentence_position"],
                        "gold": int(g),
                        "pred": int(p),
                        "gold_label": ID2LABEL[int(g)],
                        "pred_label": ID2LABEL[int(p)],
                        "correct": bool(int(g) == int(p)),
                        "probs": [round(float(v), 5) for v in pr],
                    }
                )
                + "\n"
            )


def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "weighted-f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "macro-f1": f1_score(labels, preds, average="macro", zero_division=0),
        "micro-f1": f1_score(labels, preds, average="micro", zero_division=0),
        "accuracy": accuracy_score(labels, preds),
    }


def make_datasets(rr_dir, tokenizer, position_scheme, num_positions, max_seq_len,
                  val_frac=0.1, seed=42):
    import random

    rr_dir = Path(rr_dir)
    raw_docs = {}
    for split in ["train", "validation", "test"]:
        path = rr_dir / f"{split}.jsonl"
        if path.exists():
            raw_docs[split] = load_rr_jsonl(str(path))

    if "train" not in raw_docs:
        raise SystemExit(f"no train.jsonl under {rr_dir}")

    # No dedicated validation set -> hold out documents from train (never the test docs).
    if "validation" not in raw_docs:
        docs = list(raw_docs["train"])
        random.Random(seed).shuffle(docs)
        n_val = max(1, int(round(len(docs) * val_frac)))
        raw_docs["validation"] = docs[:n_val]
        raw_docs["train"] = docs[n_val:]
        logger.info(
            "held out %d/%d train documents as validation (val_frac=%.2f)",
            n_val, len(docs), val_frac,
        )

    if "test" not in raw_docs:
        logger.warning("no test.jsonl -> evaluating on 'validation' (optimistic)")
        raw_docs["test"] = raw_docs["validation"]

    out = {}
    for split, docs in raw_docs.items():
        examples = build_examples(docs, position_scheme, num_positions)
        out[split] = RhetoricalRoleDataset(examples, tokenizer, max_seq_len)
        logger.info("%s: %d docs -> %d examples", split, len(docs), len(examples))
    return out


def build_training_args(output_dir, epochs, batch_size, lr, seed):
    kwargs = dict(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="weighted-f1",
        greater_is_better=True,
        report_to=["tensorboard"],
        fp16=supports_fp16(),
        seed=seed,
        remove_unused_columns=False,
        label_names=["labels"],
    )
    try:
        return TrainingArguments(evaluation_strategy="epoch", **kwargs)
    except TypeError:
        return TrainingArguments(eval_strategy="epoch", **kwargs)


def run_seed(args, seed, datasets, tokenizer):
    set_seed(seed)
    seed_dir = Path(args.output_dir) / args.exp_name / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model = load_sentpos_model(
        base_model=args.base_model,
        num_labels=len(RR_LABELS),
        position_scheme=args.position_scheme,
        num_positions=args.num_positions,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = build_training_args(
        str(seed_dir / "train"), args.epochs, args.batch_size, args.lr, seed
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=RRCollator(tokenizer),
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    pred = trainer.predict(datasets["test"])
    logits = pred.predictions[0] if isinstance(pred.predictions, (tuple, list)) else pred.predictions
    preds = np.argmax(logits, axis=-1)
    labels = pred.label_ids

    write_predictions(
        seed_dir / "predictions.jsonl",
        datasets["test"].examples,
        logits,
        preds,
        labels,
    )

    metrics = {
        "predict_weighted-f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "predict_macro-f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "predict_micro-f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "predict_accuracy": float(accuracy_score(labels, preds)),
        "seed": seed,
        "exp_name": args.exp_name,
        "base_model": args.base_model,
        "position_scheme": args.position_scheme,
    }
    (seed_dir / "predict_results.json").write_text(json.dumps(metrics, indent=2))

    present = sorted(set(labels) | set(preds))
    report = classification_report(
        labels, preds,
        labels=present,
        target_names=[ID2LABEL[i] for i in present],
        zero_division=0,
    )
    (seed_dir / "classification_report.txt").write_text(report)
    logger.info("seed %d | wF1=%.4f mF1=%.4f", seed, metrics["predict_weighted-f1"], metrics["predict_macro-f1"])
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", required=True, help="HF id or path to an MLM checkpoint")
    p.add_argument("--rr-dir", default="data/rr")
    p.add_argument("--position-scheme", choices=["none", "absolute", "normalized", "quantile"],
                   default="normalized")
    p.add_argument("--num-positions", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="fraction of train docs held out for validation when no validation.jsonl")
    p.add_argument("--exp-name", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--output-dir", default="logs/rr")
    args = p.parse_args()

    if args.exp_name is None:
        stem = Path(args.base_model.rstrip("/")).name
        args.exp_name = f"{stem}__pos-{args.position_scheme}"

    setup_logging(logfile=str(Path(args.output_dir) / args.exp_name / "run.log"))
    logger.info("experiment: %s | seeds=%s", args.exp_name, args.seeds)

    tokenizer = AutoTokenizer.from_pretrained(resolve_jeanzay_model(args.base_model))
    datasets = make_datasets(
        args.rr_dir, tokenizer, args.position_scheme, args.num_positions,
        args.max_seq_len, val_frac=args.val_frac,
    )

    all_metrics = [run_seed(args, s, datasets, tokenizer) for s in args.seeds]

    wf1 = np.array([m["predict_weighted-f1"] for m in all_metrics])
    mf1 = np.array([m["predict_macro-f1"] for m in all_metrics])
    summary = {
        "exp_name": args.exp_name,
        "n_seeds": len(all_metrics),
        "weighted-f1_mean": float(wf1.mean()), "weighted-f1_std": float(wf1.std()),
        "macro-f1_mean": float(mf1.mean()), "macro-f1_std": float(mf1.std()),
    }
    (Path(args.output_dir) / args.exp_name / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("SUMMARY %s", summary)


if __name__ == "__main__":
    main()
