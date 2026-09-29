"""Continual MLM pre-training with (optionally) selective masking.

Consumes the on-disk datasets produced by ``dalm.pretrain.preprocess`` and
writes model checkpoints under ``<output-dir>/<run-name>/``.

Usage
-----
python -m dalm.pretrain.run_pretrain \
    --data-dir cache_dir/final/bert-base-uncased-metadiscourse-c512 \
    --base-model bert-base-uncased \
    --mask-strategy metadiscourse --mask-choice weighted_random \
    --batch-size 16 --grad-accum 16 --num-epochs 10 \
    --output-dir checkpoints
"""
import argparse
import logging
import math
import os
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    DataCollatorForWholeWordMask,
    Trainer,
    TrainingArguments,
)

from dalm.masking.data_collator import (
    DataCollatorForSelectiveMasking,
    demonstrate_data_collator,
)
from dalm.masking.scoring_functions import MASKING_STRATEGIES
from dalm.masking.tokenize_utils import initialize_tokenizer
from dalm.utils import get_device, resolve_jeanzay_model, set_seed, setup_logging, supports_fp16

logger = logging.getLogger(__name__)


def build_training_args(output_dir, batch_size, grad_accum, num_epochs, lr, logging_dir):
    kwargs = dict(
        output_dir=output_dir,
        save_strategy="epoch",
        logging_steps=50,
        logging_dir=logging_dir,
        log_level="info",
        save_total_limit=3,
        load_best_model_at_end=True,
        num_train_epochs=num_epochs,
        learning_rate=lr,
        weight_decay=0.01,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        report_to=["tensorboard"],
        push_to_hub=False,
        fp16=supports_fp16(),
        remove_unused_columns=False,  # keep importance_weight
    )
    # transformers renamed evaluation_strategy -> eval_strategy around 4.46
    try:
        return TrainingArguments(evaluation_strategy="epoch", **kwargs)
    except TypeError:
        return TrainingArguments(eval_strategy="epoch", **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, help="output of dalm.pretrain.preprocess")
    p.add_argument("--base-model", default="bert-base-uncased")
    p.add_argument("--mask-strategy", choices=list(MASKING_STRATEGIES), default="default")
    p.add_argument("--mask-choice", choices=["weighted_random", "top_n"], default="weighted_random")
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--num-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--run-name", default=None)
    p.add_argument("--distributed", action="store_true", help="init NCCL process group (Jean Zay)")
    p.add_argument(
        "--from-scratch", action="store_true",
        help="random-init the model (architecture/vocab from --base-model) instead of "
             "loading its pretrained weights -- reproduces the 'Scratch' setting of the "
             "ICAIL paper instead of 'Continual'.",
    )
    args = p.parse_args()

    if args.distributed:
        import idr_torch
        import torch.distributed as dist

        dist.init_process_group(
            backend="nccl", init_method="env://",
            world_size=idr_torch.size, rank=idr_torch.rank,
        )

    set_seed(args.seed)

    base_model = resolve_jeanzay_model(args.base_model)
    model_name = base_model.rstrip("/").split("/")[-1]
    scratch_tag = "scratch-" if args.from_scratch else ""
    run_name = args.run_name or (
        f"{scratch_tag}{model_name}-{args.mask_strategy}-"
        f"{args.mask_choice if args.mask_strategy != 'default' else 'wwm'}-"
        f"c{args.chunk_size}-e{args.num_epochs}-b{args.batch_size}"
    )
    output_dir = Path(args.output_dir) / run_name
    (output_dir / "runs").mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=str(output_dir / "pretrain.log"))

    tokenizer = initialize_tokenizer(base_model)

    # data
    data_root = Path(args.data_dir)
    datasets = {}
    for split in ["train", "validation"]:
        path = data_root / split
        if path.exists():
            datasets[split] = load_from_disk(str(path))
    if "train" not in datasets:
        raise SystemExit(f"no train dataset under {data_root}")
    if "validation" not in datasets:
        logger.warning("no validation split; using a slice of train for eval")
        split = datasets["train"].train_test_split(test_size=0.05, seed=args.seed)
        datasets["train"], datasets["validation"] = split["train"], split["test"]

    datasets["train"] = datasets["train"].shuffle(seed=args.seed)

    # collator
    if args.mask_strategy == "default":
        collator = DataCollatorForWholeWordMask(tokenizer=tokenizer, return_tensors="pt")
    else:
        collator = DataCollatorForSelectiveMasking(
            tokenizer=tokenizer,
            return_tensors="pt",
            score_column="importance_weight",
            mask_choice_strategy=args.mask_choice,
        )
    demonstrate_data_collator(collator, datasets["train"], tokenizer, num_examples=2)

    # model
    if args.from_scratch:
        # Same architecture/vocab as base_model, but random-initialised weights
        # ("Scratch" setting of the ICAIL paper, vs. "Continual" = from_pretrained).
        config = AutoConfig.from_pretrained(base_model)
        model = AutoModelForMaskedLM.from_config(config)
        logger.info("from-scratch: random-initialised %s (no pretrained weights loaded)", base_model)
    else:
        model = AutoModelForMaskedLM.from_pretrained(base_model)
    model.to(torch.device(get_device()))
    logger.info("device: %s", model.device)

    training_args = build_training_args(
        str(output_dir), args.batch_size, args.grad_accum,
        args.num_epochs, args.lr, str(output_dir / "runs"),
    )
    if args.distributed:
        import idr_torch

        training_args.local_rank = idr_torch.local_rank

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    metrics = trainer.evaluate()
    try:
        metrics["perplexity"] = math.exp(metrics["eval_loss"])
    except (KeyError, OverflowError):
        pass
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    logger.info("final metrics: %s", metrics)
    logger.info("checkpoint saved to %s", output_dir / "final")


if __name__ == "__main__":
    main()
