"""Tokenisation + chunking helpers for the MLM pre-training corpus.

Adapted from legal-masking's ``my_tokenize.py``.
"""
import re

from transformers import (
    AutoTokenizer,
    BertTokenizer,
    BertTokenizerFast,
    RobertaTokenizer,
    RobertaTokenizerFast,
    XLMRobertaTokenizer,
    XLMRobertaTokenizerFast,
)

_BERT_SPECIALS = re.compile(r"(\[UNK|\[SEP|\[PAD|\[CLS|\[MASK)(\])")
_ROBERTA_SPECIALS = re.compile(r"(<s|</s|<unk|<pad|<mask)(>)")


def initialize_tokenizer(model_checkpoint: str = "bert-base-uncased"):
    return AutoTokenizer.from_pretrained(model_checkpoint)


def tokenize_function(tokenizer, examples):
    """Tokenise a batch of ``{"text": [...]}``; keep word_ids for fast tokenizers."""
    txt = examples["text"]

    if isinstance(tokenizer, (BertTokenizer, BertTokenizerFast)):
        pat = _BERT_SPECIALS
    elif isinstance(
        tokenizer,
        (RobertaTokenizer, RobertaTokenizerFast, XLMRobertaTokenizer, XLMRobertaTokenizerFast),
    ):
        pat = _ROBERTA_SPECIALS
    else:
        pat = None

    if pat is not None:
        txt = [pat.sub(r"\1 \2", t) for t in txt]

    result = tokenizer(txt)
    if tokenizer.is_fast:
        result["word_ids"] = [result.word_ids(i) for i in range(len(result["input_ids"]))]
    return result


def group_texts(examples, chunk_size: int, split_importance_weights: bool = True):
    """Segment each tokenised document into ``chunk_size`` blocks.

    When ``split_importance_weights`` is set, the per-word importance vector is
    sliced consistently with the token slice using ``word_ids``.
    """
    result = {key: [] for key in examples.keys()}

    for index in range(len(examples["input_ids"])):
        doc = {key: examples[key][index] for key in examples.keys()}
        doc_length = (len(doc["input_ids"]) // chunk_size) * chunk_size

        for start in range(0, doc_length, chunk_size):
            chunk = {
                key: doc[key][start : start + chunk_size]
                for key in doc
                if key != "importance_weight"
            }

            if split_importance_weights:
                wid = chunk["word_ids"]
                i = 0
                while i < len(wid) and wid[i] is None:
                    i += 1
                j = len(wid) - 1
                while j >= 0 and wid[j] is None:
                    j -= 1
                if i <= j:
                    beg, end = wid[i], wid[j]
                    chunk["importance_weight"] = doc["importance_weight"][beg : end + 1]
                else:
                    chunk["importance_weight"] = []

            for key in chunk:
                result[key].append(chunk[key])

    result["labels"] = list(result["input_ids"])
    return result
