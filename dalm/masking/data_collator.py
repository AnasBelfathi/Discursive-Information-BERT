"""Data collator that masks whole words chosen by an importance score.

Extends ``DataCollatorForWholeWordMask``: instead of picking the 15% of words to
mask uniformly at random, it orders candidate words by ``example[score_column]``
and masks the top-ranked ones (``top_n``) or samples them proportionally to their
score (``weighted_random``).

Adapted from legal-masking's ``custom_data_collator.py`` (Torch + NumPy paths only).
"""
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Union

import numpy as np
from transformers import (
    BertTokenizer,
    BertTokenizerFast,
    DataCollatorForWholeWordMask,
    RobertaTokenizer,
    RobertaTokenizerFast,
    XLMRobertaTokenizer,
    XLMRobertaTokenizerFast,
)

_WWM_TOKENIZERS = (
    BertTokenizer,
    BertTokenizerFast,
    RobertaTokenizer,
    RobertaTokenizerFast,
    XLMRobertaTokenizer,
    XLMRobertaTokenizerFast,
)


def tolist(x):
    if isinstance(x, list):
        return x
    if hasattr(x, "numpy"):
        x = x.numpy()
    return x.tolist()


def _torch_collate_batch(examples, tokenizer, pad_to_multiple_of=None):
    import torch

    if isinstance(examples[0], (list, tuple, np.ndarray)):
        examples = [torch.tensor(e, dtype=torch.long) for e in examples]
    length_of_first = examples[0].size(0)
    same_length = all(x.size(0) == length_of_first for x in examples)
    if same_length and (pad_to_multiple_of is None or length_of_first % pad_to_multiple_of == 0):
        return torch.stack(examples, dim=0)
    if tokenizer._pad_token is None:
        raise ValueError(f"{tokenizer.__class__.__name__} has no pad token")
    max_length = max(x.size(0) for x in examples)
    if pad_to_multiple_of is not None and max_length % pad_to_multiple_of != 0:
        max_length = ((max_length // pad_to_multiple_of) + 1) * pad_to_multiple_of
    result = examples[0].new_full([len(examples), max_length], tokenizer.pad_token_id)
    for i, ex in enumerate(examples):
        if tokenizer.padding_side == "right":
            result[i, : ex.shape[0]] = ex
        else:
            result[i, -ex.shape[0] :] = ex
    return result


def _numpy_collate_batch(examples, tokenizer, pad_to_multiple_of=None):
    if isinstance(examples[0], (list, tuple)):
        examples = [np.array(e, dtype=np.int64) for e in examples]
    length_of_first = len(examples[0])
    same_length = all(len(x) == length_of_first for x in examples)
    if same_length and (pad_to_multiple_of is None or length_of_first % pad_to_multiple_of == 0):
        return np.stack(examples, axis=0)
    if tokenizer._pad_token is None:
        raise ValueError(f"{tokenizer.__class__.__name__} has no pad token")
    max_length = max(len(x) for x in examples)
    if pad_to_multiple_of is not None and max_length % pad_to_multiple_of != 0:
        max_length = ((max_length // pad_to_multiple_of) + 1) * pad_to_multiple_of
    result = np.full((len(examples), max_length), tokenizer.pad_token_id, dtype=examples[0].dtype)
    for i, ex in enumerate(examples):
        if tokenizer.padding_side == "right":
            result[i, : ex.shape[0]] = ex
        else:
            result[i, -ex.shape[0] :] = ex
    return result


@dataclass
class DataCollatorForSelectiveMasking(DataCollatorForWholeWordMask):
    """Whole-word masking driven by per-word importance scores."""

    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(12345))
    score_column: Union[str, int] = "importance_weight"
    mask_choice_strategy: str = "weighted_random"  # or "top_n"
    temperature: float = 0.1

    # -- word reconstruction ------------------------------------------------- #
    def get_ref_tokens(self, e) -> List[str]:
        ref_tokens = [self.tokenizer._convert_id_to_token(i) for i in tolist(e["input_ids"])]
        if "chinese_ref" in e:
            ref_pos = set(tolist(e["chinese_ref"]))
            for i in range(len(ref_tokens)):
                if i in ref_pos:
                    ref_tokens[i] = "##" + ref_tokens[i]
        return ref_tokens

    def reconstruct_words_from_subtokens(self, input_tokens: List[str]):
        cand_indexes: List[List[int]] = []
        words: List[str] = []
        specials = [
            v
            for k, v in self.tokenizer.special_tokens_map.items()
            if k not in ("unk_token", "mask_token")
        ]
        is_bert = isinstance(self.tokenizer, (BertTokenizer, BertTokenizerFast))
        is_roberta = isinstance(self.tokenizer, (RobertaTokenizer, RobertaTokenizerFast))
        is_xlmr = isinstance(self.tokenizer, (XLMRobertaTokenizer, XLMRobertaTokenizerFast))

        for i, token in enumerate(input_tokens):
            if token in specials:
                continue
            if is_bert:
                if cand_indexes and token.startswith("##"):
                    cand_indexes[-1].append(i)
                    words[-1] += token[2:]
                else:
                    cand_indexes.append([i])
                    words.append(token)
            elif is_roberta:
                if cand_indexes and not token.startswith("Ġ"):
                    cand_indexes[-1].append(i)
                    words[-1] += token.replace("Ċ", "")
                else:
                    cand_indexes.append([i])
                    words.append(token.replace("Ġ", "").replace("Ċ", ""))
            elif is_xlmr:
                if cand_indexes and not token.startswith("▁"):
                    cand_indexes[-1].append(i)
                    words[-1] += token
                else:
                    cand_indexes.append([i])
                    words.append(token[1:])
            else:
                raise ValueError("Whole-word masking implemented for BERT/RoBERTa/XLM-R only")

        if cand_indexes and len(cand_indexes[-1]) == 0:
            cand_indexes = cand_indexes[:-1]
        return cand_indexes, words

    # -- masking choice ---------------------------------------------------- #
    def _weighted_random_order(self, scores):
        temp = [s ** (1 / self.temperature) for s in scores]
        total = sum(temp)
        if total <= 0:
            probs = [1.0 / len(scores)] * len(scores)
        else:
            probs = [s / total for s in temp]
        order = self.rng.choice(
            range(len(scores)), size=len(scores), replace=False, p=probs
        )
        return order.tolist()

    @staticmethod
    def _top_n_order(scores):
        return np.argsort(scores)[::-1].tolist()

    def _whole_word_mask(self, input_tokens, word_importance_scores, max_predictions=512):
        if not isinstance(self.tokenizer, _WWM_TOKENIZERS):
            warnings.warn("Selective masking expects a BERT/RoBERTa-like tokenizer.")

        cand_indexes, _ = self.reconstruct_words_from_subtokens(input_tokens)

        if len(word_importance_scores) != len(cand_indexes):
            # Defensive: fall back to uniform if lengths drifted (short/edge chunks)
            word_importance_scores = [1.0] * len(cand_indexes)

        if self.mask_choice_strategy == "weighted_random":
            order = self._weighted_random_order(word_importance_scores)
        elif self.mask_choice_strategy == "top_n":
            order = self._top_n_order(word_importance_scores)
        else:
            raise ValueError(f"Unknown mask_choice_strategy: {self.mask_choice_strategy}")

        cand_indexes = [cand_indexes[i] for i in order]

        num_to_predict = min(
            max_predictions, max(1, int(round(len(input_tokens) * self.mlm_probability)))
        )
        masked_lms: List[int] = []
        covered = set()
        for index_set in cand_indexes:
            if len(masked_lms) >= num_to_predict:
                break
            if len(masked_lms) + len(index_set) > num_to_predict:
                continue
            if any(idx in covered for idx in index_set):
                continue
            for idx in index_set:
                covered.add(idx)
                masked_lms.append(idx)

        return [1 if i in covered else 0 for i in range(len(input_tokens))]

    # -- call ------------------------------------------------------------- #
    def _build_mask_labels(self, examples):
        mask_labels = []
        for e in examples:
            ref_tokens = [
                self.tokenizer._convert_id_to_token(i) for i in tolist(e["input_ids"])
            ]
            if "chinese_ref" in e:
                ref_pos = set(tolist(e["chinese_ref"]))
                for i in range(len(ref_tokens)):
                    if i in ref_pos:
                        ref_tokens[i] = "##" + ref_tokens[i]
            mask_labels.append(self._whole_word_mask(ref_tokens, e[self.score_column]))
        return mask_labels

    def torch_call(self, examples):
        if isinstance(examples[0], Mapping):
            input_ids = [e["input_ids"] for e in examples]
        else:
            input_ids = examples
            examples = [{"input_ids": e} for e in examples]

        batch_input = _torch_collate_batch(
            input_ids, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of
        )
        mask_labels = self._build_mask_labels(examples)
        batch_mask = _torch_collate_batch(
            mask_labels, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of
        )
        inputs, labels = self.torch_mask_tokens(batch_input, batch_mask)
        return {"input_ids": inputs, "labels": labels}

    def numpy_call(self, examples):
        if isinstance(examples[0], Mapping):
            input_ids = [e["input_ids"] for e in examples]
        else:
            input_ids = examples
            examples = [{"input_ids": e} for e in examples]

        batch_input = _numpy_collate_batch(
            input_ids, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of
        )
        mask_labels = self._build_mask_labels(examples)
        batch_mask = _numpy_collate_batch(
            mask_labels, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of
        )
        inputs, labels = self.numpy_mask_tokens(batch_input, batch_mask)
        return {"input_ids": inputs, "labels": labels}


def demonstrate_data_collator(data_collator, tokenized_dataset, tokenizer, num_examples=2):
    import logging

    log = logging.getLogger(__name__)
    samples = [tokenized_dataset[i] for i in range(min(num_examples, len(tokenized_dataset)))]
    for s in samples:
        chunk = data_collator([s])["input_ids"][0]
        log.info("masked example: %s", tokenizer.decode(chunk))
