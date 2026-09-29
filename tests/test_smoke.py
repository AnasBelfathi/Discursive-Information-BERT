"""Offline unit tests (no network, no model download)."""
import pytest

from dalm.data.rr_dataset import (
    LABEL2ID,
    build_examples,
    _sentence_position,
)
from dalm.masking.scoring_functions import MASKING_STRATEGIES, RandomScoring
from dalm.masking.tokenize_utils import group_texts


def test_masking_registry():
    for key in ["default", "random", "tfidf", "idf", "metadiscourse", "term"]:
        assert key in MASKING_STRATEGIES


def test_random_scoring_uniform():
    w = RandomScoring().score_sequence(["a", "b", "c", "d"])
    assert w == pytest.approx([0.25] * 4)


@pytest.mark.parametrize(
    "scheme,idx,doc_len,expected",
    [
        ("none", 5, 10, 0),
        ("absolute", 0, 10, 1),
        ("absolute", 999, 10, 511),          # capped at num_positions-1
        ("normalized", 9, 10, 511),          # last sentence -> max bucket
        ("quantile", 0, 8, 0),
        ("quantile", 7, 8, 7),
    ],
)
def test_sentence_position(scheme, idx, doc_len, expected):
    assert _sentence_position(idx, doc_len, scheme, num_positions=512) == expected


def test_build_examples_pairs_and_labels():
    docs = [{"doc_id": 1, "sentences": ["s0", "s1", "s2"], "labels": ["PREAMBLE", "FAC", "RPC"]}]
    ex = build_examples(docs, position_scheme="absolute", num_positions=512)
    assert len(ex) == 3
    assert ex[0]["text_a"] == "s0" and ex[0]["text_b"] == "s1"
    assert ex[2]["text_b"] == ""                       # last sentence: empty pair
    assert ex[1]["label"] == LABEL2ID["FAC"]
    assert [e["sentence_position"] for e in ex] == [1, 2, 3]


def test_group_texts_chunking():
    ex = {
        "input_ids": [list(range(10))],
        "attention_mask": [[1] * 10],
        "word_ids": [[None] + list(range(8)) + [None]],
    }
    out = group_texts(ex, chunk_size=4, split_importance_weights=False)
    assert all(len(c) == 4 for c in out["input_ids"])
    assert len(out["input_ids"]) == 2                  # 10 -> floor to 8 -> two chunks
    assert out["labels"] == out["input_ids"]
