# Enhancing Pre-Trained Language Models with Sentence Position Embeddings for Rhetorical Roles Recognition in Legal Opinions

<p align="center">
  <a href="https://hal.science/hal-04138121"><img src="https://img.shields.io/badge/Paper-HAL--04138121-blue?style=flat-square&logo=read-the-docs" alt="Paper"></a>
  <a href="https://sites.google.com/view/legaleval"><img src="https://img.shields.io/badge/Dataset-LegalEval%40SemEval2023-green?style=flat-square" alt="Dataset"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Conference-ASAIL%202023%20%40%20ICAIL-orange?style=flat-square" alt="Conference">
</p>

<p align="center">
  <b>Anas Belfathi &nbsp;·&nbsp; Nicolas Hernandez &nbsp;·&nbsp; Laura Monceaux</b><br>
  <i>Nantes Université, École Centrale Nantes, CNRS, LS2N, UMR 6004, F-44000 Nantes, France</i>
</p>

---

## Abstract

Legal opinions are lengthy, complex, and structurally diverse documents. Automatically identifying the **rhetorical role** (RR) of each sentence — such as PREAMBLE, FACTS, or RPC — is a fundamental step toward legal summarization, information extraction, and reasoning. We propose a novel approach that enriches BERT with **sentence-level position embeddings**, injected directly at the input layer, without any additional pre-training.

We study three position encoding schemes (absolute, normalized, and k-quantile) and evaluate them under two architectures: a flat BERT encoder (**BERT-SentPos**) and a shallow hierarchical encoder (**HiBERT**). Evaluated on the LegalEval@SemEval2023 benchmark, our best model — **HiBERT-AbsPosHalf** — matches the BERT-HSLN baseline (79% weighted F1) with significantly fewer parameters and lower computational cost.

---

## Overview

Legal documents present a unique challenge for NLP models: their average length exceeds **4,346 sub-words** (±2,151), well beyond the 512-token limit of most Pre-trained Language Models. Standard BERT treats each sentence in isolation, ignoring its position within the broader document structure — a crucial signal for RR prediction (e.g., a PREAMBLE is always at the beginning; RPC always at the end).

Our key insight: **where a sentence appears in a document tells you a lot about what role it plays.**

<p align="center">
  <img src="img/position.png" alt="Figure: average sentence position by RR label" width="600"/>
  <br><i>Figure 1: Average sentence position variation by rhetorical role label in the LegalEval dataset.</i>
</p>

---

## Models

### BERT-SentPos

A standard BERT encoder augmented with an extra **sentence position embedding** at the input layer. For each sentence, the model receives a pair of consecutive sentences (sentence *i* and *i+1*), and the position of sentence *i* is added to the standard BERT embedding sum:

```
Input Embedding = Token Emb. + Segment Emb. + Token Position Emb. + Sentence Position Emb.
```

Three position encodings are explored:

| Variant | Description |
|---|---|
| `BERT-AbsPos` | Absolute index of the sentence in the document |
| `BERT-NorPos` | Sentence index normalized w.r.t. the longest document in the corpus |
| `BERT-8-QuantilePos` | Sentence index mapped to 1 of 8 quantile buckets |

### HiBERT

A hierarchical extension of BERT-SentPos. Each sentence is first encoded by BERT-SentPos into a `[CLS]` representation. These sentence representations are then passed through a **2-layer Transformer encoder** (same specs as BERT) to model inter-sentence dependencies within a local window.

The window size is set to ±7 sentences (the average number of consecutive sentences sharing the same RR label in the training set). A half-window variant (±3 sentences) is also evaluated.

| Variant | Position | Window |
|---|---|---|
| `HiBERT-AbsPos` | Absolute | ±7 |
| `HiBERT-NorPos` | Normalized | ±7 |
| `HiBERT-AbsPosHalf` | Absolute | ±3 |
| `HiBERT-NorPosHalf` | Normalized | ±3 |

---

## Repository Structure

```
Discursive-Information-BERT/
├── notebooks/
│   ├── BERT_POS.ipynb        # BERT-SentPos: flat encoder with sentence position embeddings
│   └── HiBERT_POS.ipynb      # HiBERT: hierarchical encoder with sentence position embeddings
├── RR_data/
│   ├── train.json            # Training split (220 documents, 25,866 sentences)
│   └── dev.json              # Validation split (25 documents, 2,875 sentences)
└── README.md
```

---

## Dataset

We use the **LegalEval@SemEval2023** dataset (Sub-task A: Rhetorical Roles Prediction), comprising Indian legal court judgments annotated with **13 rhetorical role labels**.

| Split | Documents | Sentences | Max Sentence Position |
|---|---|---|---|
| Train | 220 | 25,866 | 385 |
| Validation | 25 | 2,875 | 348 |
| Test | 30 | 2,849 | 208 |
| **Total** | **275** | **31,590** | — |

The dataset is available via the [LegalEval competition page](https://sites.google.com/view/legaleval).

---

## Experiments

### Hyperparameters

| Parameter | Value |
|---|---|
| Batch size | 8 |
| Learning rate | 2e-5 |
| Epochs | {1, 2, 3} (selected per model) |
| Base model | `bert-base-uncased` |
| Max sequence length | 512 tokens |

### Results

Performance on the hidden test set. Primary metric: **Weighted F1 (wF1)**.

| Model | wP | wR | Acc | wF1 | MF1 |
|---|---|---|---|---|---|
| BERT-HSLN *(baseline)* | 0.79 | 0.81 | 0.81 | 0.79 | 0.57 |
| BERT | 0.69 | 0.67 | 0.67 | 0.65 | 0.47 |
| BERT-8-QuantilePos | 0.73 | 0.74 | 0.74 | 0.72 | 0.52 |
| BERT-AbsPos | 0.75 | 0.74 | 0.74 | 0.74 | 0.55 |
| BERT-NorPos | 0.76 | 0.77 | 0.77 | **0.75** | **0.58** |
| HiBERT-AbsPos | 0.76 | 0.74 | 0.74 | 0.75 | 0.56 |
| HiBERT-NorPos | 0.76 | 0.77 | 0.77 | 0.75 | 0.54 |
| HiBERT-NorPosHalf | 0.77 | 0.76 | 0.76 | 0.75 | 0.53 |
| **HiBERT-AbsPosHalf** | **0.77** | **0.79** | **0.79** | **0.77** | 0.54 |

**Key findings:**
- Plain BERT (without position) scores only 65% wF1 — position matters.
- Normalized position (`BERT-NorPos`) best controls for document length variation.
- Reducing the HiBERT window from ±7 to ±3 sentences consistently improves results, suggesting that sentence semantics depend more on **local** than global context.
- `HiBERT-AbsPosHalf` matches the BERT-HSLN baseline at **79% wF1** with a simpler, lighter architecture.

---

## Getting Started

### Requirements

```bash
pip install transformers torch scikit-learn
```

### Run BERT-SentPos

Open and run `notebooks/BERT_POS.ipynb` in [Google Colab](https://colab.research.google.com) or Jupyter.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/Discursive-Information-BERT/blob/main/notebooks/BERT_POS.ipynb)

### Run HiBERT

Open and run `notebooks/HiBERT_POS.ipynb`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/Discursive-Information-BERT/blob/main/notebooks/HiBERT_POS.ipynb)

---

## Citation

If you use this code or find our work useful, please cite:

```bibtex
@inproceedings{belfathi:hal-04138121,
  title     = {{Enhancing Pre-Trained Language Models with Sentence Position Embeddings 
                for Rhetorical Roles Recognition in Legal Opinions}},
  author    = {Belfathi, Anas and Hernandez, Nicolas and Monceaux, Laura},
  booktitle = {{6th Workshop on Automated Semantic Analysis of Information in Legal Text 
                (ASAIL), co-located with ICAIL 2023}},
  address   = {Braga, Portugal},
  year      = {2023},
  month     = jun,
  url       = {https://hal.science/hal-04138121},
  pdf       = {https://hal.science/hal-04138121v1/file/ASAIL2023-no-editor.pdf}
}
```

---

## Acknowledgments

This research was funded in whole or in part by **l'Agence Nationale de la Recherche (ANR)**, project ANR-22-CE38-0004.

The LegalEval dataset is part of the [OpenNyAI](https://opennyai.org/) initiative, funded by the [EkStep Foundation](https://ekstep.org/).

---

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).