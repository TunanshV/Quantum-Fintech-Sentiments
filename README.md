# Hybrid Quantum-Classical Financial Sentiment Analysis

This repository compares classical, deep learning, and quantum-hybrid approaches for financial news sentiment classification.

It is a small research-style project, but the code is organized so each model can be trained, evaluated, and compared from the same dataset.

## Models Compared

| Model                | Architecture                                                | Test Accuracy (Common Set) |
| -------------------- | ----------------------------------------------------------- | -------------------------- |
| Logistic Regression  | TF-IDF + LR                                                 | 70.28%                     |
| BiLSTM               | Embedding + Bidirectional LSTM                              | 71.22%                     |
| **Hybrid VQC**       | **FinBERT (frozen) → PCA(8) → Variational Quantum Circuit** | **78.96%**                 |
| FinBERT (fine-tuned) | Transformer fine-tuned on financial text                    | 82.14%                     |

> All models are evaluated on the same zero-leakage out-of-sample intersection test set (1,383 samples).

## What Is Included

- End-to-end training scripts for classical, neural, transformer, and hybrid quantum models.
- Shared comparison tooling so results can be reproduced on the same held-out headlines.
- Saved metrics, plots, and comparison exports under `models/` and `outputs/`.

## Project Structure

```
minor_project/
├── classical_model.py          # Logistic Regression (TF-IDF)
├── lstm_model.py               # BiLSTM model (Keras/TensorFlow)
├── finbert_model.py            # FinBERT fine-tuning (HuggingFace)
├── hybrid_vqc_pennylane.py     # Hybrid VQC (PennyLane + PyTorch)
├── compare_models.py           # Cross-model comparison & visualization
├── download_datasets.py        # Dataset download script
├── requirements.txt            # Python dependencies
├── data/                       # Dataset (merged_financial_data_v2.csv)
├── models/                     # Saved model weights & metrics JSON
└── outputs/
    ├── comparison/             # Comparison plots & research report
    └── *.png                   # Per-model training analysis plots
```

## Quantum Circuit Design

The hybrid model is intentionally compact so the quantum part stays easy to inspect.

- **8 qubits**, **2 data re-uploading layers**
- Angle Encoding via RY gates (Pérez-Salinas 2020)
- Hardware-Efficient Ansatz with Ring Entanglement (CNOT gates)
- Local cost function (per-qubit PauliZ) — barren plateau resistant
- Only **419 trainable parameters** — achieves 78.96% accuracy

## Datasets

The final dataset is a merged, deduplicated collection of the following sources, yielding about 34.3k unique headlines:

1. **Twitter Financial News Sentiment** — [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
2. **FinGPT Sentiment Classification** — [FinGPT/fingpt-sentiment-cls](https://huggingface.co/datasets/FinGPT/fingpt-sentiment-cls)
3. **Financial PhraseBank** — [takala/financial_phrasebank](https://huggingface.co/datasets/takala/financial_phrasebank)
4. **Kaggle Financial Sentiment** — [Sentiment Analysis for Financial News](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
5. **Local NewsAPI Classified** — Self-collected headlines classified using custom parameters.

## Setup

The commands below assume a Unix-like shell. On Windows, use PowerShell or Git Bash equivalents.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets
python3 download_datasets.py

# 4. Train models (in order)
python3 classical_model.py
python3 lstm_model.py
python3 finbert_model.py
python3 hybrid_vqc_pennylane.py

# 5. Run comparison
python3 compare_models.py
```

## Key Research Finding

The Hybrid VQC, using only **419 parameters**, outperforms both the Logistic Regression model and the BiLSTM (with 390K parameters), demonstrating the potential of quantum representations for NLP tasks in resource-constrained settings.

## Requirements

- Python 3.12+
- TensorFlow / Keras
- PyTorch
- PennyLane
- HuggingFace Transformers
- scikit-learn, pandas, numpy, matplotlib, seaborn

See `requirements.txt` for pinned versions.
