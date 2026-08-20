"""
download_datasets.py
====================
Downloads and merges 3 large-scale financial sentiment datasets from HuggingFace
with the existing local data. Produces a clean merged CSV for retraining all models.

Datasets:
  1. Twitter Financial News Sentiment: https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment (~12K, MIT)
  2. FinGPT Sentiment Classification: https://huggingface.co/datasets/FinGPT/fingpt-sentiment-cls (~20-50K, MIT)
  3. Financial Phrasebank: https://huggingface.co/datasets/takala/financial_phrasebank (~4.8K, CC-BY-NC)
  4. Kaggle Financial Sentiment: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news (~4.8K)
  5. NewsAPI Classified: Self-collected and labeled headlines via NewsAPI.

Output: data/merged_financial_data_v2.csv  (columns: sentiment, text)
"""

import os
import pandas as pd
from datasets import load_dataset

# Paths
DATA_DIR   = "data"
ORIG_CSV   = os.path.join(DATA_DIR, "financial_news.csv")
NEWS_CSV   = os.path.join(DATA_DIR, "newsapi_classified.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "merged_financial_data_v2.csv")

os.makedirs(DATA_DIR, exist_ok=True)

# Label normalisation
VALID_LABELS = {"positive", "neutral", "negative"}

def normalise_label(raw) -> str | None:
    """Map any raw label string/int to positive/neutral/negative, or None."""
    if isinstance(raw, int):
        return {0: "negative", 1: "neutral", 2: "positive"}.get(raw)
    s = str(raw).strip().lower()
    if s in VALID_LABELS:
        return s
    if s in ("bearish", "bear"):  return "negative"
    if s in ("bullish", "bull"):  return "positive"
    if "positive" in s: return "positive"
    if "negative" in s: return "negative"
    if "neutral"  in s: return "neutral"
    return None

# 1. Existing local data
dfs = []

if os.path.exists(ORIG_CSV):
    df_orig = pd.read_csv(ORIG_CSV, names=["sentiment", "text"], header=0)
    df_orig["sentiment"] = df_orig["sentiment"].map(normalise_label)
    df_orig.dropna(subset=["sentiment", "text"], inplace=True)
    dfs.append(df_orig)
    print(f"[local] financial_news.csv      : {len(df_orig):>6} rows")

if os.path.exists(NEWS_CSV):
    df_news = pd.read_csv(NEWS_CSV)
    if "sentiment" in df_news.columns and "text" in df_news.columns:
        df_news = df_news[["sentiment", "text"]]
        df_news["sentiment"] = df_news["sentiment"].map(normalise_label)
        df_news.dropna(subset=["sentiment", "text"], inplace=True)
        dfs.append(df_news)
        print(f"[local] newsapi_classified.csv  : {len(df_news):>6} rows")

# 2. Twitter Financial News Sentiment
print("\n[HF] Loading zeroshot/twitter-financial-news-sentiment …")
try:
    tw = load_dataset("zeroshot/twitter-financial-news-sentiment", trust_remote_code=True)
    tw_rows = []
    for split in tw.values():
        for row in split:
            # column names vary — try common ones
            text  = row.get("text") or row.get("sentence") or row.get("headline") or ""
            label = row.get("label") or row.get("sentiment") or ""
            sent  = normalise_label(label)
            if sent and text.strip():
                tw_rows.append({"sentiment": sent, "text": text.strip()})
    df_tw = pd.DataFrame(tw_rows)
    dfs.append(df_tw)
    print(f"[HF]   twitter-financial-news   : {len(df_tw):>6} rows")
except Exception as e:
    print(f"[HF]   twitter-financial-news FAILED: {e}")

# 3. FinGPT Sentiment Classification
print("[HF] Loading FinGPT/fingpt-sentiment-cls …")
try:
    fg = load_dataset("FinGPT/fingpt-sentiment-cls", trust_remote_code=True)
    fg_rows = []
    for split in fg.values():
        for row in split:
            text  = (row.get("input") or row.get("text") or row.get("sentence") or "").strip()
            label = (row.get("output") or row.get("answer") or row.get("label") or "").strip()
            sent  = normalise_label(label)
            if sent and text:
                fg_rows.append({"sentiment": sent, "text": text})
    df_fg = pd.DataFrame(fg_rows)
    dfs.append(df_fg)
    print(f"[HF]   fingpt-sentiment-cls      : {len(df_fg):>6} rows")
except Exception as e:
    print(f"[HF]   fingpt-sentiment-cls FAILED: {e}")

# 4. Financial PhraseBank 
print("[HF] Loading takala/financial_phrasebank …")
try:
    pb = load_dataset("takala/financial_phrasebank", "sentences_allagree",
                      trust_remote_code=True)
    pb_rows = []
    for split in pb.values():
        for row in split:
            text  = (row.get("sentence") or row.get("text") or "").strip()
            label = row.get("label") if row.get("label") is not None else row.get("sentiment")
            sent  = normalise_label(label)
            if sent and text:
                pb_rows.append({"sentiment": sent, "text": text})
    df_pb = pd.DataFrame(pb_rows)
    dfs.append(df_pb)
    print(f"[HF]   financial_phrasebank      : {len(df_pb):>6} rows")
except Exception as e:
    print(f"[HF]   financial_phrasebank FAILED: {e}")

# Merge & Deduplicate
print("\nMerging datasets …")
df_all = pd.concat(dfs, ignore_index=True)
df_all["text"] = df_all["text"].astype(str).str.strip()
df_all.drop_duplicates(subset="text", inplace=True)
df_all = df_all[df_all["sentiment"].isin(VALID_LABELS)].reset_index(drop=True)

# Save
df_all.to_csv(OUTPUT_CSV, index=False)

print(f"Saved → {OUTPUT_CSV}")
print(f"Total rows : {len(df_all):,}")
print(f"\nClass distribution:")
for lbl, cnt in df_all["sentiment"].value_counts().items():
    pct = cnt / len(df_all) * 100
    print(f"     {lbl:<10}: {cnt:>6,}  ({pct:.1f}%)")

