import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_cosine_schedule_with_warmup)

# Config
DATA_CSV      = "data/merged_financial_data_v2.csv"
MODEL_DIR     = "models"
OUTPUT_DIR    = "outputs"
MODEL_NAME    = "ProsusAI/finbert"        
SAVE_PATH     = os.path.join(MODEL_DIR, "finbert_model")
MAX_LEN       = 128
BATCH_SIZE    = 16
EPOCHS        = 5
LR            = 2e-5
WARMUP_RATIO  = 0.1
LABEL_SMOOTH  = 0.1
GRAD_CLIP     = 1.0
PATIENCE      = 2
DEVICE        = torch.device("mps" if torch.backends.mps.is_available()
                              else "cuda" if torch.cuda.is_available()
                              else "cpu")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SAVE_PATH,  exist_ok=True)

LABEL_MAP   = {"positive": 0, "negative": 1, "neutral": 2} 
LABEL_NAMES = ["positive", "negative", "neutral"]
# Map back to our standard for reporting
STD_NAMES   = ["neutral", "positive", "negative"]

print(f"Device: {DEVICE}")

# Dataset
class FinSentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }

#  Load Data 
print("Loading dataset …")
df = pd.read_csv(DATA_CSV).dropna(subset=["sentiment", "text"])
df = df[df["sentiment"].isin(LABEL_MAP)]
df["label"] = df["sentiment"].map(LABEL_MAP)

X = df["text"].astype(str).tolist()
y = df["label"].values

print(f"Dataset size : {len(df):,}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
)
print(f"Train/Val/Test : {len(X_train)}/{len(X_val)}/{len(X_test)}")

# Tokenizer & Model
print(f"\nLoading {MODEL_NAME} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=3,
    hidden_dropout_prob=0.3,
    attention_probs_dropout_prob=0.1,
    ignore_mismatched_sizes=True
).to(DEVICE)

# DataLoaders 
train_ds = FinSentDataset(X_train, y_train, tokenizer, MAX_LEN)
val_ds   = FinSentDataset(X_val,   y_val,   tokenizer, MAX_LEN)
test_ds  = FinSentDataset(X_test,  y_test,  tokenizer, MAX_LEN)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Optimiser & Scheduler 
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps   = len(train_dl) * EPOCHS
warmup_steps  = int(WARMUP_RATIO * total_steps)
scheduler     = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
)
# Compute class weights to address dataset imbalance
# This keeps minority sentiment classes from being ignored during fine-tuning.
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
print(f"Computed FinBERT class weights: {class_weights}")

criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=LABEL_SMOOTH)

# Training Loop 
def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad if train else torch.no_grad

    with (torch.enable_grad() if train else torch.no_grad()):
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbls = batch["label"].to(DEVICE)

            logits = model(input_ids=ids, attention_mask=mask).logits
            loss   = criterion(logits, lbls)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                scheduler.step()

            total_loss += loss.item() * len(lbls)
            correct    += (logits.argmax(dim=-1) == lbls).sum().item()
            total      += len(lbls)

    return total_loss / total, correct / total

hist = {k: [] for k in ["train_loss","val_loss","train_acc","val_acc"]}
best_val_loss = float("inf")
patience_cnt  = 0

print(f"\nFine-tuning FinBERT (max {EPOCHS} epochs) …\n")
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)
    va_loss, va_acc = run_epoch(val_dl,   train=False)

    for k, v in zip(["train_loss","val_loss","train_acc","val_acc"],
                    [tr_loss, va_loss, tr_acc, va_acc]):
        hist[k].append(v)

    print(f"Epoch {epoch}/{EPOCHS}  |  "
          f"Train Loss {tr_loss:.4f}  Acc {tr_acc*100:.2f}%  |  "
          f"Val Loss {va_loss:.4f}  Acc {va_acc*100:.2f}%")

    if va_loss < best_val_loss:
        best_val_loss = va_loss
        patience_cnt  = 0
        model.save_pretrained(SAVE_PATH)
        tokenizer.save_pretrained(SAVE_PATH)
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

# Test Evaluation 
model = AutoModelForSequenceClassification.from_pretrained(SAVE_PATH).to(DEVICE)
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in test_dl:
        ids   = batch["input_ids"].to(DEVICE)
        mask  = batch["attention_mask"].to(DEVICE)
        lbls  = batch["label"].cpu().numpy()
        logits = model(input_ids=ids, attention_mask=mask).logits
        preds  = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds); all_labels.extend(lbls)

from sklearn.metrics import accuracy_score
acc = accuracy_score(all_labels, all_preds)
print(f"\nFinBERT Test Accuracy : {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=LABEL_NAMES))

# Plots 
ep = range(1, len(hist["train_loss"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("FinBERT — Training Analysis", fontsize=15, fontweight="bold")

axes[0].plot(ep, hist["train_loss"], "o-", label="Train Loss",  color="steelblue")
axes[0].plot(ep, hist["val_loss"],   "o-", label="Val Loss",    color="darkorange")
axes[0].set_title("Loss Curves"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(ep, [v*100 for v in hist["train_acc"]], "o-", label="Train Acc",  color="steelblue")
axes[1].plot(ep, [v*100 for v in hist["val_acc"]],   "o-", label="Val Acc",    color="darkorange")
axes[1].set_title("Accuracy Curves"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

cm   = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
disp.plot(ax=axes[2], colorbar=False, cmap="Blues")
axes[2].set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/finbert_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# Save Metrics
metrics = {
    "test_accuracy": float(acc),
    "train_loss_history": [float(v) for v in hist["train_loss"]],
    "val_loss_history":   [float(v) for v in hist["val_loss"]],
    "train_acc_history":  [float(v) for v in hist["train_acc"]],
    "val_acc_history":    [float(v) for v in hist["val_acc"]],
    "epochs_trained":     len(hist["train_loss"]),
}
with open(f"{MODEL_DIR}/finbert_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nFinBERT model saved → {SAVE_PATH}")
print(f"Metrics saved → {MODEL_DIR}/finbert_metrics.json")

# Export Test Predictions CSV
pred_df = pd.DataFrame({
    "headline":            X_test,
    "predicted_sentiment": [LABEL_NAMES[p] for p in all_preds],
})
pred_df.to_csv(f"{OUTPUT_DIR}/predictions_bert.csv", index=False)
print(f"Predictions CSV → {OUTPUT_DIR}/predictions_bert.csv  ({len(pred_df)} rows)")

