import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, accuracy_score)
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pennylane as qml
from transformers import AutoTokenizer, AutoModel

# Config 
DATA_CSV    = "data/merged_financial_data_v2.csv"
MODEL_DIR   = "models"
OUTPUT_DIR  = "outputs"
FINBERT_DIR = os.path.join(MODEL_DIR, "finbert_model")   

N_QUBITS    = 8
N_LAYERS    = 2    
EMBED_BATCH = 64   
TRAIN_BATCH = 32
EPOCHS      = 40
LR          = 0.01
PATIENCE    = 8
DEVICE      = torch.device("mps" if torch.backends.mps.is_available()
                            else "cuda" if torch.cuda.is_available()
                            else "cpu")

LABEL_MAP   = {"positive": 0, "negative": 1, "neutral": 2}
LABEL_NAMES = ["positive", "negative", "neutral"]

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Device      : {DEVICE}")
print(f"N_QUBITS    : {N_QUBITS}")
print(f"N_LAYERS    : {N_LAYERS}  (data re-uploading repetitions)")

# Load Data 
print("\nLoading dataset …")
df = pd.read_csv(DATA_CSV).dropna(subset=["sentiment", "text"])
df = df[df["sentiment"].isin(LABEL_MAP)]
df["label"] = df["sentiment"].map(LABEL_MAP)
texts  = df["text"].astype(str).tolist()
labels = df["label"].values

# FinBERT Embeddings
print("\nExtracting FinBERT embeddings (frozen) …")
bert_path = FINBERT_DIR if os.path.isdir(FINBERT_DIR) else "ProsusAI/finbert"
print(f"Using FinBERT from: {bert_path}")

cache_path = os.path.join(MODEL_DIR, "finbert_embeddings.npy")
if os.path.exists(cache_path):
    print(f"Loading cached FinBERT embeddings from {cache_path} …")
    X_emb = np.load(cache_path)
else:
    bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
    bert_model     = AutoModel.from_pretrained(bert_path).to(DEVICE)
    bert_model.eval()

    def get_embeddings(texts_list, batch_size=EMBED_BATCH):
        all_embs = []
        for i in range(0, len(texts_list), batch_size):
            batch = texts_list[i:i+batch_size]
            enc   = bert_tokenizer(batch, truncation=True, padding=True,
                                   max_length=128, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = bert_model(**enc)
            cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
            all_embs.append(cls_emb)
            if (i // batch_size) % 10 == 0:
                print(f"  Embedded {min(i+batch_size, len(texts_list))}/{len(texts_list)}")
        return np.vstack(all_embs)

    X_emb = get_embeddings(texts)
    np.save(cache_path, X_emb)
    print(f"Saved extracted embeddings to cache → {cache_path}")
    
    del bert_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# PCA Reduction to N_QUBITS dimensions
print(f"\nPCA: 768 → {N_QUBITS} dimensions …")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_emb)

pca = PCA(n_components=N_QUBITS, random_state=42)
X_pca = pca.fit_transform(X_scaled)
explained = pca.explained_variance_ratio_.sum() * 100
print(f"Explained variance retained: {explained:.1f}%")

# Normalise to [-1, 1] for angle encoding
# The circuit expects bounded inputs so the RY rotations stay numerically stable.
pca_max = np.abs(X_pca).max(axis=0)   # shape (N_QUBITS,) — saved to metrics JSON
X_norm  = np.clip(X_pca / (pca_max + 1e-8), -1, 1)

# Train / Val / Test Split 
# Split X_norm AND raw texts with identical random_state so indices align
texts_arr = np.array(texts)
X_tr, X_te, y_tr, y_te, texts_tr, texts_te = train_test_split(
    X_norm, labels, texts_arr, test_size=0.2, random_state=42, stratify=labels
)
X_tr, X_va, y_tr, y_va, texts_tr, texts_va = train_test_split(
    X_tr, y_tr, texts_tr, test_size=0.1, random_state=42, stratify=y_tr
)
print(f"Train/Val/Test : {len(X_tr)}/{len(X_va)}/{len(X_te)}")

def make_loader(X, y, batch_size, shuffle=True):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_dl = make_loader(X_tr, y_tr, TRAIN_BATCH)
val_dl   = make_loader(X_va, y_va, TRAIN_BATCH, shuffle=False)
test_dl  = make_loader(X_te, y_te, TRAIN_BATCH, shuffle=False)

# Quantum Circuit (PennyLane)
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def vqc_circuit(x, weights):
    """
    Data Re-uploading VQC:
      For each layer:
        1. Angle encode each qubit with input data (RY gate)
        2. Apply trainable RY + RZ rotations
        3. Ring entanglement with CNOT gates
    Returns: expectation values of PauliZ on all qubits (local observables → BP-safe)
    """
    for layer in range(N_LAYERS):
        # Angle Encoding 
        for i in range(N_QUBITS):
            qml.RY(x[i] * np.pi, wires=i)

        # Hardware-Efficient Ansatz
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)

        # Ring Entanglement
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
        qml.CNOT(wires=[N_QUBITS - 1, 0])

    # Local observables (per-qubit PauliZ)
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# Hybrid Model
class HybridVQC(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_LAYERS, n_classes=3):
        super().__init__()
        self.weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 2) * 0.01
        )
        self.post_qnn = nn.Sequential(
            nn.Linear(n_qubits, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        # Run VQC on each sample in the batch
        q_out = torch.stack([
            torch.stack(vqc_circuit(x[i], self.weights))
            for i in range(x.shape[0])
        ])
        return self.post_qnn(q_out.to(torch.float32))

model = HybridVQC().to("cpu")  # VQC runs on CPU (quantum simulator)
print(f"\nHybridVQC parameters : {sum(p.numel() for p in model.parameters()):,}")

# Print circuit diagram
print("\n── Quantum Circuit ──")
print(qml.draw(vqc_circuit)(
    torch.zeros(N_QUBITS),
    torch.zeros(N_LAYERS, N_QUBITS, 2)
))

# Training
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_tr)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
print(f"Computed VQC class weights: {class_weights}")

criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-4
)

hist = {k: [] for k in ["train_loss","val_loss","train_acc","val_acc"]}
best_val_loss = float("inf")
patience_cnt  = 0
best_state    = None

print(f"\nTraining Hybrid VQC (max {EPOCHS} epochs) …\n")

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad if train else torch.no_grad
    with (torch.enable_grad() if train else torch.no_grad()):
        for X_batch, y_batch in loader:
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * len(y_batch)
            correct    += (logits.argmax(1) == y_batch).sum().item()
            total      += len(y_batch)
    return total_loss / total, correct / total

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)
    va_loss, va_acc = run_epoch(val_dl,   train=False)
    scheduler.step()

    for k, v in zip(["train_loss","val_loss","train_acc","val_acc"],
                    [tr_loss, va_loss, tr_acc, va_acc]):
        hist[k].append(v)

    print(f"Epoch {epoch:>2}/{EPOCHS}  |  "
          f"Loss {tr_loss:.4f}/{va_loss:.4f}  |  "
          f"Acc {tr_acc*100:.1f}%/{va_acc*100:.1f}%")

    if va_loss < best_val_loss:
        best_val_loss = va_loss
        patience_cnt  = 0
        best_state    = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        patience_cnt += 1
        if patience_cnt >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

# Evaluate 
model.load_state_dict(best_state)
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for X_batch, y_batch in test_dl:
        preds = model(X_batch).argmax(1).numpy()
        all_preds.extend(preds); all_labels.extend(y_batch.numpy())

acc = accuracy_score(all_labels, all_preds)
print(f"\nHybrid VQC Test Accuracy : {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=LABEL_NAMES))

# Plots
ep = range(1, len(hist["train_loss"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Hybrid VQC — Training Analysis", fontsize=15, fontweight="bold")

axes[0].plot(ep, hist["train_loss"], "-", label="Train Loss",  color="steelblue")
axes[0].plot(ep, hist["val_loss"],   "-", label="Val Loss",    color="darkorange")
axes[0].set_title("Loss Curves"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(ep, [v*100 for v in hist["train_acc"]], "-", label="Train Acc",  color="steelblue")
axes[1].plot(ep, [v*100 for v in hist["val_acc"]],   "-", label="Val Acc",    color="darkorange")
axes[1].set_title("Accuracy Curves"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

# PCA explained variance
axes[2].bar(range(1, N_QUBITS+1), pca.explained_variance_ratio_ * 100,
            color="mediumpurple", edgecolor="white")
axes[2].set_title(f"PCA — Explained Variance per Component\n(Total: {explained:.1f}%)")
axes[2].set_xlabel("Principal Component"); axes[2].set_ylabel("Explained Variance (%)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/hybrid_vqc_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# Save 
torch.save(best_state,      f"{MODEL_DIR}/hybrid_vqc_model.pt")
pickle.dump(pca,    open(f"{MODEL_DIR}/hybrid_vqc_pca.pkl",    "wb"))
pickle.dump(scaler, open(f"{MODEL_DIR}/hybrid_vqc_scaler.pkl", "wb"))

metrics = {
    "test_accuracy": float(acc),
    "n_qubits": N_QUBITS, "n_layers": N_LAYERS,
    "explained_variance_pct": float(explained),
    "pca_max": pca_max.tolist(),
    "train_loss_history": [float(v) for v in hist["train_loss"]],
    "val_loss_history":   [float(v) for v in hist["val_loss"]],
    "train_acc_history":  [float(v) for v in hist["train_acc"]],
    "val_acc_history":    [float(v) for v in hist["val_acc"]],
    "epochs_trained": len(hist["train_loss"]),
}
with open(f"{MODEL_DIR}/hybrid_vqc_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Export Test Predictions CSV 
INT_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}   # {0:"positive", 1:"negative", 2:"neutral"}
pred_df = pd.DataFrame({
    "headline":           texts_te,
    "predicted_sentiment": [INT_TO_LABEL[p] for p in all_preds],
})
pred_df.to_csv(f"{OUTPUT_DIR}/predictions_hybrid_vqc.csv", index=False)

print(f"\n VQC model saved  → {MODEL_DIR}/hybrid_vqc_model.pt")
print(f" PCA saved        → {MODEL_DIR}/hybrid_vqc_pca.pkl")
print(f" Scaler saved     → {MODEL_DIR}/hybrid_vqc_scaler.pkl")
print(f" Metrics saved    → {MODEL_DIR}/hybrid_vqc_metrics.json  (includes pca_max)")
print(f" Predictions CSV  → {OUTPUT_DIR}/predictions_hybrid_vqc.csv  ({len(pred_df)} rows)")

