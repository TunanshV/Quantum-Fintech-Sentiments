import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Config 
DATA_CSV   = "data/merged_financial_data_v2.csv"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_MAP  = {"neutral": 0, "positive": 1, "negative": 2}
LABEL_NAMES = ["neutral", "positive", "negative"]

# Load Data 
print("Loading dataset …")
df = pd.read_csv(DATA_CSV)
df = df.dropna(subset=["sentiment", "text"])
df = df[df["sentiment"].isin(LABEL_MAP)]
df["label"] = df["sentiment"].map(LABEL_MAP)

X = df["text"].astype(str).tolist()
y = df["label"].values

print(f"Dataset size : {len(df):,} samples")
print(f"Class counts : {dict(df['sentiment'].value_counts())}")

# Train / Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF Vectorisation 
# Use unigrams and bigrams so the linear model can pick up short market phrases.
vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2),
                             sublinear_tf=True, min_df=2)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# Train Logistic Regression 
print("\nTraining Logistic Regression …")
model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                           multi_class="multinomial", class_weight="balanced", n_jobs=-1)
model.fit(X_train_vec, y_train)

# Evaluate 
y_pred = model.predict(X_test_vec)
acc    = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy : {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

# Export Test Predictions CSV 
INT_TO_LABEL = {0: "neutral", 1: "positive", 2: "negative"}
pred_df = pd.DataFrame({
    "headline":            X_test,
    "predicted_sentiment": [INT_TO_LABEL[p] for p in y_pred],
})
pred_df.to_csv(f"{OUTPUT_DIR}/predictions_logistic_regression.csv", index=False)
print(f"Predictions CSV saved → {OUTPUT_DIR}/predictions_logistic_regression.csv  ({len(pred_df)} rows)")

# 5-Fold Cross-Validation
print("Running 5-Fold Stratified Cross-Validation …")
cv_scores = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    X_tr = vectorizer.transform([X[i] for i in tr_idx])
    X_va = vectorizer.transform([X[i] for i in va_idx])
    m    = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                              multi_class="multinomial", class_weight="balanced", n_jobs=-1)
    m.fit(X_tr, y[tr_idx])
    sc = accuracy_score(y[va_idx], m.predict(X_va))
    cv_scores.append(sc)
    print(f"  Fold {fold}: {sc*100:.2f}%")
print(f"  CV Mean: {np.mean(cv_scores)*100:.2f}%  ±  {np.std(cv_scores)*100:.2f}%")

#  Learning Curve 
print("\nComputing learning curve …")
train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                       multi_class="multinomial", class_weight="balanced", n_jobs=-1),
    X_train_vec, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="accuracy", n_jobs=-1
)

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Logistic Regression — Performance Analysis", fontsize=15, fontweight="bold")

# (A) Learning Curve
ax = axes[0]
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train Accuracy", color="steelblue")
ax.fill_between(train_sizes,
                train_scores.mean(1) - train_scores.std(1),
                train_scores.mean(1) + train_scores.std(1), alpha=0.15, color="steelblue")
ax.plot(train_sizes, val_scores.mean(axis=1),   "o-", label="CV Val Accuracy", color="darkorange")
ax.fill_between(train_sizes,
                val_scores.mean(1) - val_scores.std(1),
                val_scores.mean(1) + val_scores.std(1), alpha=0.15, color="darkorange")
ax.set_xlabel("Training Set Size")
ax.set_ylabel("Accuracy")
ax.set_title("Learning Curve")
ax.legend()
ax.grid(True, alpha=0.3)

# (B) Cross-Validation Scores
ax = axes[1]
ax.bar(range(1, 6), [s*100 for s in cv_scores], color="steelblue", edgecolor="white")
ax.axhline(np.mean(cv_scores)*100, color="red", linestyle="--", label=f"Mean {np.mean(cv_scores)*100:.2f}%")
ax.set_xlabel("Fold")
ax.set_ylabel("Accuracy (%)")
ax.set_title("5-Fold Cross-Validation")
ax.set_ylim(60, 100)
ax.legend()
ax.grid(True, alpha=0.3)

# (C) Confusion Matrix
ax = axes[2]
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/logistic_regression_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Plot saved → {OUTPUT_DIR}/logistic_regression_analysis.png")

# Save Model & Vectorizer
with open(f"{MODEL_DIR}/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(f"{MODEL_DIR}/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

import json
metrics = {
    "test_accuracy": float(acc),
    "cv_mean": float(np.mean(cv_scores)),
    "cv_std":  float(np.std(cv_scores)),
    "cv_scores": [float(s) for s in cv_scores],
}
with open(f"{MODEL_DIR}/lr_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nModel & vectorizer saved → {MODEL_DIR}/")
print(f"Metrics saved            → {MODEL_DIR}/lr_metrics.json")

# Export Test Predictions CSV
pred_df = pd.DataFrame({
    "headline":            X_test,
    "predicted_sentiment": [LABEL_NAMES[p] for p in y_pred],
})
pred_df.to_csv(f"{OUTPUT_DIR}/predictions_logistic_regression.csv", index=False)
print(f" Predictions CSV         → {OUTPUT_DIR}/predictions_logistic_regression.csv  ({len(pred_df)} rows)")
