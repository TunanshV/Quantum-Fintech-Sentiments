import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.text import Tokenizer
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM,
                                     Dense, Dropout, GlobalMaxPooling1D,
                                     SpatialDropout1D, LayerNormalization)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Config 
DATA_CSV   = "data/merged_financial_data_v2.csv"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

VOCAB_SIZE  = 5000
MAXLEN      = 120
EMBED_DIM   = 64
EPOCHS      = 20      
BATCH_SIZE  = 64
LABEL_MAP   = {"neutral": 0, "positive": 1, "negative": 2}
LABEL_NAMES = ["neutral", "positive", "negative"]

# Load Data 
print("Loading dataset …")
df = pd.read_csv(DATA_CSV)
df = df.dropna(subset=["sentiment", "text"])
df = df[df["sentiment"].isin(LABEL_MAP)]
df["label"] = df["sentiment"].map(LABEL_MAP)

X = df["text"].astype(str).tolist()
y = np.array(df["label"].values, dtype="int32")

print(f"Dataset size : {len(df):,}")
print(f"Class counts : {dict(df['sentiment'].value_counts())}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
)
print(f"Train/Val/Test : {len(X_train)}/{len(X_val)}/{len(X_test)}")

# Tokenisation & Padding 
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

def encode(texts):
    return pad_sequences(tokenizer.texts_to_sequences(texts), maxlen=MAXLEN, padding="post")

X_train_pad = encode(X_train)
X_val_pad   = encode(X_val)
X_test_pad  = encode(X_test)

# Model — Bidirectional LSTM 
def build_bilstm(vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, maxlen=MAXLEN):
    inp = Input(shape=(maxlen,))
    x   = Embedding(vocab_size, embed_dim, mask_zero=True)(inp)
    x   = SpatialDropout1D(0.3)(x)

    # Single BiLSTM layer
    # The recurrent layer captures local ordering that bag-of-words features miss.
    x = Bidirectional(LSTM(64, return_sequences=True,
                           dropout=0.3, recurrent_dropout=0.2))(x)
    x = LayerNormalization()(x)

    # Global max pooling instead of last hidden state
    x = GlobalMaxPooling1D()(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.4)(x)
    out = Dense(3, activation="softmax")(x)

    return Model(inp, out)

model = build_bilstm()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# Callbacks
callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint(f"{MODEL_DIR}/lstm_best.keras", monitor="val_loss",
                    save_best_only=True, verbose=0),
]

# Train 
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
print(f"Computed class weights: {class_weight_dict}")

print(f"\nTraining BiLSTM (max {EPOCHS} epochs, early stopping on val_loss) …")
history = model.fit(
    X_train_pad, y_train,
    validation_data=(X_val_pad, y_val),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    callbacks=callbacks, verbose=1,
    class_weight=class_weight_dict
)

# Evaluate 
print("\nEvaluating on test set …")
loss, acc = model.evaluate(X_test_pad, y_test, verbose=0)
y_pred = np.argmax(model.predict(X_test_pad, verbose=0), axis=1)
print(f"\nBiLSTM Test Accuracy : {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

# Plots
hist = history.history
epochs_ran = range(1, len(hist["loss"]) + 1)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("BiLSTM — Training Analysis", fontsize=15, fontweight="bold")

# (A) Loss curves
ax = axes[0]
ax.plot(epochs_ran, hist["loss"],     "o-", label="Train Loss",  color="steelblue")
ax.plot(epochs_ran, hist["val_loss"], "o-", label="Val Loss",    color="darkorange")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title("Training & Validation Loss")
ax.legend(); ax.grid(True, alpha=0.3)

# (B) Accuracy curves
ax = axes[1]
ax.plot(epochs_ran, [v*100 for v in hist["accuracy"]],     "o-", label="Train Acc",  color="steelblue")
ax.plot(epochs_ran, [v*100 for v in hist["val_accuracy"]], "o-", label="Val Acc",    color="darkorange")
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Training & Validation Accuracy")
ax.legend(); ax.grid(True, alpha=0.3)

# (C) Confusion Matrix
ax = axes[2]
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/lstm_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Plot saved → {OUTPUT_DIR}/lstm_analysis.png")

# Save
model.save(f"{MODEL_DIR}/lstm_model.keras")

with open(f"{MODEL_DIR}/lstm_tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

metrics = {
    "test_accuracy": float(acc),
    "test_loss":     float(loss),
    "train_loss_history": [float(v) for v in hist["loss"]],
    "val_loss_history":   [float(v) for v in hist["val_loss"]],
    "train_acc_history":  [float(v) for v in hist["accuracy"]],
    "val_acc_history":    [float(v) for v in hist["val_accuracy"]],
    "epochs_trained":     len(hist["loss"]),
}
with open(f"{MODEL_DIR}/lstm_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nModel saved → {MODEL_DIR}/lstm_model.keras")
print(f"Tokenizer saved → {MODEL_DIR}/lstm_tokenizer.pkl")
print(f"Metrics saved → {MODEL_DIR}/lstm_metrics.json")

# Export Test Predictions CSV 
pred_df = pd.DataFrame({
    "headline":            X_test,
    "predicted_sentiment": [LABEL_NAMES[p] for p in y_pred],
})
pred_df.to_csv(f"{OUTPUT_DIR}/predictions_lstm.csv", index=False)
print(f"Predictions CSV  → {OUTPUT_DIR}/predictions_lstm.csv  ({len(pred_df)} rows)")

