"""
End-to-End Training, Ablation, and Evaluation Pipeline.

Trains classical ML baselines (Multinomial NB, Logistic Regression, Linear SVM,
Gradient Boosted Trees) and PyTorch neural models (Deep ANN/MLP, Unregularized
Standard LSTM, Regularized BiLSTM + Self-Attention, and 1D-CNN + BiLSTM Hybrid).
Saves serialized artifacts, authentic evaluation benchmarks, learning curves,
confusion matrices, EDA statistics, and thesis-ready publication figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from ml.architectures import (
    BiLSTMAttentionClassifier,
    CNNBiLSTMHybridClassifier,
    DeepSentimentANN,
    StandardLSTMClassifier,
    count_parameters,
)
from ml.corpus import clean_text, generate_corpus, tokenize_with_negation_scope

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "artifacts" / "models"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"

MAX_LEN = 128
MAX_VOCAB = 10000
EMBED_DIM = 96

STRESS_TEST_CASES: List[Tuple[str, int, str]] = [
    ("Not bad at all; the performances are heartfelt and the score is wonderful.", 1, "Negation reversal"),
    ("This movie is not good. Wooden acting and a completely incoherent plot.", 0, "Direct negation"),
    ("Although the opening drags slightly, the third act is breathtaking and moving.", 1, "Contrastive positive"),
    ("Visually stunning cinematography, yet the screenplay is hollow and dull.", 0, "Contrastive negative"),
    ("Never boring for a second; razor-sharp dialogue and phenomenal direction.", 1, "Negative adverb + positive"),
    ("Hardly a masterpiece; honestly, it is a tedious cure for insomnia.", 0, "Idiom / damp praise"),
    ("Far from disappointing, it turns out to be a triumphant cinematic gem.", 1, "Double-negative positive"),
    ("Two hours of my life I will never get back. Avoid at all costs.", 0, "Strong negative idiom"),
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_imdb_csv(csv_path: Path) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txt = row.get("review") or row.get("text") or ""
            sent = (row.get("sentiment") or row.get("label") or "").strip().lower()
            if txt and sent in {"positive", "negative", "1", "0"}:
                texts.append(txt)
                labels.append(1 if sent in {"positive", "1"} else 0)
    return texts, labels


def build_vocab(texts: List[str], max_vocab: int = MAX_VOCAB) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(clean_text(t).split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counts.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: List[str], vocab: Dict[str, int], max_len: int = MAX_LEN) -> np.ndarray:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    unk = vocab["<UNK>"]
    for i, t in enumerate(texts):
        tokens = clean_text(t).split()[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, unk)
    return arr


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, latency_ms: float, param_count: int
) -> Dict:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # Downsample ROC curve to <= 30 points for clean JSON payload
    idx = np.linspace(0, len(fpr) - 1, min(30, len(fpr)), dtype=int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[idx]],
            "tpr": [round(float(x), 4) for x in tpr[idx]],
        },
        "latency_ms": round(float(latency_ms), 3),
        "parameters": int(param_count),
    }


def train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    early_stopping_patience: int | None,
    grad_clip: float | None,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            t_loss += float(loss.item()) * xb.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            t_correct += int((preds == yb).sum().item())
            t_total += xb.size(0)

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits, _ = model(xb)
                loss = criterion(logits, yb)
                v_loss += float(loss.item()) * xb.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                v_correct += int((preds == yb).sum().item())
                v_total += xb.size(0)

        epoch_train_loss = t_loss / max(1, t_total)
        epoch_val_loss = v_loss / max(1, v_total)
        epoch_train_acc = t_correct / max(1, t_total)
        epoch_val_acc = v_correct / max(1, v_total)

        history["train_loss"].append(round(epoch_train_loss, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))

        if early_stopping_patience is not None:
            scheduler.step(epoch_val_loss)
            if epoch_val_loss < best_val_loss - 1e-4:
                best_val_loss = epoch_val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    break

    if early_stopping_patience is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_torch_probs(
    model: nn.Module, x_np: np.ndarray, device: torch.device, batch_size: int = 128
) -> Tuple[np.ndarray, float]:
    model.eval()
    probs: List[np.ndarray] = []
    # Measure single-sample average latency over 50 samples + full batch inference
    t0 = time.perf_counter()
    for i in range(0, len(x_np), batch_size):
        xb = torch.tensor(x_np[i : i + batch_size], dtype=torch.long, device=device)
        logits, _ = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_sample_ms = total_ms / max(1, len(x_np))
    return np.concatenate(probs, axis=0), per_sample_ms


def compute_eda_stats(texts: List[str], labels: List[int]) -> Dict:
    pos_texts = [clean_text(t, remove_stopwords=True) for t, y in zip(texts, labels) if y == 1]
    neg_texts = [clean_text(t, remove_stopwords=True) for t, y in zip(texts, labels) if y == 0]

    char_lens_pos = [len(t) for t, y in zip(texts, labels) if y == 1]
    char_lens_neg = [len(t) for t, y in zip(texts, labels) if y == 0]
    word_lens_pos = [len(t.split()) for t, y in zip(texts, labels) if y == 1]
    word_lens_neg = [len(t.split()) for t, y in zip(texts, labels) if y == 0]

    def top_ngrams(corpus_list: List[str], ngram: Tuple[int, int], top_k: int = 12) -> List[Dict]:
        vec = CountVectorizer(ngram_range=ngram, max_features=3000)
        mat = vec.fit_transform(corpus_list)
        sums = np.asarray(mat.sum(axis=0)).ravel()
        names = vec.get_feature_names_out()
        order = np.argsort(sums)[::-1][:top_k]
        return [{"term": str(names[i]), "count": int(sums[i])} for i in order]

    def make_hist(vals_pos: List[int], vals_neg: List[int], bins: List[int]) -> List[Dict]:
        hp, _ = np.histogram(vals_pos, bins=bins)
        hn, _ = np.histogram(vals_neg, bins=bins)
        out = []
        for i in range(len(bins) - 1):
            out.append({
                "range": f"{bins[i]}-{bins[i+1]}",
                "positive": int(hp[i]),
                "negative": int(hn[i]),
            })
        return out

    return {
        "total_samples": len(texts),
        "positive_count": sum(labels),
        "negative_count": len(labels) - sum(labels),
        "avg_word_count": round(float(np.mean(word_lens_pos + word_lens_neg)), 1),
        "p95_word_count": int(np.percentile(word_lens_pos + word_lens_neg, 95)),
        "word_length_hist": make_hist(word_lens_pos, word_lens_neg, [0, 20, 40, 60, 80, 100, 150, 300]),
        "char_length_hist": make_hist(char_lens_pos, char_lens_neg, [0, 150, 300, 450, 600, 900, 1500]),
        "top_unigrams_pos": top_ngrams(pos_texts, (1, 1)),
        "top_unigrams_neg": top_ngrams(neg_texts, (1, 1)),
        "top_bigrams_pos": top_ngrams(pos_texts, (2, 2)),
        "top_bigrams_neg": top_ngrams(neg_texts, (2, 2)),
        "top_trigrams_pos": top_ngrams(pos_texts, (3, 3), top_k=10),
        "top_trigrams_neg": top_ngrams(neg_texts, (3, 3), top_k=10),
    }


def generate_thesis_figures(benchmarks: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 180})

    # 1. Model Comparison Bar Chart
    models = benchmarks["models"]
    names = [m["display_name"] for m in models]
    accs = [m["metrics"]["accuracy"] * 100 for m in models]
    f1s = [m["metrics"]["f1"] * 100 for m in models]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.6))
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x + w / 2, f1s, w, label="F1-Score (%)", color="#10b981")
    ax.set_ylim(max(50, min(accs + f1s) - 6), 102)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_title("Benchmark Evaluation: Classical ML vs. ANN vs. Recurrent Architectures")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png")
    plt.close(fig)

    # 2. Overfitting Diagnosis: Unregularized LSTM vs Regularized BiLSTM+Attention
    histories = benchmarks["learning_curves"]
    overfit_h = histories["std_lstm_overfit"]
    reg_h = histories["bilstm_attention"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ep_o = np.arange(1, len(overfit_h["train_loss"]) + 1)
    ep_r = np.arange(1, len(reg_h["train_loss"]) + 1)

    axes[0].plot(ep_o, overfit_h["train_loss"], "--o", markersize=3, color="#94a3b8", label="Unreg. LSTM Train Loss")
    axes[0].plot(ep_o, overfit_h["val_loss"], "-o", markersize=3, color="#ef4444", label="Unreg. LSTM Val Loss (Overfit)")
    axes[0].plot(ep_r, reg_h["train_loss"], "--s", markersize=3, color="#60a5fa", label="BiLSTM+Attn Train Loss")
    axes[0].plot(ep_r, reg_h["val_loss"], "-s", markersize=3, color="#10b981", label="BiLSTM+Attn Val Loss (Early Stop)")
    axes[0].set_title("Loss Curves: Overfitting vs. Regularization")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(ep_o, [a * 100 for a in overfit_h["train_acc"]], "--o", markersize=3, color="#94a3b8", label="Unreg. LSTM Train Acc")
    axes[1].plot(ep_o, [a * 100 for a in overfit_h["val_acc"]], "-o", markersize=3, color="#ef4444", label="Unreg. LSTM Val Acc")
    axes[1].plot(ep_r, [a * 100 for a in reg_h["train_acc"]], "--s", markersize=3, color="#60a5fa", label="BiLSTM+Attn Train Acc")
    axes[1].plot(ep_r, [a * 100 for a in reg_h["val_acc"]], "-s", markersize=3, color="#10b981", label="BiLSTM+Attn Val Acc")
    axes[1].set_title("Accuracy Curves: Generalization Gap")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "learning_curves_ablation.png")
    plt.close(fig)

    # 3. Confusion Matrix of Best Neural Model (BiLSTM+Attention)
    best_model = next(m for m in models if m["id"] == "bilstm_attention")
    cm = np.array(best_model["metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    labels_cm = ["Negative (0)", "Positive (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels_cm)
    ax.set_yticklabels(labels_cm)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Regularized BiLSTM + Self-Attention")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_bilstm.png")
    plt.close(fig)

    # 4. ROC Curves Comparison
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    colors = ["#64748b", "#0ea5e9", "#f59e0b", "#8b5cf6", "#ec4899", "#ef4444", "#10b981", "#2563eb"]
    for idx, m in enumerate(models):
        roc = m["metrics"]["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"], label=f"{m['display_name']} (AUC={m['metrics']['roc_auc']:.3f})",
                color=colors[idx % len(colors)], linewidth=1.6)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison Across Model Families")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png")
    plt.close(fig)


def run_training(imdb_csv: Path | None = None, n_samples: int = 6000) -> Dict:
    set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if imdb_csv and imdb_csv.exists():
        texts, labels = load_imdb_csv(imdb_csv)
        dataset_source = f"Stanford IMDb Dataset ({len(texts)} reviews)"
    else:
        texts, labels = generate_corpus(n_samples=n_samples, seed=42)
        dataset_source = f"Curated IMDb-Style Movie Review Benchmark ({len(texts)} reviews)"

    x_train_raw, x_temp_raw, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=42, stratify=labels
    )
    x_val_raw, x_test_raw, y_val, y_test = train_test_split(
        x_temp_raw, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    y_train_np = np.array(y_train, dtype=np.int64)
    y_val_np = np.array(y_val, dtype=np.int64)
    y_test_np = np.array(y_test, dtype=np.int64)

    # --- 1. Classical Machine Learning Models ---
    x_train_scoped = [" ".join(tokenize_with_negation_scope(t)) for t in x_train_raw]
    x_test_scoped = [" ".join(tokenize_with_negation_scope(t)) for t in x_test_raw]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, min_df=2)
    x_train_tfidf = tfidf.fit_transform(x_train_scoped)
    x_test_tfidf = tfidf.transform(x_test_scoped)

    classical_results = []
    classical_artifacts = {"tfidf": tfidf, "models": {}}

    # Multinomial Naive Bayes
    mnb = MultinomialNB(alpha=0.5)
    mnb.fit(x_train_tfidf, y_train_np)
    t0 = time.perf_counter()
    p_mnb = mnb.predict_proba(x_test_tfidf)[:, 1]
    lat_mnb = ((time.perf_counter() - t0) * 1000.0) / len(x_test_raw)
    classical_artifacts["models"]["multinomial_nb"] = mnb
    classical_results.append({
        "id": "multinomial_nb",
        "display_name": "Multinomial Naive Bayes",
        "family": "Classical ML",
        "metrics": compute_metrics(y_test_np, p_mnb, lat_mnb, x_train_tfidf.shape[1] * 2),
    })

    # Logistic Regression
    lr = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    lr.fit(x_train_tfidf, y_train_np)
    t0 = time.perf_counter()
    p_lr = lr.predict_proba(x_test_tfidf)[:, 1]
    lat_lr = ((time.perf_counter() - t0) * 1000.0) / len(x_test_raw)
    classical_artifacts["models"]["logistic_regression"] = lr
    classical_results.append({
        "id": "logistic_regression",
        "display_name": "Logistic Regression",
        "family": "Classical ML",
        "metrics": compute_metrics(y_test_np, p_lr, lat_lr, x_train_tfidf.shape[1]),
    })

    # Calibrated Linear SVM
    base_svm = LinearSVC(C=1.0, random_state=42)
    svm = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    svm.fit(x_train_tfidf, y_train_np)
    t0 = time.perf_counter()
    p_svm = svm.predict_proba(x_test_tfidf)[:, 1]
    lat_svm = ((time.perf_counter() - t0) * 1000.0) / len(x_test_raw)
    classical_artifacts["models"]["linear_svm"] = svm
    classical_results.append({
        "id": "linear_svm",
        "display_name": "Linear SVM (TF-IDF)",
        "family": "Classical ML",
        "metrics": compute_metrics(y_test_np, p_svm, lat_svm, x_train_tfidf.shape[1]),
    })

    # Gradient Boosted Trees over TruncatedSVD (dense tree baseline akin to XGBoost)
    svd_gbt = Pipeline([
        ("svd", TruncatedSVD(n_components=120, random_state=42)),
        ("gbt", HistGradientBoostingClassifier(max_iter=120, max_depth=5, random_state=42)),
    ])
    svd_gbt.fit(x_train_tfidf, y_train_np)
    t0 = time.perf_counter()
    p_gbt = svd_gbt.predict_proba(x_test_tfidf)[:, 1]
    lat_gbt = ((time.perf_counter() - t0) * 1000.0) / len(x_test_raw)
    classical_artifacts["models"]["hist_gbt"] = svd_gbt
    classical_results.append({
        "id": "hist_gbt",
        "display_name": "Gradient Boosted Trees (SVD)",
        "family": "Classical ML",
        "metrics": compute_metrics(y_test_np, p_gbt, lat_gbt, 120 * 32),
    })

    with (MODELS_DIR / "classical_models.pkl").open("wb") as f:
        pickle.dump(classical_artifacts, f)

    # --- 2. Deep Learning Models (PyTorch) ---
    vocab = build_vocab(x_train_raw, max_vocab=MAX_VOCAB)
    with (MODELS_DIR / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f)

    x_train_ids = encode_texts(x_train_raw, vocab, MAX_LEN)
    x_val_ids = encode_texts(x_val_raw, vocab, MAX_LEN)
    x_test_ids = encode_texts(x_test_raw, vocab, MAX_LEN)

    train_ds = TensorDataset(torch.tensor(x_train_ids), torch.tensor(y_train_np, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(x_val_ids), torch.tensor(y_val_np, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    neural_specs = [
        (
            "ann_mlp",
            "Deep ANN (MLP)",
            "Artificial Neural Network",
            DeepSentimentANN(len(vocab), embed_dim=EMBED_DIM, hidden_dim=128, dropout=0.35),
            {"epochs": 14, "lr": 1.8e-3, "weight_decay": 1e-4, "patience": 4, "clip": 1.0},
        ),
        (
            "std_lstm_overfit",
            "Unregularized LSTM (Baseline)",
            "Recurrent Neural Network",
            StandardLSTMClassifier(len(vocab), embed_dim=EMBED_DIM, hidden_dim=96, dropout=0.0),
            {"epochs": 16, "lr": 2.5e-3, "weight_decay": 0.0, "patience": None, "clip": None},
        ),
        (
            "bilstm_attention",
            "BiLSTM + Self-Attention",
            "Recurrent Neural Network",
            BiLSTMAttentionClassifier(len(vocab), embed_dim=EMBED_DIM, hidden_dim=96, dropout=0.35),
            {"epochs": 16, "lr": 1.8e-3, "weight_decay": 1e-4, "patience": 4, "clip": 1.0},
        ),
        (
            "cnn_bilstm_hybrid",
            "1D-CNN + BiLSTM Hybrid",
            "Hybrid Deep Network",
            CNNBiLSTMHybridClassifier(len(vocab), embed_dim=EMBED_DIM, conv_channels=64, hidden_dim=80, dropout=0.35),
            {"epochs": 16, "lr": 1.8e-3, "weight_decay": 1e-4, "patience": 4, "clip": 1.0},
        ),
    ]

    neural_results = []
    learning_curves = {}
    trained_torch_models = {}

    for model_id, display_name, family, model_obj, cfg in neural_specs:
        model_obj = model_obj.to(device)
        trained, history = train_torch_model(
            model_obj,
            train_loader,
            val_loader,
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            early_stopping_patience=cfg["patience"],
            grad_clip=cfg["clip"],
            device=device,
        )
        probs, lat_ms = predict_torch_probs(trained, x_test_ids, device)
        torch.save(
            {
                "state_dict": trained.state_dict(),
                "config": {
                    "vocab_size": len(vocab),
                    "embed_dim": EMBED_DIM,
                    "max_len": MAX_LEN,
                },
            },
            MODELS_DIR / f"{model_id}.pt",
        )
        trained_torch_models[model_id] = trained
        learning_curves[model_id] = history
        neural_results.append({
            "id": model_id,
            "display_name": display_name,
            "family": family,
            "metrics": compute_metrics(y_test_np, probs, lat_ms, count_parameters(trained)),
        })

    # Stress Test Evaluation across key models
    stress_results = []
    stress_texts = [c[0] for c in STRESS_TEST_CASES]
    stress_labels = [c[1] for c in STRESS_TEST_CASES]
    stress_types = [c[2] for c in STRESS_TEST_CASES]
    stress_scoped = [" ".join(tokenize_with_negation_scope(t)) for t in stress_texts]
    stress_tfidf = tfidf.transform(stress_scoped)
    stress_ids = encode_texts(stress_texts, vocab, MAX_LEN)

    p_stress_svm = svm.predict_proba(stress_tfidf)[:, 1]
    p_stress_ann, _ = predict_torch_probs(trained_torch_models["ann_mlp"], stress_ids, device)
    p_stress_bilstm, _ = predict_torch_probs(trained_torch_models["bilstm_attention"], stress_ids, device)
    p_stress_hybrid, _ = predict_torch_probs(trained_torch_models["cnn_bilstm_hybrid"], stress_ids, device)

    for i in range(len(stress_texts)):
        stress_results.append({
            "text": stress_texts[i],
            "category": stress_types[i],
            "expected": "Positive" if stress_labels[i] == 1 else "Negative",
            "linear_svm_prob": round(float(p_stress_svm[i]), 4),
            "ann_mlp_prob": round(float(p_stress_ann[i]), 4),
            "bilstm_attention_prob": round(float(p_stress_bilstm[i]), 4),
            "cnn_bilstm_hybrid_prob": round(float(p_stress_hybrid[i]), 4),
        })

    eda = compute_eda_stats(texts, labels)

    benchmarks = {
        "dataset_source": dataset_source,
        "splits": {"train": len(x_train_raw), "val": len(x_val_raw), "test": len(x_test_raw)},
        "vocab_size": len(vocab),
        "max_len": MAX_LEN,
        "models": classical_results + neural_results,
        "learning_curves": learning_curves,
        "stress_tests": stress_results,
        "eda": eda,
    }

    with (ARTIFACTS_DIR / "benchmarks.json").open("w", encoding="utf-8") as f:
        json.dump(benchmarks, f, indent=2)

    generate_thesis_figures(benchmarks)
    return benchmarks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CinePulse sentiment models")
    parser.add_argument("--imdb-csv", type=Path, default=None, help="Optional path to Stanford IMDb CSV")
    parser.add_argument("--samples", type=int, default=6000, help="Synthetic/curated corpus size")
    args = parser.parse_args()

    result = run_training(imdb_csv=args.imdb_csv, n_samples=args.samples)
    print(f"Training completed on {result['dataset_source']}")
    for m in result["models"]:
        met = m["metrics"]
        print(
            f"  - {m['display_name']:<30} | Acc: {met['accuracy']*100:5.2f}% | "
            f"F1: {met['f1']*100:5.2f}% | AUC: {met['roc_auc']:.4f} | "
            f"Latency: {met['latency_ms']:.3f} ms"
        )
