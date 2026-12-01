"""
Production Sentiment Inference & Explainability Engine.

Loads serialized Classical ML (TF-IDF + Linear SVM / LR / MNB / HistGBT)
and PyTorch Deep Learning checkpoints (Deep ANN, Standard LSTM, BiLSTM +
Self-Attention, 1D-CNN + BiLSTM Hybrid) to provide:
  - Low-latency single and batch sentiment classification
  - Multi-model consensus comparison
  - Token-level Attention + Gradient/Occlusion Saliency explainability
  - Clause-level Aspect-Based Sentiment Analysis (ABSA) powered by the
    trained neural classifier
  - Live NLP preprocessing pipeline inspection
"""

from __future__ import annotations

import json
import pickle
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ml.architectures import (
    BiLSTMAttentionClassifier,
    CNNBiLSTMHybridClassifier,
    DeepSentimentANN,
    StandardLSTMClassifier,
)
from ml.corpus import (
    ASPECT_KEYWORDS,
    CONTRAST_WORDS,
    NEGATION_WORDS,
    clean_text,
    tokenize_with_negation_scope,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

ASPECT_LABELS: Dict[str, str] = {
    "acting": "Acting & Cast",
    "plot": "Plot & Screenplay",
    "direction": "Direction & Visuals",
    "audio_vfx": "Sound, Score & VFX",
    "pacing": "Pacing & Engagement",
}

MODEL_METADATA: Dict[str, Dict[str, str]] = {
    "ensemble": {
        "name": "CinePulse Hybrid Ensemble",
        "family": "Ensemble (BiLSTM-Attn + CNN-BiLSTM + Linear SVM)",
        "description": "Weighted soft-voting ensemble combining sequential attention, local 1D-CNN n-grams, and calibrated TF-IDF hyperplane margins.",
    },
    "bilstm_attention": {
        "name": "BiLSTM + Self-Attention",
        "family": "Recurrent Neural Network",
        "description": "Bidirectional LSTM with LayerNorm, Dropout, and Bahdanau Additive Attention for contextual sequence modeling and token saliency.",
    },
    "cnn_bilstm_hybrid": {
        "name": "1D-CNN + BiLSTM Hybrid",
        "family": "Hybrid Deep Network",
        "description": "Multi-kernel 1D convolutions (k=3, 5) feeding into a BiLSTM + Attention encoder to capture local phrases and long-range context.",
    },
    "ann_mlp": {
        "name": "Deep ANN (MLP)",
        "family": "Artificial Neural Network",
        "description": "Multi-Layer Perceptron over masked mean+max pooled token embeddings with LayerNorm, GELU activations, and Dropout.",
    },
    "std_lstm_overfit": {
        "name": "Unregularized LSTM (Baseline)",
        "family": "Recurrent Neural Network",
        "description": "Unregularized unidirectional LSTM without early stopping, retained to demonstrate the overfitting effect diagnosed in the thesis.",
    },
    "linear_svm": {
        "name": "Linear SVM (TF-IDF)",
        "family": "Classical ML",
        "description": "Platt-calibrated Linear Support Vector Machine over negation-scoped unigram/bigram TF-IDF vectors.",
    },
    "logistic_regression": {
        "name": "Logistic Regression (TF-IDF)",
        "family": "Classical ML",
        "description": "L2-regularized Logistic Regression classifier over negation-scoped TF-IDF features.",
    },
    "multinomial_nb": {
        "name": "Multinomial Naive Bayes",
        "family": "Classical ML",
        "description": "Laplace-smoothed Multinomial Naive Bayes generative baseline over TF-IDF features.",
    },
    "hist_gbt": {
        "name": "Gradient Boosted Trees (SVD)",
        "family": "Classical ML",
        "description": "Histogram-based Gradient Boosted Decision Trees trained on 120-component TruncatedSVD semantic projections.",
    },
}


class SentimentEngine:
    """Thread-safe in-memory inference engine for all classical and neural models."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.vocab: Dict[str, int] = {}
        self.max_len: int = 128
        self.tfidf = None
        self.classical_models: Dict[str, Any] = {}
        self.torch_models: Dict[str, torch.nn.Module] = {}
        self.benchmarks: Dict[str, Any] = {}
        self._svm_weights: Dict[str, float] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        vocab_path = MODELS_DIR / "vocab.json"
        classical_path = MODELS_DIR / "classical_models.pkl"
        bench_path = ARTIFACTS_DIR / "benchmarks.json"

        if not vocab_path.exists() or not classical_path.exists():
            raise RuntimeError(
                "Model artifacts not found. Run `python -m ml.train` first."
            )

        with vocab_path.open("r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        with classical_path.open("rb") as f:
            c_bundle = pickle.load(f)
            self.tfidf = c_bundle["tfidf"]
            self.classical_models = c_bundle["models"]

        # Extract linear feature coefficients from Logistic Regression for signed token cue reference
        lr_model = self.classical_models.get("logistic_regression")
        if lr_model is not None and hasattr(lr_model, "coef_"):
            feature_names = self.tfidf.get_feature_names_out()
            coefs = lr_model.coef_[0]
            self._svm_weights = {
                str(name): float(val) for name, val in zip(feature_names, coefs)
            }

        if bench_path.exists():
            with bench_path.open("r", encoding="utf-8") as f:
                self.benchmarks = json.load(f)
                self.max_len = int(self.benchmarks.get("max_len", 128))

        arch_map = {
            "ann_mlp": DeepSentimentANN,
            "std_lstm_overfit": StandardLSTMClassifier,
            "bilstm_attention": BiLSTMAttentionClassifier,
            "cnn_bilstm_hybrid": CNNBiLSTMHybridClassifier,
        }
        for model_id, cls in arch_map.items():
            ckpt_path = MODELS_DIR / f"{model_id}.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                cfg = ckpt["config"]
                model = cls(vocab_size=cfg["vocab_size"], embed_dim=cfg["embed_dim"])
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self.torch_models[model_id] = model

        self._loaded = True

    def _encode(self, text: str) -> Tuple[np.ndarray, List[str]]:
        cleaned = clean_text(text)
        tokens = cleaned.split()[: self.max_len]
        arr = np.zeros((1, self.max_len), dtype=np.int64)
        unk = self.vocab.get("<UNK>", 1)
        for i, tok in enumerate(tokens):
            arr[0, i] = self.vocab.get(tok, unk)
        return arr, tokens

    def _predict_classical(self, model_id: str, text: str) -> Tuple[float, float]:
        t0 = time.perf_counter()
        scoped = " ".join(tokenize_with_negation_scope(text))
        vec = self.tfidf.transform([scoped])
        prob = float(self.classical_models[model_id].predict_proba(vec)[0, 1])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return prob, latency_ms

    @torch.no_grad()
    def _predict_neural(
        self, model_id: str, text: str, return_attention: bool = False
    ) -> Tuple[float, float, Optional[np.ndarray], List[str]]:
        t0 = time.perf_counter()
        arr, tokens = self._encode(text)
        xb = torch.tensor(arr, dtype=torch.long, device=self.device)
        model = self.torch_models[model_id]
        logits, attn = model(xb, return_attention=return_attention)
        prob = float(torch.sigmoid(logits).item())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        attn_arr = attn[0, : len(tokens)].cpu().numpy() if attn is not None else None
        return prob, latency_ms, attn_arr, tokens

    def _compute_token_explainability(
        self, text: str, tokens: List[str], attn_weights: Optional[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        Combine BiLSTM Self-Attention weights with leave-one-out occlusion
        saliency on the BiLSTM-Attention classifier for faithful directional
        token attribution.
        """
        if not tokens:
            return []
        model = self.torch_models.get("bilstm_attention")
        arr, _ = self._encode(text)
        if attn_weights is None:
            attn_weights = np.ones(len(tokens), dtype=np.float32) / max(1, len(tokens))
        else:
            # Re-normalize over active tokens
            s = float(attn_weights.sum())
            attn_weights = attn_weights / s if s > 1e-8 else attn_weights

        # Batch leave-one-out occlusion across all tokens in a single forward pass
        signed_impacts = np.zeros(len(tokens), dtype=np.float32)
        if model is not None and len(tokens) > 0:
            with torch.no_grad():
                base_x = torch.tensor(arr, dtype=torch.long, device=self.device)
                base_prob = float(torch.sigmoid(model(base_x)[0]).item())
                occluded = np.repeat(arr, len(tokens), axis=0)
                for idx in range(len(tokens)):
                    occluded[idx, idx] = 0  # mask token out
                occ_x = torch.tensor(occluded, dtype=torch.long, device=self.device)
                occ_probs = torch.sigmoid(model(occ_x)[0]).cpu().numpy()
                # Positive impact means removing the token drops positive probability
                signed_impacts = base_prob - occ_probs

        max_abs = float(np.max(np.abs(signed_impacts))) if len(signed_impacts) else 1.0
        max_abs = max(max_abs, 1e-4)
        max_attn = float(np.max(attn_weights)) if len(attn_weights) else 1.0
        max_attn = max(max_attn, 1e-6)

        token_explanations = []
        for i, tok in enumerate(tokens):
            att = float(attn_weights[i] / max_attn)
            impact = float(signed_impacts[i])
            norm_impact = float(np.clip(impact / max_abs, -1.0, 1.0))
            role = "neutral"
            if tok in NEGATION_WORDS:
                role = "negation"
            elif tok in CONTRAST_WORDS:
                role = "contrast"
            elif norm_impact > 0.15:
                role = "positive_driver"
            elif norm_impact < -0.15:
                role = "negative_driver"

            token_explanations.append({
                "token": tok,
                "attention": round(att, 4),
                "impact": round(norm_impact, 4),
                "raw_delta": round(impact, 4),
                "role": role,
            })
        return token_explanations

    def _analyze_aspects(self, text: str) -> List[Dict[str, Any]]:
        """
        Split review into semantic clauses and run the trained BiLSTM-Attention
        classifier on clauses mentioning each film aspect.
        """
        clauses = [
            c.strip()
            for c in re.split(r"[.!?;]+|\b(?:but|however|although|though|yet|while)\b", text, flags=re.IGNORECASE)
            if c.strip()
        ]
        results = []
        for aspect_key, aspect_name in ASPECT_LABELS.items():
            kws = ASPECT_KEYWORDS[aspect_key]
            matched_clauses = [
                c for c in clauses
                if any(re.search(rf"\b{re.escape(kw)}\b", c.lower()) for kw in kws)
            ]
            if not matched_clauses:
                results.append({
                    "aspect_id": aspect_key,
                    "aspect": aspect_name,
                    "mentioned": False,
                    "sentiment": "Not Mentioned",
                    "score": None,
                    "evidence": None,
                })
                continue

            combined_clause = ". ".join(matched_clauses)
            prob_nn, _, _, _ = self._predict_neural("bilstm_attention", combined_clause)
            prob_svm, _ = self._predict_classical("linear_svm", combined_clause)
            score = 0.65 * prob_nn + 0.35 * prob_svm
            if score >= 0.60:
                label = "Positive"
            elif score <= 0.40:
                label = "Negative"
            else:
                label = "Mixed / Neutral"

            results.append({
                "aspect_id": aspect_key,
                "aspect": aspect_name,
                "mentioned": True,
                "sentiment": label,
                "score": round(score, 4),
                "evidence": matched_clauses[0][:180],
            })
        return results

    def _inspect_pipeline(self, text: str) -> Dict[str, Any]:
        has_html = bool(re.search(r"<[^>]+>", text))
        cleaned = clean_text(text, keep_negations=True, remove_stopwords=False)
        cleaned_no_stop = clean_text(text, keep_negations=True, remove_stopwords=True)
        scoped_tokens = tokenize_with_negation_scope(text)
        raw_tokens = cleaned.split()
        negations_found = sorted({t for t in raw_tokens if t in NEGATION_WORDS})
        contrasts_found = sorted({t for t in raw_tokens if t in CONTRAST_WORDS})
        unk = self.vocab.get("<UNK>", 1)
        oov_count = sum(1 for t in raw_tokens if self.vocab.get(t, unk) == unk)
        return {
            "raw_char_count": len(text),
            "raw_word_count": len(text.split()),
            "html_tags_stripped": has_html,
            "normalized_text": cleaned[:400],
            "stopword_filtered_preview": cleaned_no_stop[:400],
            "negation_scoped_tokens": scoped_tokens[:40],
            "negations_detected": negations_found,
            "contrast_cues_detected": contrasts_found,
            "vocab_coverage_pct": round(
                100.0 * (1.0 - oov_count / max(1, len(raw_tokens))), 1
            ),
        }

    def analyze(
        self,
        text: str,
        model_id: str = "ensemble",
        compare_all: bool = True,
        include_explainability: bool = True,
    ) -> Dict[str, Any]:
        self.load()
        if not text or not text.strip():
            raise ValueError("Review text cannot be empty.")

        if model_id not in MODEL_METADATA:
            raise ValueError(f"Unknown model_id '{model_id}'.")

        # Always compute core models if compare_all or ensemble
        all_predictions: Dict[str, Dict[str, Any]] = {}
        models_to_run = (
            list(MODEL_METADATA.keys())
            if compare_all
            else (["bilstm_attention", "cnn_bilstm_hybrid", "linear_svm"] if model_id == "ensemble" else [model_id])
        )
        # Ensure bilstm_attention is run for attention/explainability
        if include_explainability and "bilstm_attention" not in models_to_run:
            models_to_run.append("bilstm_attention")

        attn_weights = None
        tokens: List[str] = []

        for mid in models_to_run:
            if mid == "ensemble":
                continue
            if mid in self.classical_models:
                prob, lat = self._predict_classical(mid, text)
            elif mid in self.torch_models:
                want_attn = include_explainability and mid == "bilstm_attention"
                prob, lat, maybe_attn, maybe_tokens = self._predict_neural(
                    mid, text, return_attention=want_attn
                )
                if want_attn:
                    attn_weights = maybe_attn
                    tokens = maybe_tokens
            else:
                continue

            verdict = "Positive" if prob >= 0.5 else "Negative"
            confidence = prob if prob >= 0.5 else (1.0 - prob)
            all_predictions[mid] = {
                "model_id": mid,
                "name": MODEL_METADATA[mid]["name"],
                "family": MODEL_METADATA[mid]["family"],
                "positive_prob": round(prob, 4),
                "negative_prob": round(1.0 - prob, 4),
                "sentiment": verdict,
                "confidence": round(confidence, 4),
                "latency_ms": round(lat, 3),
            }

        # Compute ensemble if needed
        if "ensemble" in models_to_run or model_id == "ensemble":
            p_bi = all_predictions["bilstm_attention"]["positive_prob"]
            p_hy = all_predictions["cnn_bilstm_hybrid"]["positive_prob"]
            p_sv = all_predictions["linear_svm"]["positive_prob"]
            ens_prob = 0.45 * p_bi + 0.35 * p_hy + 0.20 * p_sv
            ens_lat = (
                all_predictions["bilstm_attention"]["latency_ms"]
                + all_predictions["cnn_bilstm_hybrid"]["latency_ms"]
                + all_predictions["linear_svm"]["latency_ms"]
            )
            ens_verdict = "Positive" if ens_prob >= 0.5 else "Negative"
            ens_conf = ens_prob if ens_prob >= 0.5 else (1.0 - ens_prob)
            all_predictions["ensemble"] = {
                "model_id": "ensemble",
                "name": MODEL_METADATA["ensemble"]["name"],
                "family": MODEL_METADATA["ensemble"]["family"],
                "positive_prob": round(ens_prob, 4),
                "negative_prob": round(1.0 - ens_prob, 4),
                "sentiment": ens_verdict,
                "confidence": round(ens_conf, 4),
                "latency_ms": round(ens_lat, 3),
            }

        primary = all_predictions[model_id]
        # Calibrate neutral/mixed band when probability is close to 0.5
        p_pos = primary["positive_prob"]
        if 0.44 <= p_pos <= 0.56:
            intensity = "Borderline / Mixed"
        elif p_pos >= 0.85 or p_pos <= 0.15:
            intensity = "Strong Polarity"
        else:
            intensity = "Moderate Polarity"

        response: Dict[str, Any] = {
            "primary": {**primary, "polarity_strength": intensity},
            "model_comparison": list(all_predictions.values()) if compare_all else [primary],
        }

        if include_explainability:
            response["token_explanations"] = self._compute_token_explainability(
                text, tokens, attn_weights
            )
            response["aspects"] = self._analyze_aspects(text)
            response["pipeline_inspection"] = self._inspect_pipeline(text)

        return response

    def analyze_batch(
        self, reviews: List[str], model_id: str = "ensemble"
    ) -> Dict[str, Any]:
        self.load()
        cleaned_reviews = [r.strip() for r in reviews if r and r.strip()]
        if not cleaned_reviews:
            raise ValueError("Provide at least one non-empty review.")
        if len(cleaned_reviews) > 200:
            raise ValueError("Batch size limit is 200 reviews per request.")

        items = []
        pos_count = 0
        neg_count = 0
        aspect_totals: Dict[str, List[float]] = {k: [] for k in ASPECT_LABELS}
        t0 = time.perf_counter()

        for idx, rev in enumerate(cleaned_reviews):
            res = self.analyze(
                rev,
                model_id=model_id,
                compare_all=False,
                include_explainability=True,
            )
            prim = res["primary"]
            if prim["sentiment"] == "Positive":
                pos_count += 1
            else:
                neg_count += 1
            for asp in res.get("aspects", []):
                if asp["mentioned"] and asp["score"] is not None:
                    aspect_totals[asp["aspect_id"]].append(asp["score"])

            items.append({
                "index": idx + 1,
                "review": rev[:280] + ("..." if len(rev) > 280 else ""),
                "sentiment": prim["sentiment"],
                "positive_prob": prim["positive_prob"],
                "confidence": prim["confidence"],
                "polarity_strength": prim["polarity_strength"],
                "latency_ms": prim["latency_ms"],
                "aspects_mentioned": [
                    {"aspect": a["aspect"], "sentiment": a["sentiment"], "score": a["score"]}
                    for a in res.get("aspects", [])
                    if a["mentioned"]
                ],
            })

        total_ms = (time.perf_counter() - t0) * 1000.0
        aspect_summary = []
        for k, name in ASPECT_LABELS.items():
            scores = aspect_totals[k]
            aspect_summary.append({
                "aspect": name,
                "mentions": len(scores),
                "avg_sentiment_score": round(float(np.mean(scores)), 4) if scores else None,
            })

        return {
            "model_used": MODEL_METADATA[model_id]["name"],
            "total_reviews": len(items),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_ratio": round(pos_count / len(items), 4),
            "total_latency_ms": round(total_ms, 2),
            "aspect_summary": aspect_summary,
            "items": items,
        }


engine = SentimentEngine()
