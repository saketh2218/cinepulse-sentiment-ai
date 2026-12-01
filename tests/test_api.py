"""Automated API and ML Inference Test Suite for CinePulse Sentiment AI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "bilstm_attention" in data["models_loaded"]
    assert "linear_svm" in data["models_loaded"]
    assert "ann_mlp" in data["models_loaded"]
    assert "cnn_bilstm_hybrid" in data["models_loaded"]


def test_models_and_benchmarks_endpoints() -> None:
    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    assert len(models_res.json()["models"]) >= 8

    bench_res = client.get("/api/benchmarks")
    assert bench_res.status_code == 200
    bench = bench_res.json()
    assert len(bench["models"]) >= 8
    assert "std_lstm_overfit" in bench["learning_curves"]
    assert "bilstm_attention" in bench["learning_curves"]

    eda_res = client.get("/api/eda")
    assert eda_res.status_code == 200
    assert eda_res.json()["eda"]["total_samples"] > 0


def test_single_review_positive_and_negation() -> None:
    pos_res = client.post(
        "/api/analyze",
        json={
            "text": "Not bad at all! The acting is unforgettable and the musical score is breathtaking.",
            "model_id": "ensemble",
            "compare_all": True,
            "include_explainability": True,
        },
    )
    assert pos_res.status_code == 200
    payload = pos_res.json()
    assert payload["primary"]["sentiment"] == "Positive"
    assert len(payload["token_explanations"]) > 0
    assert any(a["mentioned"] for a in payload["aspects"])
    assert "not" in payload["pipeline_inspection"]["negations_detected"]


def test_single_review_negative() -> None:
    neg_res = client.post(
        "/api/analyze",
        json={
            "text": "This movie is not good. Wooden acting, boring pacing, and cheap rubbery CGI ruined it.",
            "model_id": "bilstm_attention",
            "compare_all": False,
            "include_explainability": True,
        },
    )
    assert neg_res.status_code == 200
    assert neg_res.json()["primary"]["sentiment"] == "Negative"


def test_batch_and_csv_upload() -> None:
    batch_res = client.post(
        "/api/analyze/batch",
        json={
            "reviews": [
                "An extraordinary masterpiece with stellar direction and gripping pacing.",
                "Awful, boring, and completely unwatchable from start to finish.",
            ],
            "model_id": "ensemble",
        },
    )
    assert batch_res.status_code == 200
    bdata = batch_res.json()
    assert bdata["total_reviews"] == 2
    assert bdata["positive_count"] == 1
    assert bdata["negative_count"] == 1

    csv_content = "review\n\"Brilliant acting and sharp dialogue.\"\n\"Terrible script and tedious pacing.\"\n"
    csv_res = client.post(
        "/api/analyze/csv",
        files={"file": ("reviews.csv", csv_content.encode("utf-8"), "text/csv")},
        data={"model_id": "ensemble"},
    )
    assert csv_res.status_code == 200
    assert csv_res.json()["total_reviews"] == 2
