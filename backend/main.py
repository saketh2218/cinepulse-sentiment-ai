"""
CinePulse Sentiment AI — FastAPI Application & Deployment Server.

Serves REST API endpoints for real-time sentiment analysis, multi-model
comparison, token-level explainability, aspect-based sentiment analysis (ABSA),
batch CSV processing, benchmark telemetry, EDA exploration, and the built
React SPA frontend.
"""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.inference import MODEL_METADATA, engine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

CURATED_SAMPLES: List[Dict[str, str]] = [
    {
        "id": "pos_masterpiece",
        "label": "Strong Positive",
        "title": "Nuanced Acting & Cinematography",
        "text": (
            "The lead actors deliver deeply nuanced and unforgettable performances, "
            "while the cinematography is breathtaking, framing every shot like a painting. "
            "Despite a substantial runtime, the pacing is taut and gripping, and the haunting "
            "musical score amplifies the emotional stakes brilliantly."
        ),
    },
    {
        "id": "neg_disaster",
        "label": "Strong Negative",
        "title": "Plot Holes & Glacial Pacing",
        "text": (
            "The plot is riddled with glaring holes and lazy coincidences, and the wooden acting "
            "makes it impossible to care about any character. Cheap, rubbery CGI pulls you straight "
            "out of the experience, while the glacial pacing turns a thin premise into an exhausting slog."
        ),
    },
    {
        "id": "negation_trap",
        "label": "Negation Trap",
        "title": "Double Negation Positive ('Not bad at all')",
        "text": (
            "Not bad at all! I went in with low expectations, but this film is far from disappointing. "
            "Not a single performance feels forced, and you will not regret spending two hours immersed in this world."
        ),
    },
    {
        "id": "contrast_neg",
        "label": "Contrastive Clause",
        "title": "Great Visuals, Hollow Story (Negative)",
        "text": (
            "Although the cinematography has a few nice shots and the soundtrack has two decent tracks, "
            "the script relies on tired cliches and the ending feels rushed, unearned, and utterly nonsensical."
        ),
    },
    {
        "id": "aspect_mixed",
        "label": "Multi-Aspect Review",
        "title": "Acting Shining Despite Slow Pacing",
        "text": (
            "The cast shares electric chemistry and the dialogue is genuinely sharp, "
            "but the middle act drags badly with tedious filler and the CGI looks uneven in the climax. "
            "Overall, the director's vision still makes it engaging and worth watching."
        ),
    },
]

INTERNSHIP_METADATA: Dict[str, Any] = {
    "project_name": "CinePulse Sentiment AI",
    "thesis_title": "Sentiment Analysis for Movie Reviews Using Artificial Neural Networks and Recurrent Neural Networks",
    "student": {
        "name": "Koganti Saketh",
        "roll_number": "23115048",
        "program": "Bachelor of Technology (Computer Science & Engineering, Sem VII)",
        "institution": "National Institute of Technology Raipur",
        "university": "National Institute of Technology Raipur",
    },
    "supervisor": {
        "name": "AD Infocom Systems",
        "designation": "Summer Internship-II (45 Days: 18 May – 1 July 2026)",
    },
    "internship_highlights": [
        "End-to-end comparative NLP pipeline spanning Classical ML (TF-IDF + Linear SVM, LR, MNB, Gradient Boosted Trees) and Deep Neural Networks (MLP-ANN, Standard LSTM, BiLSTM + Self-Attention, 1D-CNN + BiLSTM Hybrid).",
        "Empirical diagnosis and resolution of LSTM overfitting (Validation Loss 0.676 in unregularized 20-epoch baseline) via Embedding/Head Dropout, AdamW Weight Decay, Gradient Clipping, LR Scheduling, and Early Stopping.",
        "Token-level Explainable AI (XAI) combining Bahdanau Additive Self-Attention weights with leave-one-out occlusion saliency.",
        "Clause-level Aspect-Based Sentiment Analysis (ABSA) across Acting, Plot, Direction, Sound/VFX, and Pacing.",
        "Production-ready FastAPI + React/TypeScript web application packaged with Docker and automated pytest verification.",
    ],
    "tech_stack": [
        {"layer": "Deep Learning", "tools": "PyTorch, BiLSTM + Bahdanau Attention, 1D-CNN Hybrid, MLP-ANN"},
        {"layer": "Classical ML", "tools": "Scikit-learn, Negation-Scoped TF-IDF (1–2 n-grams), Calibrated Linear SVM"},
        {"layer": "Backend API", "tools": "FastAPI, Pydantic v2, Uvicorn ASGI"},
        {"layer": "Frontend UI", "tools": "React 18, TypeScript, Vite, Interactive SVG Analytics"},
        {"layer": "Deployment", "tools": "Docker, Docker Compose, Render / Railway Blueprint, Pytest"},
    ],
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(
    title="CinePulse Sentiment AI",
    description="Production Sentiment Analysis & Explainability Platform for Movie Reviews (M.Tech Summer Internship Project)",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=10000, description="Movie review text to classify")
    model_id: str = Field(default="ensemble", description="Primary model identifier")
    compare_all: bool = Field(default=True, description="Include predictions from all models")
    include_explainability: bool = Field(default=True, description="Include attention saliency & ABSA")


class BatchAnalyzeRequest(BaseModel):
    reviews: List[str] = Field(..., min_length=1, max_length=200)
    model_id: str = Field(default="ensemble")


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    engine.load()
    return {
        "status": "healthy",
        "models_loaded": sorted(list(engine.classical_models.keys()) + list(engine.torch_models.keys())),
        "vocab_size": len(engine.vocab),
        "max_seq_len": engine.max_len,
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    engine.load()
    bench_map = {m["id"]: m["metrics"] for m in engine.benchmarks.get("models", [])}
    items = []
    for mid, meta in MODEL_METADATA.items():
        items.append({
            "id": mid,
            "name": meta["name"],
            "family": meta["family"],
            "description": meta["description"],
            "metrics": bench_map.get(mid),
        })
    return {"models": items}


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    engine.load()
    return engine.benchmarks


@app.get("/api/eda")
def get_eda() -> Dict[str, Any]:
    engine.load()
    return {
        "dataset_source": engine.benchmarks.get("dataset_source"),
        "splits": engine.benchmarks.get("splits"),
        "eda": engine.benchmarks.get("eda", {}),
    }


@app.get("/api/samples")
def get_samples() -> Dict[str, Any]:
    return {"samples": CURATED_SAMPLES}


@app.get("/api/internship")
def get_internship_info() -> Dict[str, Any]:
    return INTERNSHIP_METADATA


@app.post("/api/analyze")
def analyze_review(payload: AnalyzeRequest) -> Dict[str, Any]:
    try:
        return engine.analyze(
            text=payload.text,
            model_id=payload.model_id,
            compare_all=payload.compare_all,
            include_explainability=payload.include_explainability,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze/batch")
def analyze_batch(payload: BatchAnalyzeRequest) -> Dict[str, Any]:
    try:
        return engine.analyze_batch(reviews=payload.reviews, model_id=payload.model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze/csv")
async def analyze_csv(
    file: UploadFile = File(...),
    model_id: str = Form("ensemble"),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) > 2 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds 2 MB limit.")

    content = raw_bytes.decode("utf-8", errors="ignore")
    filename = (file.filename or "").lower()
    reviews: List[str] = []

    if filename.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(content))
        if reader.fieldnames:
            text_col = next(
                (c for c in reader.fieldnames if c.lower() in {"review", "text", "comment", "content"}),
                reader.fieldnames[0],
            )
            for row in reader:
                val = (row.get(text_col) or "").strip()
                if val:
                    reviews.append(val)
    else:
        reviews = [line.strip() for line in content.splitlines() if line.strip()]

    if not reviews:
        raise HTTPException(status_code=400, detail="No valid review rows found in uploaded file.")

    try:
        return engine.analyze_batch(reviews=reviews[:200], model_id=model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve built React SPA when present
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_file)
    return {
        "message": "CinePulse Sentiment AI API is running. Build frontend (`cd frontend && npm run build`) or visit /api/docs."
    }
