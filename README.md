# CinePulse Sentiment AI — Movie Review Sentiment Intelligence

**M.Tech Summer Internship Project & Revised Thesis Implementation**  
- **Author:** Aqib Akhtar Zia (Roll No.: `2104790105001`)  
- **Supervisor:** Mohd Arif (Assistant Professor & Head of Department, CSE)  
- **Institution:** Rajshree Institute of Management & Technology, Bareilly (Affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow)

---

## Overview

**CinePulse Sentiment AI** transforms the research in *"Sentiment Analysis for Movie Reviews Using Artificial Neural Networks and Recurrent Neural Networks"* into a production-ready, explainable NLP web platform.

### Key Capabilities
1. **Multi-Architecture Inference Engine (`ml/`, `backend/`)**:
   - **Classical ML**: Negation-scoped TF-IDF (1–2 n-grams) + Multinomial Naive Bayes, Logistic Regression, Platt-Calibrated Linear SVM, and Histogram Gradient Boosted Trees (TruncatedSVD).
   - **Deep Artificial Neural Network**: `DeepSentimentANN` (MLP over masked mean+max pooled token embeddings with LayerNorm, GELU, and Dropout).
   - **Recurrent & Hybrid Networks**: `StandardLSTMClassifier` (unregularized baseline demonstrating overfitting), `BiLSTMAttentionClassifier` (Bidirectional LSTM + Bahdanau Additive Self-Attention + Early Stopping), and `CNNBiLSTMHybridClassifier` (multi-kernel 1D-CNN + BiLSTM).
   - **Soft-Voting Ensemble**: Combines BiLSTM-Attention, CNN-BiLSTM Hybrid, and Linear SVM.
2. **Explainable AI (XAI) & Clause-Level ABSA**:
   - Combines Bahdanau Self-Attention weights with single-pass batched leave-one-out token occlusion.
   - Extracts discourse clauses per film aspect (*Acting & Cast*, *Plot & Screenplay*, *Direction & Visuals*, *Sound, Score & VFX*, *Pacing & Engagement*) and scores them using the trained neural classifier.
3. **Interactive Full-Stack Web App (`frontend/`)**:
   - **Live Sentiment Lab**, **Batch & CSV Analyzer**, **Benchmarks & Overfitting Ablation Dashboard**, **Corpus EDA Explorer**, and **Internship Architecture Showcase**.
4. **Revised Summer Internship Thesis (`docs/`)**:
   - Technically sound, mathematically rigorous revision correcting all citation, terminology, equation, overfitting-analysis, and formatting issues from the original draft (`docs/Revised_Summer_Internship_Thesis.pdf`, `docs/THESIS.md`, `docs/thesis.tex`).

---

## Quick Start (Local Development)

### 1. Backend & ML Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m ml.train
```
*(Optional: to train on the full 50,000-review Stanford IMDb CSV, run `python -m ml.train --imdb-csv path/to/IMDB_Dataset.csv`)*

### 2. Frontend Build
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Run Production Server (Serves Both API & Built SPA)
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` for the web UI and `http://localhost:8000/api/docs` for Swagger API docs.

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Deployment Options

- **Docker / Docker Compose**:
  ```bash
  docker compose up --build
  ```
- **Render**: Push this repository to GitHub and deploy directly using the included `render.yaml` blueprint (`runtime: docker`, health check `/api/health`).
- **Railway / Fly.io / Hugging Face Spaces**: Uses the included multi-stage `Dockerfile` listening on `${PORT:-8000}`.
