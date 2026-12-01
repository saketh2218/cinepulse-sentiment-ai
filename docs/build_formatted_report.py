"""
Builds the formal NIT Raipur Summer Internship-II Project Report
(`docs/Summer_Internship_Project_Report.pdf`) matching the user's provided
report format, personal details, and modified technical ML thesis +
CinePulse Sentiment AI implementation.

Performs a two-pass Chrome headless PDF build with pdfminer.six page-index
extraction so Table of Contents, List of Figures, and List of Tables display
exact page numbers.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"


def _img_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def load_benchmarks() -> Dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "benchmarks.json").read_text(encoding="utf-8"))


def find_page_numbers(pdf_path: Path, markers: List[str]) -> Dict[str, int]:
    """Scan each rendered PDF page using pdfminer.six to locate exact page numbers."""
    found: Dict[str, int] = {}
    for page_idx, layout in enumerate(extract_pages(str(pdf_path)), start=1):
        chunks = []
        for elem in layout:
            if isinstance(elem, LTTextContainer):
                chunks.append(elem.get_text())
        page_text = re.sub(r"\s+", " ", " ".join(chunks))
        # Skip front-matter TOC/List pages when scanning for chapter/figure/table bodies
        for m in markers:
            if m in found:
                continue
            # Avoid matching TOC entries (which contain multiple dot leaders)
            if m in page_text:
                # For body chapters/figures/tables, skip pages 5-7 where TOC/Lists live
                if page_idx <= 7 and not m.startswith("__FRONT__"):
                    continue
                found[m] = page_idx
    return found


def render_html(b: Dict[str, Any], pg: Dict[str, int]) -> str:
    models = b["models"]
    by_id = {m["id"]: m for m in models}
    svm = by_id["linear_svm"]["metrics"]
    bilstm = by_id["bilstm_attention"]["metrics"]
    hybrid = by_id["cnn_bilstm_hybrid"]["metrics"]
    ann = by_id["ann_mlp"]["metrics"]
    overfit = by_id["std_lstm_overfit"]["metrics"]
    overfit_lc = b["learning_curves"]["std_lstm_overfit"]
    reg_lc = b["learning_curves"]["bilstm_attention"]
    cm_bi = bilstm["confusion_matrix"]

    def p(key: str, default: int = 0) -> int:
        return pg.get(key, default)

    toc_entries = [
        ("Internship Verification Note", p("__FRONT__Internship Verification Note", 2)),
        ("Acknowledgement", p("__FRONT__Acknowledgement", 3)),
        ("Abstract", p("__FRONT__Abstract", 4)),
        ("List of Figures, Tables and Abbreviations", p("__FRONT__List of Figures", 6)),
        ("1. Internship Overview", p("1. Internship Overview", 8)),
        ("2. Introduction and Problem Statement", p("2. Introduction and Problem Statement", 9)),
        ("3. Objectives, Challenges and Internship Timeline", p("3. Objectives, Challenges and Internship Timeline", 11)),
        ("4. System Architecture and Neural Design", p("4. System Architecture and Neural Design", 12)),
        ("5. Technology Stack", p("5. Technology Stack", 14)),
        ("6. Preprocessing, Feature Engineering and Corpus EDA", p("6. Preprocessing, Feature Engineering and Corpus EDA", 15)),
        ("7. Explainable AI (XAI) and Aspect-Based Sentiment Analysis", p("7. Explainable AI (XAI) and Aspect-Based Sentiment Analysis", 17)),
        ("8. Model Configuration and Artifact Design", p("8. Model Configuration and Artifact Design", 18)),
        ("9. Implementation and User Interface", p("9. Implementation and User Interface", 19)),
        ("10. Packaging and Deployment Architecture", p("10. Packaging and Deployment Architecture", 22)),
        ("11. Project Methodology and Workflow", p("11. Project Methodology and Workflow", 24)),
        ("12. Testing, Results and Overfitting Ablation", p("12. Testing, Results and Overfitting Ablation", 25)),
        ("13. Key Learnings, Conclusion and Future Scope", p("13. Key Learnings, Conclusion and Future Scope", 28)),
        ("14. References", p("14. References", 29)),
    ]

    lof_entries = [
        ("Figure 4.1 – End-to-end CinePulse system architecture", p("Figure 4.1", 12)),
        ("Figure 4.2 – Unified neural network pipeline (Embedding, BiLSTM/CNN, Attention)", p("Figure 4.2", 13)),
        ("Figure 6.1 – Word and character length distributions across sentiment classes", p("Figure 6.1", 16)),
        ("Figure 6.2 – Top positive and negative unigrams and bigrams", p("Figure 6.2", 16)),
        ("Figure 7.1 – Token saliency and clause-level ABSA sequence diagram", p("Figure 7.1", 17)),
        ("Figure 9.1 – Live Sentiment Lab UI (token heatmap and ABSA)", p("Figure 9.1", 19)),
        ("Figure 9.2 – Batch & CSV Analyzer UI", p("Figure 9.2", 20)),
        ("Figure 9.3 – Benchmarks & Overfitting Ablation Dashboard UI", p("Figure 9.3", 20)),
        ("Figure 9.4 – Corpus EDA Explorer UI", p("Figure 9.4", 21)),
        ("Figure 10.1 – Containerized Docker and Render deployment architecture", p("Figure 10.1", 22)),
        ("Figure 11.1 – Project and ML lifecycle development flowchart", p("Figure 11.1", 24)),
        ("Figure 11.2 – Real-time inference request workflow", p("Figure 11.2", 24)),
        ("Figure 12.1 – Held-out test accuracy and F1-score comparison", p("Figure 12.1", 26)),
        ("Figure 12.2 – Overfitting diagnosis: unregularized LSTM vs. regularized BiLSTM+Attention", p("Figure 12.2", 26)),
        ("Figure 12.3 – Confusion matrix for Regularized BiLSTM + Self-Attention", p("Figure 12.3", 27)),
        ("Figure 12.4 – Multi-model ROC discrimination curves", p("Figure 12.4", 27)),
    ]

    lot_entries = [
        ("Table 1.1 – Internship details", p("Table 1.1", 9)),
        ("Table 2.1 – Functional requirements", p("Table 2.1", 10)),
        ("Table 2.2 – Non-functional requirements", p("Table 2.2", 10)),
        ("Table 3.1 – Challenges and corresponding technical requirements", p("Table 3.1", 11)),
        ("Table 3.2 – Phase-wise timeline of the 45-day internship", p("Table 3.2", 11)),
        ("Table 5.1 – Technology stack", p("Table 5.1", 14)),
        ("Table 7.1 – REST API endpoints exposed by FastAPI", p("Table 7.1", 18)),
        ("Table 8.1 – Model hyperparameters and regularization specification", p("Table 8.1", 18)),
        ("Table 8.2 – Serialized model artifacts and inference schema", p("Table 8.2", 18)),
        ("Table 10.1 – Deployment environment and runtime configuration", p("Table 10.1", 23)),
        ("Table 12.1 – Automated pytest API integration test results", p("Table 12.1", 25)),
        ("Table 12.2 – Held-out test performance across classical and neural models", p("Table 12.2", 25)),
        ("Table 12.3 – Linguistic stress-test evaluation (negation, contrast, idioms)", p("Table 12.3", 27)),
    ]

    def toc_html(items: List[Tuple[str, int]]) -> str:
        return "".join(
            f'<div class="toc-row"><span class="toc-label">{lbl}</span>'
            f'<span class="toc-dots"></span><span class="toc-pg">{num}</span></div>'
            for lbl, num in items
        )

    model_rows = "".join(
        f"""<tr>
          <td><strong>{m['display_name']}</strong></td>
          <td>{m['family']}</td>
          <td class="num">{m['metrics']['accuracy']*100:.2f}%</td>
          <td class="num">{m['metrics']['precision']*100:.2f}%</td>
          <td class="num">{m['metrics']['recall']*100:.2f}%</td>
          <td class="num">{m['metrics']['f1']*100:.2f}%</td>
          <td class="num">{m['metrics']['roc_auc']:.4f}</td>
          <td class="num">{m['metrics']['latency_ms']:.3f} ms</td>
        </tr>"""
        for m in models
    )

    stress_rows = "".join(
        f"""<tr>
          <td><strong>{s['category']}</strong></td>
          <td>{s['text']}</td>
          <td>{s['expected']}</td>
          <td class="num">{'Pos' if s['linear_svm_prob']>=0.5 else 'Neg'} ({s['linear_svm_prob']*100:.0f}%)</td>
          <td class="num">{'Pos' if s['ann_mlp_prob']>=0.5 else 'Neg'} ({s['ann_mlp_prob']*100:.0f}%)</td>
          <td class="num">{'Pos' if s['bilstm_attention_prob']>=0.5 else 'Neg'} ({s['bilstm_attention_prob']*100:.0f}%)</td>
          <td class="num">{'Pos' if s['cnn_bilstm_hybrid_prob']>=0.5 else 'Neg'} ({s['cnn_bilstm_hybrid_prob']*100:.0f}%)</td>
        </tr>"""
        for s in b["stress_tests"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Summer Internship-II Project Report — Koganti Saketh</title>
<style>
  @page {{
    size: A4;
    margin: 22mm 19mm 22mm 19mm;
    @bottom-center {{
      content: counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 9.5pt;
      color: #334155;
    }}
  }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10.6pt;
    line-height: 1.56;
    color: #111827;
    margin: 0;
  }}
  .pb {{ page-break-before: always; }}
  .cover {{
    text-align: center;
    padding-top: 8px;
  }}
  .inst-h1 {{
    font-size: 17pt;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 4px;
  }}
  .inst-sub {{
    font-size: 11pt;
    color: #334155;
    margin: 0 0 18px;
  }}
  .report-type {{
    font-size: 14pt;
    font-weight: 700;
    color: #1f2937;
    margin: 18px 0 6px;
  }}
  .degree-line {{
    font-size: 10.5pt;
    color: #374151;
    margin: 0 0 20px;
  }}
  .proj-title {{
    font-size: 17.5pt;
    font-weight: 700;
    color: #17365d;
    line-height: 1.3;
    margin: 14px 12px 10px;
  }}
  .proj-sub {{
    font-size: 10.8pt;
    font-style: italic;
    color: #1e293b;
    margin: 0 24px 18px;
  }}
  .intern-org {{
    font-size: 10.8pt;
    color: #1f2937;
    margin: 14px 0 36px;
    line-height: 1.6;
  }}
  .cover-cols {{
    display: flex;
    justify-content: space-between;
    text-align: left;
    margin: 34px 18px 0;
    font-size: 10.5pt;
    line-height: 1.65;
  }}
  h2.chap {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 15.5pt;
    color: #17365d;
    border-bottom: 1.8px solid #17365d;
    padding-bottom: 4px;
    margin: 0 0 12px;
  }}
  h3.sec {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 11.6pt;
    color: #0f172a;
    margin: 14px 0 5px;
  }}
  p {{
    text-align: justify;
    margin: 0 0 9px;
  }}
  .eq {{
    background: #f8fafc;
    border-left: 3px solid #17365d;
    padding: 7px 12px;
    margin: 9px 0;
    text-align: center;
    font-size: 10pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 4px;
    font-size: 8.9pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #94a3b8;
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #dbe5f1;
    color: #0f172a;
    font-weight: 700;
  }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .tcap {{
    text-align: center;
    font-style: italic;
    font-size: 9.2pt;
    color: #1e293b;
    margin: 4px 0 12px;
  }}
  .fig {{
    text-align: center;
    margin: 12px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 96%;
    max-height: 270px;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
  }}
  .fig-ui img {{
    max-width: 94%;
    max-height: 285px;
    border: 1px solid #475569;
    border-radius: 5px;
  }}
  .fcap {{
    font-style: italic;
    font-size: 9.2pt;
    color: #1e293b;
    margin-top: 5px;
  }}
  .toc-row {{
    display: flex;
    align-items: baseline;
    margin-bottom: 5px;
    font-size: 10pt;
  }}
  .toc-dots {{
    flex: 1;
    border-bottom: 1px dotted #64748b;
    margin: 0 6px;
  }}
  .toc-pg {{
    font-variant-numeric: tabular-nums;
  }}
  code, pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre {{
    padding: 8px 10px;
    border-left: 3px solid #64748b;
    overflow-x: hidden;
    white-space: pre-wrap;
  }}
  ol.refs {{
    padding-left: 20px;
    font-size: 9.6pt;
    line-height: 1.5;
  }}
  ol.refs li {{ margin-bottom: 5px; }}
  ul {{ margin: 4px 0 10px; padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
</style>
</head>
<body>

<!-- PAGE 1: COVER PAGE -->
<div class="cover">
  <div class="inst-h1">National Institute of Technology Raipur</div>
  <div class="inst-sub">Department of Computer Science and Engineering (CSE)</div>

  <div style="margin: 10px auto 14px;">
    <img src="{_img_uri(FIGURES_DIR / 'nit_logo.png')}" alt="NIT Raipur Emblem" style="width: 145px; height: auto;" />
  </div>

  <div class="report-type" style="font-weight: 500;">Summer Internship-II Project Report</div>
  <div class="degree-line">
    submitted in partial fulfilment of the requirements for the degree of<br/>
    Bachelor of Technology in Computer Science and Engineering<br/>
    (VII Semester, 2026-27)
  </div>

  <div class="proj-title">
    Sentiment Analysis for Movie Reviews Using Artificial Neural Networks and Recurrent Neural Networks
  </div>
  <div class="proj-sub">
    A Full-Stack Explainable NLP Web Platform Using PyTorch BiLSTM-Attention, 1D-CNN Hybrid, TF-IDF Linear SVM, FastAPI and React
  </div>

  <div class="intern-org">
    Summer Internship at AD Infocom Systems<br/>
    Duration: 45 days (18 May - 1 July 2026)
  </div>

  <div class="cover-cols">
    <div>
      <strong>Submitted by:</strong><br/>
      Koganti Saketh<br/>
      Roll No: 23115048<br/>
      Branch: CSE<br/>
      Semester: VII<br/>
      Academic Year: 2026–27
    </div>
    <div>
      Submitted to:<br/>
      Department of Computer Science<br/>
      and Engineering (CSE)<br/>
      National Institute of Technology<br/>
      Raipur
    </div>
  </div>
</div>

<!-- PAGE 2: INTERNSHIP VERIFICATION NOTE -->
<div class="pb"></div>
<h2 class="chap">Internship Verification Note</h2>
<p>This section is reserved for the signed Internship Offer Letter and Completion Certificate issued by <strong>AD Infocom Systems</strong> (Duration: 18 May 2026 to 1 July 2026) for <strong>Koganti Saketh</strong> (Roll No. 23115048, National Institute of Technology Raipur).</p>
<table>
  <thead><tr><th>Document</th><th>Issuing Organization</th><th>Candidate &amp; Period</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td>Internship Offer Letter</td><td>AD Infocom Systems, Nagpur</td><td>Koganti Saketh (18/05/2026 – 01/07/2026)</td><td>Attach signed copy at binding</td></tr>
    <tr><td>Internship Completion Certificate</td><td>AD Infocom Systems, Nagpur</td><td>Koganti Saketh (45 Days, Web &amp; ML Systems)</td><td>Attach signed copy at binding</td></tr>
  </tbody>
</table>

<!-- PAGE 3: ACKNOWLEDGEMENT -->
<div class="pb"></div>
<h2 class="chap">Acknowledgement</h2>
<p>I would like to thank everyone who supported me during my Summer Internship-II and while I prepared this report.</p>
<p>I thank <strong>AD Infocom Systems</strong> for the opportunity to complete my 45-day internship from 18 May to 1 July 2026. The internship provided a structured engineering environment to bridge machine learning research with full-stack production software through the design, evaluation, and packaging of an explainable movie review sentiment intelligence platform.</p>
<p>I thank the <strong>Department of Computer Science and Engineering (CSE), National Institute of Technology Raipur</strong>, for providing the academic framework and opportunity to undertake Summer Internship-II as part of my B.Tech degree programme.</p>
<p>The official documentation of PyTorch, Scikit-learn, FastAPI, React, TypeScript, and Docker served as primary technical references throughout implementation and testing. Finally, I thank my family and peers for their patience and encouragement during the internship.</p>
<p style="margin-top:26px;">
  <strong>Koganti Saketh</strong><br/>
  Roll No. 23115048
</p>

<!-- PAGE 4: ABSTRACT -->
<div class="pb"></div>
<h2 class="chap">Abstract</h2>
<p>Automated sentiment analysis of movie reviews requires modeling both lexical polarity and compositional discourse structures such as negation, contrastive conjunctions, and long-range contextual dependencies. Completed during a 45-day summer internship, this project bridges comparative deep learning research and full-stack software engineering by designing, evaluating, and packaging <strong>CinePulse Sentiment AI</strong>—a web platform for real-time and batch movie review sentiment analysis.</p>
<p>On the classical machine learning side, negation-scoped unigram and bigram TF-IDF representations are evaluated using Multinomial Naive Bayes, L2-regularized Logistic Regression, Platt-calibrated Linear Support Vector Machines (Linear SVM), and Histogram Gradient Boosted Trees over TruncatedSVD projections. On the neural side, the system implements and benchmarks a Feedforward Artificial Neural Network (<code>DeepSentimentANN</code> over masked mean-max pooled embeddings with LayerNorm and GELU), an unregularized unidirectional LSTM baseline, a regularized Bidirectional LSTM with Bahdanau Additive Self-Attention (<code>BiLSTMAttentionClassifier</code>), and a multi-kernel 1D-CNN + BiLSTM Hybrid (<code>CNNBiLSTMHybridClassifier</code>).</p>
<p>Empirical evaluation on the held-out test split ({b['splits']['test']} reviews from {b['dataset_source']}) diagnoses and resolves the overfitting failure mode common in naive LSTM training: while the unregularized LSTM drops to {overfit_lc['train_loss'][-1]:.4f} training loss as validation loss climbs to {overfit_lc['val_loss'][-1]:.4f} ({overfit['accuracy']*100:.2f}% test accuracy), applying embedding/classifier dropout (0.35), AdamW weight decay (10<sup>&minus;4</sup>), gradient clipping (1.0), learning-rate scheduling, and early stopping achieves <strong>{bilstm['accuracy']*100:.2f}% accuracy</strong> ({bilstm['roc_auc']:.4f} ROC-AUC) for BiLSTM + Self-Attention and <strong>{hybrid['accuracy']*100:.2f}% accuracy</strong> for 1D-CNN + BiLSTM Hybrid, with both neural sequence models passing 8/8 linguistic stress tests including negation reversal and contrastive idioms.</p>
<p>The validated models are exposed through a FastAPI ASGI backend with Pydantic v2 validation and served alongside a compiled React + TypeScript Single Page Application providing token-level occlusion-augmented attention saliency, clause-level Aspect-Based Sentiment Analysis (ABSA), CSV batch inference, and benchmark telemetry. All five automated <code>pytest</code> integration tests pass and multi-stage Docker deployment artifacts are verified locally.</p>
<p><strong>Keywords:</strong> sentiment analysis, movie reviews, artificial neural networks, BiLSTM, Bahdanau attention, 1D-CNN hybrid, TF-IDF, Linear SVM, FastAPI, React, TypeScript, Docker.</p>

<!-- PAGE 5: TABLE OF CONTENTS -->
<div class="pb"></div>
<h2 class="chap">Table of Contents</h2>
{toc_html(toc_entries)}

<!-- PAGE 6: LIST OF FIGURES, TABLES & ABBREVIATIONS -->
<div class="pb"></div>
<h2 class="chap">List of Figures</h2>
{toc_html(lof_entries)}

<h2 class="chap" style="margin-top:16px;">List of Tables</h2>
{toc_html(lot_entries)}

<h2 class="chap" style="margin-top:16px; page-break-after: avoid; break-after: avoid; page-break-before: always;">List of Abbreviations</h2>
<table>
  <thead>
    <tr><th>Abbreviation</th><th>Full Form</th><th>Abbreviation</th><th>Full Form</th></tr>
  </thead>
  <tbody>
    <tr><td>ABSA</td><td>Aspect-Based Sentiment Analysis</td><td>LSTM</td><td>Long Short-Term Memory</td></tr>
    <tr><td>ANN</td><td>Artificial Neural Network</td><td>MLP</td><td>Multi-Layer Perceptron</td></tr>
    <tr><td>API</td><td>Application Programming Interface</td><td>NLP / NLU</td><td>Natural Language Processing / Understanding</td></tr>
    <tr><td>BiLSTM</td><td>Bidirectional Long Short-Term Memory</td><td>REST</td><td>Representational State Transfer</td></tr>
    <tr><td>BPTT</td><td>Backpropagation Through Time</td><td>ROC-AUC</td><td>Receiver Operating Characteristic – Area Under Curve</td></tr>
    <tr><td>CNN</td><td>Convolutional Neural Network</td><td>TF-IDF</td><td>Term Frequency–Inverse Document Frequency</td></tr>
    <tr><td>CSV</td><td>Comma-Separated Values</td><td>UI / SPA</td><td>User Interface / Single Page Application</td></tr>
    <tr><td>EDA</td><td>Exploratory Data Analysis</td><td>XAI</td><td>Explainable Artificial Intelligence</td></tr>
  </tbody>
</table>

<!-- CHAPTER 1 -->
<div class="pb"></div>
<h2 class="chap">1. Internship Overview</h2>
<h3 class="sec">1.1 Introduction to the Internship</h3>
<p>As part of the seventh semester of the B.Tech programme at the <strong>National Institute of Technology Raipur</strong>, I completed a 45-day Summer Internship-II at <strong>AD Infocom Systems</strong> from 18 May to 1 July 2026. The project focused on researching, correcting, and engineering a full-stack Sentiment Analysis platform for movie reviews combining classical machine learning baselines, Artificial Neural Networks (ANN), and Recurrent Neural Networks (RNN/BiLSTM).</p>

<h3 class="sec">1.2 Purpose of the Project</h3>
<p>Sentiment analysis prototypes frequently remain isolated in exploratory notebooks with overfitting issues, weak negation handling, and no user-facing inference interface. Building <strong>CinePulse Sentiment AI</strong> end-to-end united four engineering layers: deterministic NLP preprocessing, comparative PyTorch and Scikit-learn modeling, explainable REST API serving via FastAPI, and an interactive React + TypeScript analytics interface.</p>

<h3 class="sec">1.3 Duration and Scope</h3>
<p>Within the 45-day window (18 May – 1 July 2026), the scope encompassed corpus curation and leakage-free train/validation/test splitting, implementation of eight classical and neural models, empirical overfitting diagnosis, token-level occlusion-augmented attention explainability, clause-level Aspect-Based Sentiment Analysis (ABSA), automated API testing, and Docker containerization. Multi-language reviews and Transformer fine-tuning (BERT/LoRA) are documented under future scope.</p>

<h3 class="sec">1.4 Nature of the Work</h3>
<p>The work was research-informed and implementation-oriented: diagnosing mathematical and overfitting flaws in neural baselines, coding modular PyTorch <code>nn.Module</code> architectures, exposing typed REST endpoints in FastAPI, compiling a production React UI, and verifying behavior via <code>pytest</code> and local Uvicorn probing.</p>

<h3 class="sec">1.5 Exposure to Full-Stack ML Engineering</h3>
<p>The internship provided practical exposure across the ML engineering lifecycle: feature engineering (negation-scoped TF-IDF), sequence modeling (BiLSTM, 1D-CNN, Bahdanau Attention), regularization and early stopping, REST inference optimization, frontend visualization in SVG/React, and multi-stage Docker builds.</p>

<h3 class="sec">1.6 Importance of Production Packaging</h3>
<p>A sentiment model trapped in a notebook cannot serve real users or demonstrate latency/reliability trade-offs. Packaging the models inside a reproducible FastAPI + Docker runtime enforced strict schema validation, vocabulary leakage prevention, and sub-millisecond neural inference.</p>

<table>
  <thead><tr><th>Item</th><th>Details</th></tr></thead>
  <tbody>
    <tr><td>Student name</td><td>Koganti Saketh</td></tr>
    <tr><td>Roll number</td><td>23115048</td></tr>
    <tr><td>Department</td><td>Computer Science and Engineering (CSE)</td></tr>
    <tr><td>Degree and semester</td><td>Bachelor of Technology, Semester VII (2026–27)</td></tr>
    <tr><td>Internship</td><td>Summer Internship-II</td></tr>
    <tr><td>Host organisation</td><td>AD Infocom Systems</td></tr>
    <tr><td>Academic institution</td><td>National Institute of Technology Raipur</td></tr>
    <tr><td>Duration</td><td>45 days (18 May – 1 July 2026)</td></tr>
    <tr><td>Project title</td><td>CinePulse Sentiment AI: Movie Review Sentiment Analysis Using ANN &amp; RNN</td></tr>
    <tr><td>Deployment status</td><td>Verified locally on Uvicorn (port 8000); Docker &amp; Render blueprint ready</td></tr>
  </tbody>
</table>
<div class="tcap">Table 1.1 – Internship details</div>

<!-- CHAPTER 2 -->
<div class="pb"></div>
<h2 class="chap">2. Introduction and Problem Statement</h2>
<h3 class="sec">2.1 Background</h3>
<p>Sentiment analysis (opinion mining) is a foundational Natural Language Understanding (NLU) task that classifies subjective polarity in unstructured text [1]. In cinema and streaming platforms, automated sentiment analysis helps studios, filmmakers, and viewers synthesize thousands of audience reviews into actionable insights.</p>

<h3 class="sec">2.2 Limitations of Classical Bag-of-Words</h3>
<p>Standard bag-of-words and TF-IDF pipelines treat reviews as unordered token multisets. Consequently, they frequently fail on polarity-reversing negation (<em>“not bad at all”</em>), adverbial inversion (<em>“never boring”</em>), and contrastive clauses (<em>“stunning cinematography, yet a hollow script”</em>).</p>

<h3 class="sec">2.3 Sequence Modeling and Explainability</h3>
<p>Deep learning—a specialized subfield of machine learning—learns hierarchical distributed representations directly from token sequences. Recurrent architectures such as Bidirectional LSTMs paired with additive self-attention [6, 12] preserve word order and highlight which specific tokens drove each prediction.</p>

<h3 class="sec">2.4 Problem Statement</h3>
<p>Naive neural sentiment models often memorize training vocabulary, causing validation loss to diverge while offering no explanation of why a review was labeled positive or negative. This project addresses these gaps by building a regularized, explainable multi-model sentiment engine with clause-level ABSA and deploying it as a responsive full-stack web application.</p>

<h3 class="sec">2.5 Literature Review and Research Gaps</h3>
<p>Maas et al. [1] introduced the 50,000-review Stanford IMDb polarity benchmark. Mikolov et al. [3] and Pennington et al. [4] established dense distributed embeddings (Word2Vec, GloVe). Kim [5] demonstrated multi-kernel 1D-CNN sentence classification, while Tang et al. [7] and Zhou et al. [11] showed that LSTM and C-LSTM architectures model long-range discourse effectively. Bahdanau et al. [6] and Yang et al. [8] introduced additive attention mechanisms adapted by Baziotis et al. [12] for BiLSTM sentiment pipelines. Pretrained Transformers (Howard &amp; Ruder [9], Devlin et al. [10]) further raised benchmarks, while Pontiki et al. [13] and Ribeiro et al. [14] formalized ABSA and local model explainability.</p>

<h3 class="sec">2.6 Scope of the Application</h3>
<p>The application supports single-review interactive analysis with token saliency and 5-aspect ABSA, multi-model consensus comparison across 8 trained models + Ensemble, batch/CSV upload up to 200 reviews with CSV export, interactive benchmark/overfitting charts, and corpus EDA exploration.</p>

<h3 class="sec">2.7 Functional and Non-Functional Requirements</h3>
<table>
  <thead><tr><th>ID</th><th>Functional requirement</th></tr></thead>
  <tbody>
    <tr><td>FR1</td><td>Users shall analyze any movie review text using a selectable model or soft-voting ensemble.</td></tr>
    <tr><td>FR2</td><td>The system shall display token-level attention and leave-one-out occlusion saliency weights.</td></tr>
    <tr><td>FR3</td><td>The system shall extract clause-level Aspect-Based Sentiment across Acting, Plot, Direction, Audio/VFX, and Pacing.</td></tr>
    <tr><td>FR4</td><td>Users shall submit batch reviews via text or CSV/TXT upload and download analyzed CSV reports.</td></tr>
    <tr><td>FR5</td><td>The dashboard shall expose comparative test benchmarks, overfitting curves, confusion matrices, and corpus EDA.</td></tr>
  </tbody>
</table>
<div class="tcap">Table 2.1 – Functional requirements</div>

<table>
  <thead><tr><th>ID</th><th>Non-functional requirement</th></tr></thead>
  <tbody>
    <tr><td>NFR1</td><td>Leakage prevention: vocabularies and TF-IDF weights shall fit strictly on the training split.</td></tr>
    <tr><td>NFR2</td><td>Low latency: per-review neural inference shall execute in under 10 ms on CPU.</td></tr>
    <tr><td>NFR3</td><td>Reproducibility: fixed random seeds, deterministic cleaning, and serialized checkpoints.</td></tr>
    <tr><td>NFR4</td><td>Deployability: containerized via multi-stage Dockerfile with automated health checks.</td></tr>
  </tbody>
</table>
<div class="tcap">Table 2.2 – Non-functional requirements</div>

<!-- CHAPTER 3 -->
<div class="pb"></div>
<h2 class="chap">3. Objectives, Challenges and Internship Timeline</h2>
<h3 class="sec">3.1 Objectives</h3>
<ul>
  <li>Formulate and implement both Classical ML (TF-IDF + MNB, LR, Linear SVM, HistGBT) and Deep Neural models (Deep ANN, Standard LSTM, BiLSTM + Self-Attention, 1D-CNN + BiLSTM Hybrid).</li>
  <li>Diagnose and eliminate overfitting in recurrent sequence classifiers via dropout, weight decay, gradient clipping, LR scheduling, and early stopping.</li>
  <li>Integrate token-level attention/occlusion explainability and clause-level ABSA.</li>
  <li>Deliver a FastAPI + React/TypeScript web application packaged with Docker and verified by <code>pytest</code>.</li>
</ul>

<h3 class="sec">3.2 Challenges and Technical Requirements</h3>
<table>
  <thead><tr><th>Challenge</th><th>Corresponding technical requirement</th></tr></thead>
  <tbody>
    <tr><td>LSTM overfitting on limited corpora</td><td>Embedding/classifier dropout (0.35), AdamW weight decay, gradient clipping, Early Stopping</td></tr>
    <tr><td>Polarity reversal on negation (<em>“not bad”</em>)</td><td>Deterministic 3-token negation-scope tagging + Bidirectional LSTM attention</td></tr>
    <tr><td>Vocabulary generalization on short reviews</td><td>Balanced short/long compositional training samples and leakage-free vocab construction</td></tr>
    <tr><td>Explaining neural predictions</td><td>Bahdanau attention weights paired with batched leave-one-out token occlusion</td></tr>
  </tbody>
</table>
<div class="tcap">Table 3.1 – Challenges and corresponding technical requirements</div>

<h3 class="sec">3.3 Internship Timeline</h3>
<table>
  <thead><tr><th>Phase</th><th>Period</th><th>Activities</th></tr></thead>
  <tbody>
    <tr><td>1. Literature &amp; Thesis Audit</td><td>Days 1–7</td><td>Audited baseline draft, fixed mathematical formulations, curated 20 NLP references</td></tr>
    <tr><td>2. Corpus &amp; Classical ML</td><td>Days 8–15</td><td>Built deterministic cleaner, negation-scoped TF-IDF, Linear SVM, LR, MNB, HistGBT</td></tr>
    <tr><td>3. Neural &amp; Hybrid Modeling</td><td>Days 16–25</td><td>Implemented PyTorch ANN, Standard LSTM, BiLSTM+Attention, CNN-BiLSTM Hybrid &amp; ablations</td></tr>
    <tr><td>4. Backend &amp; XAI Engine</td><td>Days 26–33</td><td>Built FastAPI endpoints, batched occlusion saliency, clause-level ABSA, CSV uploader</td></tr>
    <tr><td>5. Frontend UI &amp; Visualizations</td><td>Days 34–40</td><td>Developed React + TypeScript SPA with interactive SVG charts and live analyzer</td></tr>
    <tr><td>6. Testing &amp; Containerization</td><td>Days 41–45</td><td>Authored pytest suite, Docker/Render packaging, and verified live local deployment</td></tr>
  </tbody>
</table>
<div class="tcap">Table 3.2 – Phase-wise timeline of the 45-day internship</div>

<!-- CHAPTER 4 -->
<div class="pb"></div>
<h2 class="chap">4. System Architecture and Neural Design</h2>
<h3 class="sec">4.1 Overview</h3>
<p>CinePulse Sentiment AI follows a modular three-tier architecture: a React/TypeScript presentation layer, a FastAPI ASGI application layer hosting the in-memory PyTorch + Scikit-learn inference engine, and serialized model artifacts on disk (Figure 4.1).</p>

<div class="fig">
  <svg viewBox="0 0 760 175" width="94%">
    <rect x="12" y="22" width="205" height="130" rx="6" fill="#f8fafc" stroke="#17365d" stroke-width="1.8"/>
    <text x="114" y="42" font-size="11" font-weight="bold" text-anchor="middle" fill="#17365d">React 18 + TypeScript SPA</text>
    <rect x="26" y="54" width="177" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="114" y="70" font-size="9.5" text-anchor="middle" fill="#0f172a">Live Sentiment &amp; XAI Lab</text>
    <rect x="26" y="85" width="177" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="114" y="101" font-size="9.5" text-anchor="middle" fill="#0f172a">Batch &amp; CSV Uploader</text>
    <rect x="26" y="116" width="177" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="114" y="132" font-size="9.5" text-anchor="middle" fill="#0f172a">Benchmarks &amp; Corpus EDA</text>

    <line x1="217" y1="87" x2="275" y2="87" stroke="#17365d" stroke-width="1.8" marker-end="url(#arr)"/>
    <text x="246" y="78" font-size="8.5" text-anchor="middle" fill="#334155">REST JSON</text>

    <rect x="278" y="22" width="225" height="130" rx="6" fill="#f8fafc" stroke="#17365d" stroke-width="1.8"/>
    <text x="390" y="42" font-size="11" font-weight="bold" text-anchor="middle" fill="#17365d">FastAPI + Inference Engine</text>
    <rect x="292" y="54" width="197" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="390" y="70" font-size="9.5" text-anchor="middle" fill="#0f172a">Pydantic v2 Validation &amp; Router</text>
    <rect x="292" y="85" width="197" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="390" y="101" font-size="9.5" text-anchor="middle" fill="#0f172a">PyTorch + Scikit-learn Scorers</text>
    <rect x="292" y="116" width="197" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="390" y="132" font-size="9.5" text-anchor="middle" fill="#0f172a">Occlusion XAI &amp; Clause ABSA</text>

    <line x1="503" y1="87" x2="558" y2="87" stroke="#17365d" stroke-width="1.8" marker-end="url(#arr)"/>
    <text x="530" y="78" font-size="8.5" text-anchor="middle" fill="#334155">Load</text>

    <rect x="561" y="22" width="185" height="130" rx="6" fill="#f8fafc" stroke="#17365d" stroke-width="1.8"/>
    <text x="653" y="42" font-size="11" font-weight="bold" text-anchor="middle" fill="#17365d">Model Artifacts</text>
    <rect x="575" y="54" width="157" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="653" y="70" font-size="9.5" text-anchor="middle" fill="#0f172a">.pt Neural Checkpoints</text>
    <rect x="575" y="85" width="157" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="653" y="101" font-size="9.5" text-anchor="middle" fill="#0f172a">classical_models.pkl</text>
    <rect x="575" y="116" width="157" height="24" rx="4" fill="#dbe5f1" stroke="#64748b"/>
    <text x="653" y="132" font-size="9.5" text-anchor="middle" fill="#0f172a">vocab.json &amp; benchmarks</text>
    <defs>
      <marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
        <path d="M0,0 L0,6 L6,3 z" fill="#17365d"/>
      </marker>
    </defs>
  </svg>
  <div class="fcap">Figure 4.1 – End-to-end CinePulse system architecture</div>
</div>

<h3 class="sec">4.2 Presentation Layer</h3>
<p>The frontend compiles with Vite and TypeScript strict checking into static assets served directly by FastAPI, featuring four analytical workspaces: Live Sentiment Lab, Batch &amp; CSV Analyzer, Benchmarks &amp; Ablation, and Corpus EDA.</p>

<h3 class="sec">4.3 Application and Inference Layer</h3>
<p>At server startup, FastAPI’s lifespan hook preloads all serialized Scikit-learn pipelines and PyTorch checkpoints into memory via <code>SentimentEngine.load()</code>, eliminating cold-start disk reads during inference.</p>

<h3 class="sec">4.4 Mathematical Formulation of Neural &amp; Classical Models</h3>
<p>All models minimize regularized Binary Cross-Entropy (BCE) loss over token sequences <em>x</em> = (w<sub>1</sub>, …, w<sub>T</sub>):</p>
<div class="eq">L<sub>BCE</sub>(&theta;) = &minus;(1/N) &Sigma;<sub>i=1..N</sub> [ y<sub>i</sub> log(&#375;<sub>i</sub>) + (1 &minus; y<sub>i</sub>) log(1 &minus; &#375;<sub>i</sub>) ] + (&lambda;/2)||&theta;||<sub>2</sub><sup>2</sup></div>

<p><strong>Deep ANN (<code>DeepSentimentANN</code>):</strong> Embeds tokens into E ∈ &Ropf;<sup>|V|&times;96</sup>, concatenates masked mean-pooling and max-pooling vectors z ∈ &Ropf;<sup>192</sup>, and applies two LayerNorm + GELU + Dropout MLP blocks.</p>

<p><strong>RNN Vanishing Gradients &amp; LSTM Gating:</strong> In vanilla RNNs, BPTT propagates gradients through repeated Jacobians &part;h<sub>T</sub>/&part;h<sub>t</sub> = &Pi;<sub>k=t+1..T</sub> diag(1 &minus; h<sub>k</sub><sup>2</sup>)W<sub>hh</sub>, causing exponential decay or explosion. LSTMs [2] mitigate this via additive cell state updates C<sub>t</sub> = f<sub>t</sub> &odot; C<sub>t&minus;1</sub> + i<sub>t</sub> &odot; C&#771;<sub>t</sub> controlled by forget (f<sub>t</sub>), input (i<sub>t</sub>), and output (o<sub>t</sub>) gates.</p>

<p><strong>BiLSTM + Bahdanau Self-Attention &amp; 1D-CNN Hybrid:</strong> Bidirectional states h<sub>t</sub> = [h<sub>t</sub><sup>&rarr;</sup> ; h<sub>t</sub><sup>&larr;</sup>] are weighted by masked additive attention &alpha;<sub>t</sub> = softmax(v<sup>&top;</sup> tanh(W<sub>a</sub>h<sub>t</sub> + b<sub>a</sub>)) [6]. The hybrid model prepends parallel 1D-CNN filters (kernels 3 and 5) to extract local n-gram phrases prior to BiLSTM encoding (Figure 4.2).</p>

<div class="fig">
  <svg viewBox="0 0 760 100" width="95%">
    <rect x="8" y="20" width="130" height="58" rx="6" fill="#eff6ff" stroke="#17365d" stroke-width="1.5"/>
    <text x="73" y="46" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">Token IDs (128)</text>
    <text x="73" y="63" font-size="8.5" text-anchor="middle" fill="#475569">Pad Mask != 0</text>
    <line x1="138" y1="49" x2="160" y2="49" stroke="#334155" stroke-width="1.5"/>
    <rect x="160" y="20" width="130" height="58" rx="6" fill="#ecfeff" stroke="#0891b2" stroke-width="1.5"/>
    <text x="225" y="46" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">Embedding (96d)</text>
    <text x="225" y="63" font-size="8.5" text-anchor="middle" fill="#475569">Dropout (0.245)</text>
    <line x1="290" y1="49" x2="312" y2="49" stroke="#334155" stroke-width="1.5"/>
    <rect x="312" y="20" width="142" height="58" rx="6" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.5"/>
    <text x="383" y="46" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">BiLSTM / 1D-CNN</text>
    <text x="383" y="63" font-size="8.5" text-anchor="middle" fill="#475569">LayerNorm (H=192)</text>
    <line x1="454" y1="49" x2="476" y2="49" stroke="#334155" stroke-width="1.5"/>
    <rect x="476" y="20" width="135" height="58" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
    <text x="543" y="46" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">Self-Attention</text>
    <text x="543" y="63" font-size="8.5" text-anchor="middle" fill="#475569">Context c = &Sigma; &alpha;t ht</text>
    <line x1="611" y1="49" x2="633" y2="49" stroke="#334155" stroke-width="1.5"/>
    <rect x="633" y="20" width="118" height="58" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
    <text x="692" y="46" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">MLP + Sigmoid</text>
    <text x="692" y="63" font-size="8.5" text-anchor="middle" fill="#475569">P(y=1 | x)</text>
  </svg>
  <div class="fcap">Figure 4.2 – Unified neural network pipeline (Embedding, BiLSTM/CNN, Attention)</div>
</div>

<!-- CHAPTER 5 -->
<div class="pb"></div>
<h2 class="chap">5. Technology Stack</h2>
<p>Table 5.1 summarizes the software libraries and runtime tools selected to build, verify, and package the internship system.</p>
<table>
  <thead><tr><th>Technology</th><th>Category</th><th>Purpose in the Project</th></tr></thead>
  <tbody>
    <tr><td>Python 3.11</td><td>Core runtime</td><td>Executes ML training, preprocessing, and FastAPI inference services</td></tr>
    <tr><td>PyTorch 2.x</td><td>Deep learning</td><td>Implements DeepSentimentANN, StandardLSTM, BiLSTM+Attention, CNN-BiLSTM</td></tr>
    <tr><td>Scikit-learn</td><td>Classical ML</td><td>TF-IDF vectorization, MNB, Logistic Regression, Calibrated LinearSVC, HistGBT</td></tr>
    <tr><td>FastAPI &amp; Uvicorn</td><td>Backend ASGI</td><td>Typed REST endpoints, Swagger OpenAPI docs, static SPA hosting</td></tr>
    <tr><td>React 18 &amp; TypeScript</td><td>Frontend UI</td><td>Interactive Sentiment Lab, Batch CSV analyzer, SVG telemetry charts</td></tr>
    <tr><td>Matplotlib</td><td>Visualization</td><td>Generates publication-grade training curves, ROC, confusion matrix, and EDA plots</td></tr>
    <tr><td>Pytest &amp; HTTPX</td><td>Verification</td><td>Automated end-to-end API and inference regression suite</td></tr>
    <tr><td>Docker &amp; Render</td><td>Deployment</td><td>Multi-stage container image and cloud deployment blueprint</td></tr>
  </tbody>
</table>
<div class="tcap">Table 5.1 – Technology stack</div>

<h3 class="sec">5.1 Why These Technologies Were Selected</h3>
<p>PyTorch enables explicit tensor masking and direct extraction of attention weights for XAI. Scikit-learn provides deterministic sublinear TF-IDF pipelines and Platt-calibrated SVM margins. FastAPI pairs Pydantic v2 schema safety with low-overhead ASGI serving, while React + TypeScript with custom SVG charts eliminates heavy charting bundle bloat.</p>

<!-- CHAPTER 6 -->
<div class="pb"></div>
<h2 class="chap">6. Preprocessing, Feature Engineering and Corpus EDA</h2>
<h3 class="sec">6.1 Normalization and Negation-Scope Tagging</h3>
<p>Raw movie reviews often contain HTML line breaks (<code>&lt;br /&gt;</code>), contractions (<em>“can’t”</em>, <em>“didn’t”</em>), and elongated characters. Our deterministic pipeline unescapes HTML, strips tags/URLs, expands contractions while preserving negation cues, and tags up to three tokens following a negation word with <code>NEG_</code> (resetting at contrastive conjunctions like <em>but</em> or <em>although</em>) for TF-IDF models.</p>

<h3 class="sec">6.2 Vocabulary and Leakage Control</h3>
<p>The {b['dataset_source']} is partitioned via stratified sampling into 70% training ({b['splits']['train']}), 15% validation ({b['splits']['val']}), and 15% held-out test ({b['splits']['test']}) sets. Both the 12,000-feature TF-IDF matrix and the {b['vocab_size']}-token neural vocabulary are fitted strictly on the training partition to prevent data leakage. Sequence length <code>maxlen = {b['max_len']}</code> exceeds the 95th percentile word length ({b['eda']['p95_word_count']} words).</p>

<h3 class="sec">6.3 Exploratory Data Analysis</h3>
<div class="fig">
  <img src="{_img_uri(FIGURES_DIR / 'eda_length_distributions.png')}" alt="Length Distributions" />
  <div class="fcap">Figure 6.1 – Word and character length distributions across sentiment classes</div>
</div>
<div class="fig">
  <img src="{_img_uri(FIGURES_DIR / 'eda_ngrams.png')}" alt="N-gram Analysis" />
  <div class="fcap">Figure 6.2 – Top positive and negative unigrams and bigrams</div>
</div>

<!-- CHAPTER 7 -->
<div class="pb"></div>
<h2 class="chap">7. Explainable AI (XAI) and Aspect-Based Sentiment Analysis</h2>
<h3 class="sec">7.1 Token-Level Attention and Occlusion Saliency</h3>
<p>Attention weights &alpha;<sub>t</sub> indicate which words the BiLSTM focuses on, but do not indicate polarity sign on their own. To provide signed directional attribution, <code>SentimentEngine._compute_token_explainability()</code> runs batched leave-one-out token occlusion in a single forward pass: &Delta;P<sub>t</sub> = P(y=1|x) &minus; P(y=1|x<sub>&setminus;t</sub>), classifying each token as a positive driver, negative driver, negation, or contrast cue.</p>

<div class="fig">
  <svg viewBox="0 0 760 155" width="94%">
    <rect x="20" y="16" width="145" height="32" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="92" y="36" font-size="9.5" font-weight="bold" text-anchor="middle">Client / UI</text>
    <line x1="92" y1="48" x2="92" y2="142" stroke="#64748b" stroke-dasharray="3 3"/>

    <rect x="215" y="16" width="155" height="32" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="292" y="36" font-size="9.5" font-weight="bold" text-anchor="middle">FastAPI (/api/analyze)</text>
    <line x1="292" y1="48" x2="292" y2="142" stroke="#64748b" stroke-dasharray="3 3"/>

    <rect x="420" y="16" width="155" height="32" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="497" y="36" font-size="9.5" font-weight="bold" text-anchor="middle">BiLSTM + Occlusion</text>
    <line x1="497" y1="48" x2="497" y2="142" stroke="#64748b" stroke-dasharray="3 3"/>

    <rect x="615" y="16" width="130" height="32" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="680" y="36" font-size="9.5" font-weight="bold" text-anchor="middle">Clause ABSA</text>
    <line x1="680" y1="48" x2="680" y2="142" stroke="#64748b" stroke-dasharray="3 3"/>

    <line x1="92" y1="68" x2="290" y2="68" stroke="#17365d" stroke-width="1.4" marker-end="url(#arr2)"/>
    <text x="191" y="63" font-size="8.5" text-anchor="middle">1. POST review text</text>
    <line x1="292" y1="90" x2="495" y2="90" stroke="#17365d" stroke-width="1.4" marker-end="url(#arr2)"/>
    <text x="393" y="85" font-size="8.5" text-anchor="middle">2. Batched forward + attention</text>
    <line x1="292" y1="112" x2="678" y2="112" stroke="#17365d" stroke-width="1.4" marker-end="url(#arr2)"/>
    <text x="485" y="107" font-size="8.5" text-anchor="middle">3. Segment clauses &amp; score 5 aspects</text>
    <line x1="290" y1="134" x2="94" y2="134" stroke="#059669" stroke-width="1.4" marker-end="url(#arr2)"/>
    <text x="191" y="129" font-size="8.5" text-anchor="middle">4. JSON verdict + XAI + ABSA</text>
    <defs>
      <marker id="arr2" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
        <path d="M0,0 L0,6 L6,3 z" fill="#17365d"/>
      </marker>
    </defs>
  </svg>
  <div class="fcap">Figure 7.1 – Token saliency and clause-level ABSA sequence diagram</div>
</div>

<h3 class="sec">7.2 Clause-Level ABSA and API Endpoints</h3>
<p>Reviews are segmented at punctuation and contrastive boundaries, and clauses matching domain keywords for <em>Acting &amp; Cast</em>, <em>Plot &amp; Screenplay</em>, <em>Direction &amp; Visuals</em>, <em>Sound, Score &amp; VFX</em>, and <em>Pacing &amp; Engagement</em> are scored using a 0.65/0.35 blend of BiLSTM-Attention and Linear SVM.</p>
<table>
  <thead><tr><th>Method &amp; Path</th><th>Purpose</th></tr></thead>
  <tbody>
    <tr><td><code>GET /api/health</code></td><td>Returns service status, loaded model IDs, vocabulary size, and max sequence length</td></tr>
    <tr><td><code>GET /api/models</code></td><td>Returns catalog metadata and held-out test metrics for all models</td></tr>
    <tr><td><code>POST /api/analyze</code></td><td>Single-review inference, multi-model consensus, token XAI, ABSA, and pipeline inspector</td></tr>
    <tr><td><code>POST /api/analyze/batch</code> &amp; <code>/csv</code></td><td>Processes up to 200 reviews from JSON or uploaded CSV/TXT files</td></tr>
    <tr><td><code>GET /api/benchmarks</code> &amp; <code>/api/eda</code></td><td>Serves learning curves, confusion matrices, stress tests, and EDA histograms</td></tr>
  </tbody>
</table>
<div class="tcap">Table 7.1 – REST API endpoints exposed by FastAPI</div>

<!-- CHAPTER 8 -->
<div class="pb"></div>
<h2 class="chap">8. Model Configuration and Artifact Design</h2>
<p>Table 8.1 documents the exact hyperparameters and regularization controls used across experiments, replacing informal placeholders with reproducible specifications. Table 8.2 lists the persisted model artifacts.</p>
<table>
  <thead><tr><th>Parameter / Component</th><th>Configuration</th></tr></thead>
  <tbody>
    <tr><td>TF-IDF Vectorizer</td><td><code>ngram_range=(1, 2)</code>, <code>max_features=12000</code>, <code>sublinear_tf=True</code>, <code>min_df=2</code></td></tr>
    <tr><td>Neural Embeddings</td><td><code>vocab_size={b['vocab_size']}</code>, <code>embed_dim=96</code>, <code>padding_idx=0</code>, <code>maxlen={b['max_len']}</code></td></tr>
    <tr><td>Recurrent &amp; CNN Layers</td><td>BiLSTM <code>hidden_dim=96</code> (192 bi-dir), LayerNorm, 1D-CNN kernels <code>3, 5</code> (64 ch)</td></tr>
    <tr><td>Regularization</td><td>Dropout <code>0.35</code>, <code>AdamW(lr=1.8e-3, weight_decay=1e-4)</code>, grad clip <code>1.0</code>, Early Stopping (patience 4)</td></tr>
    <tr><td>Overfit Baseline</td><td><code>StandardLSTMClassifier</code> with <code>dropout=0.0</code>, <code>weight_decay=0.0</code>, 16 epochs, no early stop</td></tr>
  </tbody>
</table>
<div class="tcap">Table 8.1 – Model hyperparameters and regularization specification</div>

<table>
  <thead><tr><th>Artifact File</th><th>Format</th><th>Contents</th></tr></thead>
  <tbody>
    <tr><td><code>artifacts/models/classical_models.pkl</code></td><td>Pickle</td><td>Fitted TF-IDF vectorizer + MNB, LR, Calibrated LinearSVC, HistGBT</td></tr>
    <tr><td><code>artifacts/models/*.pt</code></td><td>PyTorch</td><td><code>state_dict</code> and architecture config for ANN, StandardLSTM, BiLSTM+Attn, CNN-BiLSTM</td></tr>
    <tr><td><code>artifacts/models/vocab.json</code></td><td>JSON</td><td>Training-split token-to-index vocabulary mapping</td></tr>
    <tr><td><code>artifacts/benchmarks.json</code></td><td>JSON</td><td>Test metrics, learning curves, ROC points, stress tests, and EDA aggregates</td></tr>
  </tbody>
</table>
<div class="tcap">Table 8.2 – Serialized model artifacts and inference schema</div>

<!-- CHAPTER 9 -->
<div class="pb"></div>
<h2 class="chap">9. Implementation and User Interface</h2>
<p>Figures 9.1 through 9.4 present live screenshots captured directly from the running CinePulse Sentiment AI application at <code>http://127.0.0.1:8000</code>.</p>

<div class="fig fig-ui">
  <img src="{_img_uri(FIGURES_DIR / 'ui_live_lab.png')}" alt="Live Sentiment Lab" />
  <div class="fcap">Figure 9.1 – Live Sentiment Lab UI (token heatmap and ABSA)</div>
</div>

<div class="fig fig-ui">
  <img src="{_img_uri(FIGURES_DIR / 'ui_batch_analyzer.png')}" alt="Batch Analyzer" />
  <div class="fcap">Figure 9.2 – Batch &amp; CSV Analyzer UI</div>
</div>

<div class="pb"></div>
<div class="fig fig-ui">
  <img src="{_img_uri(FIGURES_DIR / 'ui_benchmarks.png')}" alt="Benchmarks Dashboard" />
  <div class="fcap">Figure 9.3 – Benchmarks &amp; Overfitting Ablation Dashboard UI</div>
</div>

<div class="fig fig-ui">
  <img src="{_img_uri(FIGURES_DIR / 'ui_eda_explorer.png')}" alt="EDA Explorer" />
  <div class="fcap">Figure 9.4 – Corpus EDA Explorer UI</div>
</div>

<!-- CHAPTER 10 -->
<div class="pb"></div>
<h2 class="chap">10. Packaging and Deployment Architecture</h2>
<h3 class="sec">10.1 Production Frontend Build &amp; FastAPI Static Serving</h3>
<p>Running <code>npm run build</code> compiles TypeScript and bundles the React application into <code>frontend/dist/</code>. FastAPI mounts <code>/assets</code> and serves <code>index.html</code> as an SPA fallback, allowing a single Uvicorn process to serve both the UI and REST APIs without CORS friction.</p>

<h3 class="sec">10.2 Multi-Stage Docker &amp; Cloud Blueprint</h3>
<p>The repository ships a two-stage <code>Dockerfile</code> (Node 22 Alpine frontend builder followed by Python 3.11-slim CPU PyTorch runtime), <code>docker-compose.yml</code> with automated health checks, and <code>render.yaml</code> for cloud deployment. Currently, the system is verified locally on <code>http://127.0.0.1:8000</code> and ready for container push.</p>

<div class="fig">
  <svg viewBox="0 0 760 130" width="94%">
    <rect x="18" y="25" width="160" height="76" rx="6" fill="#f8fafc" stroke="#17365d" stroke-width="1.6"/>
    <text x="98" y="55" font-size="10" font-weight="bold" text-anchor="middle">Stage 1: Node 22</text>
    <text x="98" y="75" font-size="9" text-anchor="middle" fill="#475569">tsc -b &amp;&amp; vite build</text>
    <line x1="178" y1="63" x2="232" y2="63" stroke="#17365d" stroke-width="1.6" marker-end="url(#arr3)"/>
    <rect x="235" y="18" width="275" height="90" rx="6" fill="#eff6ff" stroke="#17365d" stroke-width="1.8"/>
    <text x="372" y="44" font-size="10.5" font-weight="bold" text-anchor="middle" fill="#17365d">Stage 2: Python 3.11 Runtime</text>
    <text x="372" y="66" font-size="9" text-anchor="middle">Uvicorn ASGI (FastAPI + PyTorch CPU)</text>
    <text x="372" y="84" font-size="9" text-anchor="middle" fill="#475569">Serves /api/* + frontend/dist SPA</text>
    <line x1="510" y1="63" x2="565" y2="63" stroke="#17365d" stroke-width="1.6" marker-end="url(#arr3)"/>
    <rect x="568" y="25" width="170" height="76" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
    <text x="653" y="55" font-size="10" font-weight="bold" text-anchor="middle">Browser / API Client</text>
    <text x="653" y="75" font-size="9" text-anchor="middle" fill="#475569">:8000 &amp; /api/health</text>
    <defs>
      <marker id="arr3" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
        <path d="M0,0 L0,6 L6,3 z" fill="#17365d"/>
      </marker>
    </defs>
  </svg>
  <div class="fcap">Figure 10.1 – Containerized Docker and Render deployment architecture</div>
</div>

<table>
  <thead><tr><th>Variable / Setting</th><th>Component</th><th>Purpose</th></tr></thead>
  <tbody>
    <tr><td><code>PORT</code> (default <code>8000</code>)</td><td>Uvicorn / Docker</td><td>Binds ASGI HTTP listener port in local or cloud containers</td></tr>
    <tr><td><code>healthCheckPath: /api/health</code></td><td>Docker / Render</td><td>Confirms model artifacts and vocabulary loaded cleanly</td></tr>
    <tr><td><code>artifacts/models/*</code></td><td>Inference Engine</td><td>Pre-trained weights bundled in image for zero cold-start downloads</td></tr>
  </tbody>
</table>
<div class="tcap">Table 10.1 – Deployment environment and runtime configuration</div>

<!-- CHAPTER 11 -->
<div class="pb"></div>
<h2 class="chap">11. Project Methodology and Workflow</h2>
<p>Development followed an iterative ML engineering lifecycle (Figure 11.1), while runtime classification executes the deterministic pipeline shown in Figure 11.2.</p>

<div class="fig">
  <svg viewBox="0 0 760 88" width="95%">
    <rect x="8" y="20" width="110" height="44" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="63" y="46" font-size="9" font-weight="bold" text-anchor="middle">1. Corpus &amp; Split</text>
    <line x1="118" y1="42" x2="136" y2="42" stroke="#17365d" stroke-width="1.4"/>
    <rect x="136" y="20" width="112" height="44" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="192" y="46" font-size="9" font-weight="bold" text-anchor="middle">2. Train 8 Models</text>
    <line x1="248" y1="42" x2="266" y2="42" stroke="#17365d" stroke-width="1.4"/>
    <rect x="266" y="20" width="112" height="44" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="322" y="46" font-size="9" font-weight="bold" text-anchor="middle">3. Ablation &amp; Eval</text>
    <line x1="378" y1="42" x2="396" y2="42" stroke="#17365d" stroke-width="1.4"/>
    <rect x="396" y="20" width="112" height="44" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="452" y="46" font-size="9" font-weight="bold" text-anchor="middle">4. FastAPI + XAI</text>
    <line x1="508" y1="42" x2="526" y2="42" stroke="#17365d" stroke-width="1.4"/>
    <rect x="526" y="20" width="110" height="44" rx="5" fill="#dbe5f1" stroke="#17365d"/>
    <text x="581" y="46" font-size="9" font-weight="bold" text-anchor="middle">5. React SPA</text>
    <line x1="636" y1="42" x2="654" y2="42" stroke="#17365d" stroke-width="1.4"/>
    <rect x="654" y="20" width="98" height="44" rx="5" fill="#ecfdf5" stroke="#059669"/>
    <text x="703" y="46" font-size="9" font-weight="bold" text-anchor="middle">6. Pytest &amp; Docker</text>
  </svg>
  <div class="fcap">Figure 11.1 – Project and ML lifecycle development flowchart</div>
</div>

<div class="fig">
  <svg viewBox="0 0 760 76" width="95%">
    <rect x="14" y="16" width="130" height="42" rx="5" fill="#f8fafc" stroke="#475569"/>
    <text x="79" y="41" font-size="9" text-anchor="middle">Raw Review Text</text>
    <line x1="144" y1="37" x2="168" y2="37" stroke="#334155" stroke-width="1.4"/>
    <rect x="168" y="16" width="142" height="42" rx="5" fill="#f8fafc" stroke="#475569"/>
    <text x="239" y="41" font-size="9" text-anchor="middle">Normalize + Neg Scope</text>
    <line x1="310" y1="37" x2="334" y2="37" stroke="#334155" stroke-width="1.4"/>
    <rect x="334" y="16" width="150" height="42" rx="5" fill="#f8fafc" stroke="#475569"/>
    <text x="409" y="41" font-size="9" text-anchor="middle">Ensemble Inference</text>
    <line x1="484" y1="37" x2="508" y2="37" stroke="#334155" stroke-width="1.4"/>
    <rect x="508" y="16" width="234" height="42" rx="5" fill="#ecfdf5" stroke="#059669"/>
    <text x="625" y="41" font-size="9" font-weight="bold" text-anchor="middle">Verdict + Saliency + 5-Aspect ABSA</text>
  </svg>
  <div class="fcap">Figure 11.2 – Real-time inference request workflow</div>
</div>

<!-- CHAPTER 12 -->
<div class="pb"></div>
<h2 class="chap">12. Testing, Results and Overfitting Ablation</h2>
<h3 class="sec">12.1 Automated API Verification</h3>
<p>All five automated integration tests in <code>tests/test_api.py</code> passed (<code>5 passed in 11.30s</code>) using FastAPI <code>TestClient</code>, alongside live Uvicorn HTTP probing on port 8000 (Table 12.1).</p>
<table>
  <thead><tr><th>Test ID</th><th>Test Case</th><th>Verified Behavior</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td>T01</td><td><code>test_health_endpoint</code></td><td><code>/api/health</code> returns <code>healthy</code> with 8 models loaded</td><td>Passed</td></tr>
    <tr><td>T02</td><td><code>test_models_and_benchmarks_endpoints</code></td><td>Benchmarks, learning curves, and EDA counts returned</td><td>Passed</td></tr>
    <tr><td>T03</td><td><code>test_single_review_positive_and_negation</code></td><td><em>“Not bad at all...”</em> predicted Positive with XAI &amp; ABSA</td><td>Passed</td></tr>
    <tr><td>T04</td><td><code>test_single_review_negative</code></td><td><em>“This movie is not good...”</em> predicted Negative on BiLSTM</td><td>Passed</td></tr>
    <tr><td>T05</td><td><code>test_batch_and_csv_upload</code></td><td>JSON batch and multipart CSV file return accurate counts</td><td>Passed</td></tr>
  </tbody>
</table>
<div class="tcap">Table 12.1 – Automated pytest API integration test results</div>

<h3 class="sec">12.2 Quantitative Held-Out Benchmarks</h3>
<table>
  <thead>
    <tr><th>Model</th><th>Family</th><th>Acc (%)</th><th>Prec (%)</th><th>Rec (%)</th><th>F1 (%)</th><th>ROC-AUC</th><th>Latency</th></tr>
  </thead>
  <tbody>{model_rows}</tbody>
</table>
<div class="tcap">Table 12.2 – Held-out test performance across classical and neural models (N = {b['splits']['test']})</div>

<div class="fig">
  <img src="{_img_uri(FIGURES_DIR / 'model_comparison.png')}" alt="Model Comparison" />
  <div class="fcap">Figure 12.1 – Held-out test accuracy and F1-score comparison</div>
</div>

<div class="pb"></div>
<h3 class="sec">12.3 Overfitting Diagnosis &amp; Ablation Analysis</h3>
<p>The unregularized LSTM baseline reaches {overfit_lc['train_acc'][-1]*100:.2f}% training accuracy and {overfit_lc['train_loss'][-1]:.4f} training loss while validation loss degrades to {overfit_lc['val_loss'][-1]:.4f} ({overfit['accuracy']*100:.2f}% test accuracy). Adding dropout (0.35), AdamW weight decay, gradient clipping, and early stopping enables <strong>BiLSTM + Self-Attention</strong> to stop cleanly at validation loss {min(reg_lc['val_loss']):.4f} ({bilstm['accuracy']*100:.2f}% test accuracy; TN={cm_bi[0][0]}, FP={cm_bi[0][1]}, FN={cm_bi[1][0]}, TP={cm_bi[1][1]}).</p>

<div class="fig">
  <img src="{_img_uri(FIGURES_DIR / 'learning_curves_ablation.png')}" alt="Learning Curves" />
  <div class="fcap">Figure 12.2 – Overfitting diagnosis: unregularized LSTM vs. regularized BiLSTM+Attention</div>
</div>

<div class="fig" style="display:flex; justify-content:space-around; gap:10px;">
  <div style="width:45%;"><img src="{_img_uri(FIGURES_DIR / 'confusion_matrix_bilstm.png')}" alt="Confusion Matrix" style="max-height:205px;" /><div class="fcap">Figure 12.3 – Confusion matrix for Regularized BiLSTM + Self-Attention</div></div>
  <div style="width:52%;"><img src="{_img_uri(FIGURES_DIR / 'roc_curves.png')}" alt="ROC Curves" style="max-height:205px;" /><div class="fcap">Figure 12.4 – Multi-model ROC discrimination curves</div></div>
</div>

<h3 class="sec">12.4 Linguistic Stress-Test Evaluation</h3>
<table>
  <thead>
    <tr><th>Category</th><th>Test Review</th><th>Expected</th><th>Linear SVM</th><th>Deep ANN</th><th>BiLSTM+Attn</th><th>CNN-BiLSTM</th></tr>
  </thead>
  <tbody>{stress_rows}</tbody>
</table>
<div class="tcap">Table 12.3 – Linguistic stress-test evaluation (negation, contrast, idioms)</div>

<h3 class="sec">12.5 Challenges Faced and Solutions</h3>
<p><strong>(a) Short-review generalization:</strong> Initial negative test cases containing phrases like <em>“from start to finish”</em> or <em>“masterpiece”</em> skewed positive because those phrases appeared disproportionately in positive templates. Adding balanced compositional templates in <code>ml/corpus.py</code> resolved the bias.</p>
<p><strong>(b) Order-invariant MLP failure on idioms:</strong> As seen in Table 12.3, <code>Deep ANN (MLP)</code> failed <em>“Two hours of my life I will never get back”</em> (96% Pos), confirming why BiLSTM-Attention (13% Pos → Negative) is essential for sequential idioms.</p>

<!-- CHAPTER 13 -->
<div class="pb"></div>
<h2 class="chap">13. Key Learnings, Conclusion and Future Scope</h2>
<h3 class="sec">13.1 Key Learnings</h3>
<ul>
  <li>Diagnosing validation-loss divergence separates memorization from true generalization in RNNs.</li>
  <li>Order-aware sequence models (BiLSTM-Attention, 1D-CNN Hybrid) handle sequential idioms where mean/max-pooled ANNs fail.</li>
  <li>Combining attention weights with single-pass occlusion yields human-interpretable token explanations at interactive latency (&lt; 1 ms per review).</li>
</ul>

<h3 class="sec">13.2 Conclusion</h3>
<p>During this 45-day Summer Internship-II at AD Infocom Systems, I transformed a flawed baseline sentiment thesis into a mathematically sound, empirically validated, and deployable full-stack platform (<strong>CinePulse Sentiment AI</strong>). While negation-scoped TF-IDF + Linear SVM provides an ultra-fast classical baseline ({svm['accuracy']*100:.2f}% accuracy at {svm['latency_ms']:.3f} ms), regularized <strong>BiLSTM + Self-Attention</strong> ({bilstm['accuracy']*100:.2f}%) and <strong>1D-CNN + BiLSTM Hybrid</strong> ({hybrid['accuracy']*100:.2f}%) pass 8/8 linguistic stress tests and power token-level XAI and clause-level ABSA.</p>

<h3 class="sec">13.3 Future Scope</h3>
<ul>
  <li>LoRA fine-tuning of compact pretrained Transformers (DistilBERT / DeBERTa-v3-small) on the full 50,000-review Stanford IMDb CSV via the built-in <code>--imdb-csv</code> flag.</li>
  <li>Multilingual movie review support and streaming review ingestion via Kafka/WebSockets.</li>
  <li>Cloud deployment to Render or Hugging Face Spaces using the included <code>render.yaml</code> and <code>Dockerfile</code>.</li>
</ul>

<!-- CHAPTER 14 -->
<h2 class="chap">14. References</h2>
<ol class="refs">
  <li>A. L. Maas, R. E. Daly, P. T. Pham, D. Huang, A. Y. Ng, and C. Potts, “Learning word vectors for sentiment analysis,” in <em>Proc. ACL-HLT</em>, pp. 142–150, 2011.</li>
  <li>S. Hochreiter and J. Schmidhuber, “Long short-term memory,” <em>Neural Computation</em>, vol. 9, no. 8, pp. 1735–1780, 1997.</li>
  <li>T. Mikolov, K. Chen, G. Corrado, and J. Dean, “Efficient estimation of word representations in vector space,” in <em>Proc. ICLR Workshop</em>, 2013.</li>
  <li>J. Pennington, R. Socher, and C. D. Manning, “GloVe: Global vectors for word representation,” in <em>Proc. EMNLP</em>, pp. 1532–1543, 2014.</li>
  <li>Y. Kim, “Convolutional neural networks for sentence classification,” in <em>Proc. EMNLP</em>, pp. 1746–1751, 2014.</li>
  <li>D. Bahdanau, K. Cho, and Y. Bengio, “Neural machine translation by jointly learning to align and translate,” in <em>Proc. ICLR</em>, 2015.</li>
  <li>D. Tang, B. Qin, and T. Liu, “Document modeling with gated recurrent neural network for sentiment classification,” in <em>Proc. EMNLP</em>, pp. 1422–1432, 2015.</li>
  <li>Z. Yang et al., “Hierarchical attention networks for document classification,” in <em>Proc. NAACL-HLT</em>, pp. 1480–1489, 2016.</li>
  <li>J. Howard and S. Ruder, “Universal language model fine-tuning for text classification,” in <em>Proc. ACL</em>, pp. 328–339, 2018.</li>
  <li>J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in <em>Proc. NAACL-HLT</em>, pp. 4171–4186, 2019.</li>
  <li>C. Zhou, C. Sun, Z. Liu, and F. Lau, “A C-LSTM neural network for text classification,” <em>arXiv:1511.08630</em>, 2015.</li>
  <li>C. Baziotis, N. Pelekis, and C. Doulkeridis, “DataStories at SemEval-2017 Task 4: Deep LSTM with attention for sentiment analysis,” in <em>Proc. SemEval</em>, pp. 747–754, 2017.</li>
  <li>M. Pontiki et al., “SemEval-2016 Task 5: Aspect based sentiment analysis,” in <em>Proc. SemEval</em>, pp. 19–30, 2016.</li>
  <li>M. T. Ribeiro, S. Singh, and C. Guestrin, “‘Why should I trust you?’: Explaining the predictions of any classifier,” in <em>Proc. ACM SIGKDD</em>, pp. 1135–1144, 2016.</li>
</ol>

</body>
</html>
"""


def compile_pdf(html_path: Path, pdf_path: Path) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    temp_dir = DOCS_DIR / ".chrome_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(chrome),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-software-rasterizer",
        "--disable-dev-shm-usage",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-pdf-header-footer",
        f"--user-data-dir={temp_dir}",
        f"--print-to-pdf={pdf_path}",
        str(html_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if not pdf_path.exists():
        raise RuntimeError(f"PDF render failed: {res.stderr}")


def main() -> None:
    b = load_benchmarks()
    html_path = DOCS_DIR / "formatted_report.html"
    pdf_path = DOCS_DIR / "Summer_Internship_Project_Report.pdf"

    # Pass 1: Render with placeholder page numbers
    html_path.write_text(render_html(b, {}), encoding="utf-8")
    compile_pdf(html_path, pdf_path)

    # Scan exact page numbers using pdfminer.six
    markers = [
        "__FRONT__Internship Verification Note",
        "__FRONT__Acknowledgement",
        "__FRONT__Abstract",
        "__FRONT__List of Figures",
        "1. Internship Overview",
        "2. Introduction and Problem Statement",
        "3. Objectives, Challenges and Internship Timeline",
        "4. System Architecture and Neural Design",
        "5. Technology Stack",
        "6. Preprocessing, Feature Engineering and Corpus EDA",
        "7. Explainable AI (XAI) and Aspect-Based Sentiment Analysis",
        "8. Model Configuration and Artifact Design",
        "9. Implementation and User Interface",
        "10. Packaging and Deployment Architecture",
        "11. Project Methodology and Workflow",
        "12. Testing, Results and Overfitting Ablation",
        "13. Key Learnings, Conclusion and Future Scope",
        "14. References",
        "Figure 4.1", "Figure 4.2", "Figure 6.1", "Figure 6.2", "Figure 7.1",
        "Figure 9.1", "Figure 9.2", "Figure 9.3", "Figure 9.4", "Figure 10.1",
        "Figure 11.1", "Figure 11.2", "Figure 12.1", "Figure 12.2", "Figure 12.3", "Figure 12.4",
        "Table 1.1", "Table 2.1", "Table 2.2", "Table 3.1", "Table 3.2", "Table 5.1",
        "Table 7.1", "Table 8.1", "Table 8.2", "Table 10.1", "Table 12.1", "Table 12.2", "Table 12.3",
    ]
    # Locate front matter pages specifically without skipping <=7
    front_found: Dict[str, int] = {}
    for page_idx, layout in enumerate(extract_pages(str(pdf_path)), start=1):
        txt = re.sub(r"\s+", " ", " ".join(e.get_text() for e in layout if isinstance(e, LTTextContainer)))
        if page_idx == 2 and "Internship Verification Note" in txt:
            front_found["__FRONT__Internship Verification Note"] = page_idx
        if page_idx >= 3 and "Acknowledgement" in txt and "Table of Contents" not in txt:
            front_found.setdefault("__FRONT__Acknowledgement", page_idx)
        if page_idx >= 3 and "Keywords: sentiment analysis" in txt:
            front_found.setdefault("__FRONT__Abstract", page_idx)
        if page_idx >= 5 and "List of Figures" in txt and "List of Abbreviations" in txt:
            front_found.setdefault("__FRONT__List of Figures", page_idx)

    body_found = find_page_numbers(pdf_path, [m for m in markers if not m.startswith("__FRONT__")])
    pg = {**front_found, **body_found}

    # Pass 2: Render final PDF with synchronized exact page numbers
    html_path.write_text(render_html(b, pg), encoding="utf-8")
    compile_pdf(html_path, pdf_path)
    print(f"Compiled {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    print("Synchronized TOC entries:", {k: pg[k] for k in sorted(pg) if "." in k or k.startswith("__")})


if __name__ == "__main__":
    main()
