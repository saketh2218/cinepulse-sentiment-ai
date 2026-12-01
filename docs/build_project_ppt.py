"""
CinePulse Sentiment AI — 10-Slide Summer Internship-II Presentation Builder.

Matches the Slide 1 background, executive academic theme (Navy/Teal), and
NIT Raipur emblem from the user's previous presentation (`build_final_ppt.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"
LOGO_PATH = FIGURES_DIR / "nit_logo.png"
OUT_PATH = DOCS_DIR / "CinePulse_Sentiment_AI_Presentation.pptx"

# Colour Palette (Executive Academic Theme matching previous presentation)
NAVY = RGBColor(0x0B, 0x24, 0x52)
TEAL = RGBColor(0x00, 0x80, 0x75)
TEAL_BG = RGBColor(0xE6, 0xF4, 0xF2)
BLUE = RGBColor(0x15, 0x65, 0xC0)
BLUE_BG = RGBColor(0xE8, 0xF0, 0xFE)
PURPLE = RGBColor(0x5E, 0x35, 0xB1)
ORANGE = RGBColor(0xE6, 0x51, 0x00)
RED = RGBColor(0xC6, 0x28, 0x28)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG_LIGHT = RGBColor(0xF5, 0xF7, 0xFB)
ROW_ALT = RGBColor(0xEE, 0xF2, 0xF9)
BORDER = RGBColor(0xD0, 0xD7, 0xE5)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x52, 0x60, 0x75)

W = Inches(13.333)
H = Inches(7.5)
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def add_transition(slide, kind: str = "fade", speed: str = "med") -> None:
    nsmap = {"p": P_NS}
    for old in slide._element.findall("p:transition", nsmap):
        slide._element.remove(old)
    xml = f'<p:transition xmlns:p="{P_NS}" spd="{speed}" advClick="1"><p:{kind}/></p:transition>'
    slide._element.append(etree.fromstring(xml))


def add_rect(sl, l, t, w, h, fill=None, line=None, lw=Pt(1), rounded=False, dash=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    s = sl.shapes.add_shape(shape_type, l, t, w, h)
    if rounded and s.adjustments:
        s.adjustments[0] = 0.06
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = line
        s.line.width = lw
        if dash:
            s.line.dash_style = dash
    else:
        s.line.fill.background()
    return s


def add_txt(
    sl,
    text: str,
    l,
    t,
    w,
    h,
    size: float = 12,
    bold: bool = False,
    italic: bool = False,
    color=TEXT_DARK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    font_name: str = "Calibri",
):
    tb = sl.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, ln in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.name = font_name
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_header(sl, title: str, slide_num: int, total: int = 10) -> None:
    add_rect(sl, 0, 0, W, H, fill=BG_LIGHT)
    add_rect(sl, 0, 0, W, Inches(0.88), fill=NAVY)
    add_rect(sl, 0, Inches(0.88), W, Inches(0.05), fill=TEAL)
    add_txt(
        sl,
        title,
        Inches(0.4),
        Inches(0.08),
        Inches(11.6),
        Inches(0.72),
        size=21,
        bold=True,
        color=WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_txt(
        sl,
        f"{slide_num} / {total}",
        Inches(12.0),
        Inches(0.18),
        Inches(0.95),
        Inches(0.5),
        size=11,
        bold=True,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    # Subtle footer strip
    add_rect(sl, 0, H - Inches(0.28), W, Inches(0.28), fill=WHITE, line=BORDER, lw=Pt(0.5))
    add_txt(
        sl,
        "CinePulse Sentiment AI  |  Koganti Saketh (23115048)  |  NIT Raipur  |  Summer Internship-II",
        Inches(0.4),
        H - Inches(0.26),
        Inches(12.5),
        Inches(0.24),
        size=8.5,
        color=TEXT_MUTED,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_card(
    sl,
    title: str,
    items: list[str],
    l,
    t,
    w,
    h,
    accent=TEAL,
    bg=WHITE,
    title_size: float = 12.5,
    item_size: float = 10.5,
    bullet: str = "▸",
) -> None:
    add_rect(sl, l, t, w, h, fill=bg, line=BORDER, lw=Pt(1), rounded=True)
    add_rect(sl, l, t, w, Inches(0.07), fill=accent)
    add_txt(
        sl,
        title,
        l + Inches(0.14),
        t + Inches(0.14),
        w - Inches(0.28),
        Inches(0.35),
        size=title_size,
        bold=True,
        color=NAVY,
    )
    add_rect(sl, l + Inches(0.14), t + Inches(0.50), w - Inches(0.28), Inches(0.015), fill=BORDER)
    y = t + Inches(0.56)
    avail = h - Inches(0.66)
    step = avail / max(len(items), 1)
    for item in items:
        add_txt(
            sl,
            f"{bullet}  {item}",
            l + Inches(0.14),
            y,
            w - Inches(0.26),
            step,
            size=item_size,
            color=TEXT_DARK,
            valign=MSO_ANCHOR.MIDDLE,
        )
        y += step


def add_kpi(sl, value: str, label: str, l, t, w, h, bg=NAVY, fg=WHITE) -> None:
    add_rect(sl, l, t, w, h, fill=bg, rounded=True)
    add_txt(
        sl,
        value,
        l + Inches(0.05),
        t + Inches(0.08),
        w - Inches(0.1),
        h * 0.54,
        size=22,
        bold=True,
        color=fg,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_txt(
        sl,
        label,
        l + Inches(0.08),
        t + h * 0.58,
        w - Inches(0.16),
        h * 0.36,
        size=9.5,
        color=fg,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.TOP,
    )


def add_table(
    sl,
    headers: list[str],
    rows: list[list[str]],
    l,
    t,
    w,
    h,
    col_widths=None,
    font_sz: float = 9.5,
    hdr_sz: float = 10,
    highlight_keywords: tuple[str, ...] = ("BiLSTM", "1D-CNN"),
) -> None:
    nc = len(headers)
    nr = len(rows) + 1
    if not col_widths:
        col_widths = [w / nc] * nc
    rh = h / nr
    x = l
    for hd, cw in zip(headers, col_widths):
        add_rect(sl, x, t, cw, rh, fill=NAVY, line=WHITE, lw=Pt(0.5))
        add_txt(
            sl,
            hd,
            x + Inches(0.03),
            t + Inches(0.02),
            cw - Inches(0.06),
            rh - Inches(0.04),
            size=hdr_sz,
            bold=True,
            color=WHITE,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )
        x += cw
    for ri, row in enumerate(rows):
        is_hl = any(any(k in str(c) for k in highlight_keywords) for c in row)
        bg = TEAL_BG if is_hl else (ROW_ALT if ri % 2 == 0 else WHITE)
        x = l
        for ci, (cell, cw) in enumerate(zip(row, col_widths)):
            add_rect(sl, x, t + rh * (ri + 1), cw, rh, fill=bg, line=BORDER, lw=Pt(0.5))
            txt_color = NAVY if is_hl else TEXT_DARK
            add_txt(
                sl,
                str(cell),
                x + Inches(0.04),
                t + rh * (ri + 1) + Inches(0.02),
                cw - Inches(0.08),
                rh - Inches(0.04),
                size=font_sz,
                bold=is_hl,
                color=txt_color,
                align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER,
                valign=MSO_ANCHOR.MIDDLE,
            )
            x += cw


def add_arrow_right(sl, x1, x2, y, color=TEXT_MUTED):
    ln = sl.shapes.add_connector(1, x1, y, x2, y)
    ln.line.color.rgb = color
    ln.line.width = Pt(1.8)
    ln_el = ln.line._get_or_add_ln()
    tail = etree.SubElement(ln_el, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return ln


def build_ppt() -> Path:
    b = json.loads((ARTIFACTS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    models = b["models"]
    by_id = {m["id"]: m for m in models}
    svm = by_id["linear_svm"]["metrics"]
    bilstm = by_id["bilstm_attention"]["metrics"]
    hybrid = by_id["cnn_bilstm_hybrid"]["metrics"]
    overfit = by_id["std_lstm_overfit"]["metrics"]
    overfit_lc = b["learning_curves"]["std_lstm_overfit"]
    reg_lc = b["learning_curves"]["bilstm_attention"]
    cm_bi = bilstm["confusion_matrix"]

    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    BLANK = prs.slide_layouts[6]

    # ── SLIDE 1: Exact Same Background & Layout as Previous Presentation ───────
    sl = prs.slides.add_slide(BLANK)
    add_rect(sl, 0, 0, W, H, fill=WHITE)
    add_rect(sl, 0, 0, W, Inches(0.18), fill=NAVY)
    add_rect(sl, 0, Inches(0.18), W, Inches(0.06), fill=TEAL)
    add_rect(sl, 0, H - Inches(0.16), W, Inches(0.16), fill=NAVY)

    if LOGO_PATH.exists():
        sl.shapes.add_picture(str(LOGO_PATH), Inches(6.04), Inches(0.34), height=Inches(1.25))

    add_txt(
        sl,
        "NATIONAL INSTITUTE OF TECHNOLOGY RAIPUR",
        Inches(0.5),
        Inches(1.62),
        W - Inches(1.0),
        Inches(0.38),
        size=16,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
    )
    add_txt(
        sl,
        "Department of Computer Science and Engineering",
        Inches(0.5),
        Inches(1.98),
        W - Inches(1.0),
        Inches(0.32),
        size=13,
        italic=True,
        color=TEAL,
        align=PP_ALIGN.CENTER,
    )

    add_rect(sl, Inches(0.85), Inches(2.42), W - Inches(1.7), Inches(1.92), fill=NAVY, rounded=True)
    add_rect(sl, Inches(0.85), Inches(2.42), Inches(0.12), Inches(1.92), fill=TEAL)
    add_txt(
        sl,
        "CinePulse Sentiment AI",
        Inches(1.1),
        Inches(2.64),
        W - Inches(2.2),
        Inches(0.62),
        size=34,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_txt(
        sl,
        "Sentiment Analysis for Movie Reviews Using Artificial Neural Networks & Recurrent Neural Networks\nExplainable NLP Web Platform (PyTorch BiLSTM-Attention, 1D-CNN Hybrid, TF-IDF SVM, FastAPI & React)",
        Inches(1.1),
        Inches(3.34),
        W - Inches(2.2),
        Inches(0.88),
        size=15,
        color=RGBColor(0xD8, 0xE6, 0xFF),
        align=PP_ALIGN.CENTER,
    )

    add_rect(sl, Inches(1.3), Inches(4.75), Inches(4.9), Inches(1.65), fill=BG_LIGHT, line=BORDER, lw=Pt(1.2), rounded=True)
    add_rect(sl, Inches(1.3), Inches(4.75), Inches(4.9), Inches(0.36), fill=TEAL)
    add_txt(
        sl,
        "PRESENTED BY",
        Inches(1.3),
        Inches(4.75),
        Inches(4.9),
        Inches(0.36),
        size=11,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_txt(sl, "Koganti Saketh", Inches(1.4), Inches(5.26), Inches(4.7), Inches(0.42), size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_txt(sl, "Roll No. 23115048  |  B.Tech CSE (Sem VII)", Inches(1.4), Inches(5.74), Inches(4.7), Inches(0.36), size=12.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)

    add_rect(sl, Inches(7.13), Inches(4.75), Inches(4.9), Inches(1.65), fill=BG_LIGHT, line=BORDER, lw=Pt(1.2), rounded=True)
    add_rect(sl, Inches(7.13), Inches(4.75), Inches(4.9), Inches(0.36), fill=NAVY)
    add_txt(
        sl,
        "SUMMER INTERNSHIP-II",
        Inches(7.13),
        Inches(4.75),
        Inches(4.9),
        Inches(0.36),
        size=11,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_txt(sl, "AD Infocom Systems", Inches(7.23), Inches(5.26), Inches(4.7), Inches(0.42), size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_txt(sl, "45 Days (18 May – 1 July 2026)", Inches(7.23), Inches(5.74), Inches(4.7), Inches(0.36), size=12.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
    add_transition(sl)

    # ── SLIDE 2: Problem Statement, Motivation & Key Metrics ─────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Problem Statement, Research Gaps & Project Scope", 2)

    add_kpi(sl, "6,000", "Balanced Movie Reviews\n(70/15/15 Split)", Inches(0.45), Inches(1.12), Inches(2.9), Inches(1.18), bg=NAVY)
    add_kpi(sl, "8 + 1", "Classical ML & PyTorch\nModels + Ensemble", Inches(3.6), Inches(1.12), Inches(2.9), Inches(1.18), bg=TEAL)
    add_kpi(sl, "8 / 8", "Stress Tests Passed\n(BiLSTM & Hybrid)", Inches(6.75), Inches(1.12), Inches(2.9), Inches(1.18), bg=BLUE)
    add_kpi(sl, "0.55 ms", "BiLSTM-Attn Inference\nLatency / Review", Inches(9.9), Inches(1.12), Inches(2.95), Inches(1.18), bg=PURPLE)

    add_card(
        sl,
        "1. Challenges in Baseline Sentiment Thesis",
        [
            "Bag-of-Words & TF-IDF discard word order, misclassifying negation ('not bad at all') and contrastive shifts ('great visuals, hollow script').",
            "Original unregularized LSTM suffered severe overfitting (Validation Loss surged while Training Loss dropped).",
            "Black-box neural outputs lacked token-level attribution or aspect granularity (Acting, Plot, Direction, VFX, Pacing).",
            "Research remained trapped in notebooks without REST APIs, batch processing, or automated verification.",
        ],
        Inches(0.45),
        Inches(2.5),
        Inches(6.1),
        Inches(4.5),
        accent=RED,
        item_size=11,
    )
    add_card(
        sl,
        "2. CinePulse Sentiment AI Objectives",
        [
            "Implement & benchmark 4 Classical ML pipelines alongside 4 PyTorch architectures (Deep ANN, LSTM, BiLSTM+Attn, 1D-CNN+BiLSTM).",
            "Eliminate LSTM overfitting using Embedding/Head Dropout (0.35), AdamW weight decay, gradient clipping, and Early Stopping.",
            "Deliver Explainable AI (Bahdanau Attention + batched leave-one-out token occlusion) and clause-level ABSA.",
            "Serve via FastAPI + React/TypeScript SPA with CSV batch upload, pytest verification, and Docker/cloud packaging.",
        ],
        Inches(6.78),
        Inches(2.5),
        Inches(6.1),
        Inches(4.5),
        accent=TEAL,
        item_size=11,
    )
    add_transition(sl)

    # ── SLIDE 3: End-to-End System Architecture ──────────────────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "End-to-End System Architecture (React SPA + FastAPI + PyTorch)", 3)

    # Three architectural tier boxes
    tiers = [
        (
            "Tier 1: Presentation Layer",
            "React 18 + TypeScript + Vite",
            [
                "Live Sentiment & XAI Lab",
                "Batch & CSV Analyzer (≤200 rows)",
                "Benchmarks & Overfitting Ablation",
                "Corpus EDA Explorer (SVG Charts)",
            ],
            BLUE,
            Inches(0.45),
        ),
        (
            "Tier 2: API & Inference Engine",
            "FastAPI ASGI + Pydantic v2",
            [
                "POST /api/analyze & /batch & /csv",
                "Preloaded In-Memory Engine",
                "Batched Leave-One-Out Occlusion",
                "Clause Segmentation + 5-Aspect ABSA",
            ],
            TEAL,
            Inches(4.7),
        ),
        (
            "Tier 3: Serialized Artifacts",
            "PyTorch .pt & Scikit-learn .pkl",
            [
                "bilstm_attention.pt & cnn_bilstm.pt",
                "ann_mlp.pt & std_lstm_overfit.pt",
                "classical_models.pkl (TF-IDF + 4 ML)",
                "vocab.json & benchmarks.json",
            ],
            NAVY,
            Inches(8.95),
        ),
    ]
    for title, sub, bullets, col, x in tiers:
        add_rect(sl, x, Inches(1.18), Inches(3.9), Inches(3.55), fill=WHITE, line=BORDER, lw=Pt(1.2), rounded=True)
        add_rect(sl, x, Inches(1.18), Inches(3.9), Inches(0.62), fill=col)
        add_txt(sl, title, x + Inches(0.12), Inches(1.22), Inches(3.66), Inches(0.3), size=13, bold=True, color=WHITE)
        add_txt(sl, sub, x + Inches(0.12), Inches(1.50), Inches(3.66), Inches(0.24), size=9.5, italic=True, color=RGBColor(0xE2, 0xE8, 0xF0))
        y = Inches(1.94)
        for item in bullets:
            add_rect(sl, x + Inches(0.18), y, Inches(3.54), Inches(0.56), fill=BG_LIGHT, line=BORDER, lw=Pt(0.8), rounded=True)
            add_txt(sl, item, x + Inches(0.28), y, Inches(3.34), Inches(0.56), size=10.5, bold=True, color=TEXT_DARK, valign=MSO_ANCHOR.MIDDLE)
            y += Inches(0.66)

    add_arrow_right(sl, Inches(4.36), Inches(4.68), Inches(2.95), color=NAVY)
    add_arrow_right(sl, Inches(8.61), Inches(8.93), Inches(2.95), color=NAVY)

    add_card(
        sl,
        "Production Engineering Highlights",
        [
            "Lifespan preloading (`SentimentEngine.load()`) eliminates disk I/O during inference; single Uvicorn server hosts both `/api/*` and built `frontend/dist/`.",
            "Strict train-only vocabulary fitting (`vocab_size=483`, `maxlen=128`) and deterministic text cleaning prevent train/test data leakage.",
            "Multi-stage `Dockerfile` (Node 22 builder → Python 3.11 runtime) and automated `pytest` regression tests ensure reproducible deployment.",
        ],
        Inches(0.45),
        Inches(4.95),
        Inches(12.4),
        Inches(2.05),
        accent=ORANGE,
        item_size=10.5,
    )
    add_transition(sl)

    # ── SLIDE 4: Preprocessing, Negation Scoping & Corpus EDA ────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "NLP Preprocessing Pipeline, Negation Scoping & Corpus EDA", 4)

    add_card(
        sl,
        "Deterministic Preprocessing & Feature Engineering",
        [
            "HTML unescape, regex tag/URL removal, lowercasing, and contraction expansion (`can't` → `cannot`) preserving negation polarity.",
            "Negation-Scope Tagging: prefixes `NEG_` up to 3 tokens after cues (`not`, `never`, `hardly`) until contrastive conjunctions (`but`, `although`).",
            "Classical Features: Sublinear TF-IDF (1–2 n-grams, `max_features=12000`). Neural Sequence: `maxlen=128` (>95th percentile 47 words).",
        ],
        Inches(0.45),
        Inches(1.12),
        Inches(12.4),
        Inches(1.85),
        accent=BLUE,
        item_size=10.2,
    )

    if (FIGURES_DIR / "eda_length_distributions.png").exists():
        add_rect(sl, Inches(0.45), Inches(3.15), Inches(6.1), Inches(3.85), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "eda_length_distributions.png"), Inches(0.55), Inches(3.25), width=Inches(5.9))
    if (FIGURES_DIR / "eda_ngrams.png").exists():
        add_rect(sl, Inches(6.78), Inches(3.15), Inches(6.1), Inches(3.85), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "eda_ngrams.png"), Inches(7.15), Inches(3.22), height=Inches(3.7))
    add_transition(sl)

    # ── SLIDE 5: Model Formulations & Neural Architectures ───────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Classical Baselines vs. ANN, BiLSTM-Attention & 1D-CNN Hybrid", 5)

    add_card(
        sl,
        "Classical ML (Negation-Scoped TF-IDF)",
        [
            "Multinomial Naive Bayes (Laplace α=0.5): Fast generative baseline (0.003 ms/review).",
            "L2 Logistic Regression & Platt-Calibrated Linear SVM: Maximum-margin sparse linear hyperplane (0.011 ms).",
            "HistGradientBoosting (SVD-120): Non-linear boosted decision trees over TruncatedSVD components.",
        ],
        Inches(0.45),
        Inches(1.15),
        Inches(6.1),
        Inches(2.75),
        accent=BLUE,
        item_size=10.2,
    )
    add_card(
        sl,
        "Deep Artificial Neural Network (DeepSentimentANN)",
        [
            "Maps token IDs through E ∈ R^(|V|×96) with padding mask != 0.",
            "Concatenates masked mean-pooling + max-pooling into z ∈ R^192.",
            "Two MLP blocks (LayerNorm + GELU + Dropout 0.35) + Sigmoid head; captures lexical cues fast (0.051 ms) but order-invariant.",
        ],
        Inches(6.78),
        Inches(1.15),
        Inches(6.1),
        Inches(2.75),
        accent=PURPLE,
        item_size=10.2,
    )
    add_card(
        sl,
        "BiLSTM + Bahdanau Self-Attention",
        [
            "LSTM gates (forget, input, output) resolve BPTT vanishing gradients across long movie reviews.",
            "Bidirectional states h_t = [h_t→ ; h_t←] capture past and future clause context.",
            "Masked Bahdanau attention computes α_t = softmax(v^T tanh(W_a h_t + b_a)) and weighted context c = Σ α_t h_t.",
        ],
        Inches(0.45),
        Inches(4.12),
        Inches(6.1),
        Inches(2.88),
        accent=TEAL,
        item_size=10.2,
    )
    add_card(
        sl,
        "1D-CNN + BiLSTM Hybrid & Soft-Voting Ensemble",
        [
            "Parallel 1D convolutions (kernel sizes 3 & 5, 64 channels) extract local sentiment n-grams ('not bad at all').",
            "Stacked BiLSTM + Attention models long-range contrastive discourse across clauses.",
            "CinePulse Ensemble blends BiLSTM-Attention (0.45) + CNN-BiLSTM (0.35) + Calibrated Linear SVM (0.20).",
        ],
        Inches(6.78),
        Inches(4.12),
        Inches(6.1),
        Inches(2.88),
        accent=ORANGE,
        item_size=10.2,
    )
    add_transition(sl)

    # ── SLIDE 6: Held-Out Quantitative Benchmarks ────────────────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, f"Held-Out Test Evaluation Across All 8 Models (N = {b['splits']['test']})", 6)

    headers = ["Model", "Family", "Acc", "Prec", "Rec", "F1", "AUC", "Latency"]
    rows = [
        [
            m["display_name"],
            m["family"],
            f"{m['metrics']['accuracy']*100:.2f}%",
            f"{m['metrics']['precision']*100:.2f}%",
            f"{m['metrics']['recall']*100:.2f}%",
            f"{m['metrics']['f1']*100:.2f}%",
            f"{m['metrics']['roc_auc']:.4f}",
            f"{m['metrics']['latency_ms']:.3f} ms",
        ]
        for m in models
    ]
    add_table(
        sl,
        headers,
        rows,
        Inches(0.45),
        Inches(1.12),
        Inches(12.4),
        Inches(2.95),
        col_widths=[Inches(2.9), Inches(2.3), Inches(1.05), Inches(1.05), Inches(1.05), Inches(1.05), Inches(1.2), Inches(1.8)],
        font_sz=9.5,
    )

    if (FIGURES_DIR / "model_comparison.png").exists():
        add_rect(sl, Inches(1.4), Inches(4.22), Inches(10.5), Inches(2.8), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "model_comparison.png"), Inches(2.7), Inches(4.28), height=Inches(2.68))
    add_transition(sl)

    # ── SLIDE 7: Overfitting Diagnosis, Confusion Matrix & ROC ───────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Overfitting Diagnosis, Confusion Matrix & ROC Discrimination", 7)

    add_card(
        sl,
        "Empirical Diagnosis & Regularization Fix",
        [
            f"Unregularized LSTM (0 dropout, 16 epochs) memorized training data: Train Loss {overfit_lc['train_loss'][-1]:.4f} vs. Val Loss {overfit_lc['val_loss'][-1]:.4f} (Test Acc {overfit['accuracy']*100:.2f}%).",
            f"Regularized BiLSTM+Attn (Dropout 0.35, AdamW 1e-4, Clip 1.0, Early Stopping) stopped at Val Loss {min(reg_lc['val_loss']):.4f} ({bilstm['accuracy']*100:.2f}% Acc; TN={cm_bi[0][0]}, FP={cm_bi[0][1]}, FN={cm_bi[1][0]}, TP={cm_bi[1][1]}).",
        ],
        Inches(0.45),
        Inches(1.1),
        Inches(12.4),
        Inches(1.38),
        accent=TEAL,
        item_size=10.2,
    )

    if (FIGURES_DIR / "learning_curves_ablation.png").exists():
        add_rect(sl, Inches(0.45), Inches(2.62), Inches(6.3), Inches(4.35), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "learning_curves_ablation.png"), Inches(0.55), Inches(3.25), width=Inches(6.1))
    if (FIGURES_DIR / "confusion_matrix_bilstm.png").exists():
        add_rect(sl, Inches(6.95), Inches(2.62), Inches(2.85), Inches(4.35), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "confusion_matrix_bilstm.png"), Inches(7.02), Inches(3.35), width=Inches(2.7))
    if (FIGURES_DIR / "roc_curves.png").exists():
        add_rect(sl, Inches(9.95), Inches(2.62), Inches(2.9), Inches(4.35), fill=WHITE, line=BORDER, rounded=True)
        sl.shapes.add_picture(str(FIGURES_DIR / "roc_curves.png"), Inches(10.0), Inches(3.4), width=Inches(2.8))
    add_transition(sl)

    # ── SLIDE 8: Explainable AI (XAI), ABSA & Linguistic Stress Tests ────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Explainable AI (XAI), Clause ABSA & Linguistic Stress-Test Suite", 8)

    add_card(
        sl,
        "Token Occlusion Saliency & Clause ABSA",
        [
            "Combines Bahdanau attention weights α_t with single-pass batched leave-one-out occlusion ΔP_t = P(y=1|x) − P(y=1|x_\\t).",
            "Segments reviews at contrastive conjunctions and scores 5 aspects: Acting, Plot, Direction, Sound/VFX, and Pacing.",
        ],
        Inches(0.45),
        Inches(1.1),
        Inches(12.4),
        Inches(1.32),
        accent=BLUE,
        item_size=10.2,
    )

    st_headers = ["Category", "Stress-Test Review", "Expected", "Linear SVM", "Deep ANN", "BiLSTM+Attn", "CNN-BiLSTM"]
    st_rows = [
        [
            s["category"],
            s["text"][:56] + ("..." if len(s["text"]) > 56 else ""),
            s["expected"],
            f"{'Pos' if s['linear_svm_prob']>=0.5 else 'Neg'} ({s['linear_svm_prob']*100:.0f}%)",
            f"{'Pos' if s['ann_mlp_prob']>=0.5 else 'Neg'} ({s['ann_mlp_prob']*100:.0f}%)",
            f"{'Pos' if s['bilstm_attention_prob']>=0.5 else 'Neg'} ({s['bilstm_attention_prob']*100:.0f}%)",
            f"{'Pos' if s['cnn_bilstm_hybrid_prob']>=0.5 else 'Neg'} ({s['cnn_bilstm_hybrid_prob']*100:.0f}%)",
        ]
        for s in b["stress_tests"]
    ]
    add_table(
        sl,
        st_headers,
        st_rows,
        Inches(0.45),
        Inches(2.58),
        Inches(12.4),
        Inches(4.42),
        col_widths=[Inches(1.7), Inches(4.3), Inches(1.05), Inches(1.25), Inches(1.25), Inches(1.4), Inches(1.45)],
        font_sz=8.8,
        highlight_keywords=("Negation reversal", "Strong negative idiom"),
    )
    add_transition(sl)

    # ── SLIDE 9: Live Web Application & Verification ─────────────────────────
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Implemented Web Application (Live UI & 5/5 Pytest Verification)", 9)

    ui_panels = [
        ("Live Sentiment Lab (XAI + ABSA)", FIGURES_DIR / "ui_live_lab.png", Inches(0.45), Inches(1.1)),
        ("Batch & CSV Analyzer (Export CSV)", FIGURES_DIR / "ui_batch_analyzer.png", Inches(6.78), Inches(1.1)),
        ("Benchmarks & Overfitting Dashboard", FIGURES_DIR / "ui_benchmarks.png", Inches(0.45), Inches(4.08)),
        ("Corpus EDA Explorer", FIGURES_DIR / "ui_eda_explorer.png", Inches(6.78), Inches(4.08)),
    ]
    for label, path, x, y in ui_panels:
        add_rect(sl, x, y, Inches(6.1), Inches(2.86), fill=WHITE, line=BORDER, rounded=True)
        add_txt(sl, label, x + Inches(0.12), y + Inches(0.05), Inches(5.86), Inches(0.28), size=10.5, bold=True, color=NAVY)
        if path.exists():
            sl.shapes.add_picture(str(path), x + Inches(0.55), y + Inches(0.35), height=Inches(2.44))
    add_transition(sl)

    # ── SLIDE 10: Deployment on Vercel / Docker, Conclusion & Future Scope ───
    sl = prs.slides.add_slide(BLANK)
    add_header(sl, "Deployment Strategy (Vercel + Docker), Conclusion & Future Work", 10)

    add_card(
        sl,
        "1. Recommended Cloud Deployment (Vercel + Render / HF)",
        [
            "Why Hybrid? PyTorch + Scikit-learn exceeds Vercel's 250 MB serverless bundle cap and needs persistent RAM.",
            "Deploy Dockerized FastAPI + PyTorch backend (`Dockerfile` / `render.yaml`) on Render or Hugging Face Spaces.",
            "Deploy React frontend (`frontend/`) on Vercel (`vercel --prod`) with `vercel.json` rewriting `/api/*` to the backend URL.",
            "Alternative 100% Vercel: Export model weights to ONNX/NumPy (`api/index.py` < 35 MB) if no separate backend host is used.",
        ],
        Inches(0.45),
        Inches(1.15),
        Inches(6.1),
        Inches(5.85),
        accent=BLUE,
        item_size=10.8,
    )
    add_card(
        sl,
        "2. Conclusion & Future Scope",
        [
            f"Negation-scoped Linear SVM gives ultra-fast accuracy ({svm['accuracy']*100:.2f}% at {svm['latency_ms']:.3f} ms), while regularized BiLSTM+Attn ({bilstm['accuracy']*100:.2f}%) and CNN-BiLSTM ({hybrid['accuracy']*100:.2f}%) pass 8/8 stress tests.",
            "Verified locally on Uvicorn (`http://127.0.0.1:8000`) with 5/5 passing `pytest` API integration tests.",
            "Future: LoRA fine-tuning of DistilBERT / DeBERTa-v3-small on the full 50k IMDb dataset (`--imdb-csv` flag already supported).",
            "Future: Multilingual review translation & streaming review analytics via WebSockets.",
        ],
        Inches(6.78),
        Inches(1.15),
        Inches(6.1),
        Inches(5.85),
        accent=TEAL,
        item_size=10.8,
    )
    add_transition(sl)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Saved 10-slide presentation: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    return OUT_PATH


if __name__ == "__main__":
    build_ppt()
