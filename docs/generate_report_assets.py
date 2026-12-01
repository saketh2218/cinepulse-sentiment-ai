"""
Generates authentic EDA figures from artifacts/benchmarks.json and captures
live UI screenshots of the running CinePulse Sentiment AI application
for embedding into the formatted Summer Internship-II Project Report.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"


def generate_eda_figures() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    b = json.loads((ARTIFACTS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    eda = b["eda"]

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 180})

    # 1. Word & Character Length Distributions
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, hist_key, title, xlabel in [
        (axes[0], "word_length_hist", "Word Count Distribution (Positive vs. Negative)", "Word Count Bins"),
        (axes[1], "char_length_hist", "Character Count Distribution (Positive vs. Negative)", "Character Length Bins"),
    ]:
        hdata = eda[hist_key]
        labels = [d["range"] for d in hdata]
        pos = [d["positive"] for d in hdata]
        neg = [d["negative"] for d in hdata]
        x = np.arange(len(labels))
        w = 0.38
        ax.bar(x - w / 2, pos, w, label="Positive", color="#10b981")
        ax.bar(x + w / 2, neg, w, label="Negative", color="#ef4444")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Review Count")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_length_distributions.png")
    plt.close(fig)

    # 2. Top Unigrams & Bigrams Comparison
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    panels = [
        (axes[0, 0], eda["top_unigrams_pos"][:10], "Top Positive Unigrams", "#10b981"),
        (axes[0, 1], eda["top_unigrams_neg"][:10], "Top Negative Unigrams", "#ef4444"),
        (axes[1, 0], eda["top_bigrams_pos"][:10], "Top Positive Bigrams", "#059669"),
        (axes[1, 1], eda["top_bigrams_neg"][:10], "Top Negative Bigrams", "#dc2626"),
    ]
    for ax, items, title, color in panels:
        terms = [d["term"] for d in items][::-1]
        counts = [d["count"] for d in items][::-1]
        ax.barh(terms, counts, color=color, alpha=0.88)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Frequency")
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_ngrams.png")
    plt.close(fig)
    print("Generated EDA figures in docs/figures/")


def capture_ui_screenshots(base_url: str = "http://127.0.0.1:8000") -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        print("Chrome not found; skipping UI screenshots")
        return

    # Verify server reachable
    urllib.request.urlopen(f"{base_url}/api/health", timeout=5)
    temp_dir = ROOT_DIR / "docs" / ".chrome_tmp_ui"
    temp_dir.mkdir(parents=True, exist_ok=True)

    tabs = [
        ("ui_live_lab.png", f"{base_url}/?tab=analyzer"),
        ("ui_batch_analyzer.png", f"{base_url}/?tab=batch"),
        ("ui_benchmarks.png", f"{base_url}/?tab=benchmarks"),
        ("ui_eda_explorer.png", f"{base_url}/?tab=eda"),
    ]
    for fname, url in tabs:
        out_path = FIGURES_DIR / fname
        cmd = [
            str(chrome),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1360,960",
            "--virtual-time-budget=3500",
            f"--user-data-dir={temp_dir}",
            f"--screenshot={out_path}",
            url,
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        if out_path.exists():
            print(f"Captured {out_path.name} ({out_path.stat().st_size/1024:.1f} KB)")
        time.sleep(0.3)


if __name__ == "__main__":
    generate_eda_figures()
