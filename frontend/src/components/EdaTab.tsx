import React, { useState } from "react";
import { BarChart2 } from "lucide-react";
import { BenchmarksResponse } from "../types";
import { HistogramChart } from "./Charts";

export const EdaTab: React.FC<{ data: BenchmarksResponse | null }> = ({ data }) => {
  const [ngramTab, setNgramTab] = useState<"unigrams" | "bigrams" | "trigrams">("bigrams");

  if (!data) {
    return <div className="card">Loading EDA statistics...</div>;
  }

  const { eda } = data;
  const posList =
    ngramTab === "unigrams"
      ? eda.top_unigrams_pos
      : ngramTab === "bigrams"
        ? eda.top_bigrams_pos
        : eda.top_trigrams_pos;
  const negList =
    ngramTab === "unigrams"
      ? eda.top_unigrams_neg
      : ngramTab === "bigrams"
        ? eda.top_bigrams_neg
        : eda.top_trigrams_neg;

  const maxPos = Math.max(1, ...posList.map((d) => d.count));
  const maxNeg = Math.max(1, ...negList.map((d) => d.count));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Total Corpus Reviews</div>
          <div className="kpi-value">{eda.total_samples.toLocaleString()}</div>
          <div className="kpi-note">50% Positive / 50% Negative</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Review Length</div>
          <div className="kpi-value">{eda.avg_word_count} words</div>
          <div className="kpi-note">Clean token count</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">95th Percentile Length</div>
          <div className="kpi-value">{eda.p95_word_count} words</div>
          <div className="kpi-note">Justifies maxlen = {data.max_len}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Neural Vocabulary Size</div>
          <div className="kpi-value">{data.vocab_size.toLocaleString()}</div>
          <div className="kpi-note">Built strictly on train split</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">
            <BarChart2 size={17} color="#10b981" /> Word Count Distribution (Positive vs. Negative)
          </h3>
          <p className="card-sub">Green = Positive reviews, Red = Negative reviews.</p>
          <HistogramChart data={eda.word_length_hist} xLabel="Word Count Bins" />
        </div>
        <div className="card">
          <h3 className="card-title">
            <BarChart2 size={17} color="#3b82f6" /> Character Count Distribution
          </h3>
          <p className="card-sub">Green = Positive reviews, Red = Negative reviews.</p>
          <HistogramChart data={eda.char_length_hist} xLabel="Character Length Bins" />
        </div>
      </div>

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div>
            <h3 className="card-title">N-Gram Polarity Drivers (Unigram / Bigram / Trigram Analysis)</h3>
            <p className="card-sub">
              Replaces the low-resolution plots in Chapter 4 with live corpus frequency analysis.
            </p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            {(["unigrams", "bigrams", "trigrams"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                className={`sample-pill ${ngramTab === tab ? "active" : ""}`}
                onClick={() => setNgramTab(tab)}
              >
                {tab.charAt(0).toUpperCase() + tab.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-2" style={{ marginTop: 12 }}>
          <div>
            <h4 style={{ margin: "0 0 10px", color: "#6ee7b7", fontSize: "0.9rem" }}>
              Top Positive {ngramTab}
            </h4>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {posList.map((item) => (
                <div key={item.term}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: 3 }}>
                    <span className="mono">{item.term}</span>
                    <span className="mono" style={{ color: "#94a3b8" }}>{item.count}</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${(item.count / maxPos) * 100}%`, background: "#10b981" }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 style={{ margin: "0 0 10px", color: "#fca5a5", fontSize: "0.9rem" }}>
              Top Negative {ngramTab}
            </h4>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {negList.map((item) => (
                <div key={item.term}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: 3 }}>
                    <span className="mono">{item.term}</span>
                    <span className="mono" style={{ color: "#94a3b8" }}>{item.count}</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${(item.count / maxNeg) * 100}%`, background: "#ef4444" }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
