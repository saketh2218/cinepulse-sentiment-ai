import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Brain,
  CheckCircle2,
  Cpu,
  Layers,
  Sparkles,
  XCircle,
} from "lucide-react";
import { AnalyzeResponse, SampleReview } from "../types";

interface Props {
  samples: SampleReview[];
  models: { id: string; name: string; family: string }[];
}

export const LiveAnalyzerTab: React.FC<Props> = ({ samples, models }) => {
  const [text, setText] = useState<string>(
    samples[0]?.text ||
      "The lead actors deliver deeply nuanced and unforgettable performances, while the cinematography is breathtaking. Despite a substantial runtime, the pacing is taut and gripping."
  );
  const [selectedModel, setSelectedModel] = useState<string>("ensemble");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const didAutoRun = useRef<boolean>(false);

  useEffect(() => {
    if (!didAutoRun.current && samples.length > 0) {
      didAutoRun.current = true;
      const initial = samples[2]?.text || samples[0].text;
      setText(initial);
      void runAnalysis(initial, selectedModel);
    }
  }, [samples]);

  const runAnalysis = async (inputText: string = text, modelId: string = selectedModel) => {
    if (!inputText.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: inputText,
          model_id: modelId,
          compare_all: true,
          include_explainability: true,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Analysis failed" }));
        throw new Error(err.detail || "Analysis failed");
      }
      const data: AnalyzeResponse = await res.json();
      setResult(data);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to connect to API");
    } finally {
      setLoading(false);
    }
  };

  const primary = result?.primary;
  const isPos = primary?.sentiment === "Positive";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="card">
        <h2 className="card-title">
          <Sparkles size={18} color="#f59e0b" /> Interactive Movie Review Sentiment & Explainability Lab
        </h2>
        <p className="card-sub">
          Evaluate any review using our trained PyTorch BiLSTM + Self-Attention, 1D-CNN Hybrid, Deep ANN, or Classical TF-IDF models with token saliency and clause-level ABSA.
        </p>

        <div className="pill-row">
          {samples.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`sample-pill ${text === s.text ? "active" : ""}`}
              onClick={() => {
                setText(s.text);
                runAnalysis(s.text, selectedModel);
              }}
            >
              {s.label}: {s.title}
            </button>
          ))}
        </div>

        <textarea
          className="textarea"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste or type a movie review (supports negation, mixed clauses, HTML tags, and aspect commentary)..."
        />

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            marginTop: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <label style={{ fontSize: "0.84rem", color: "#94a3b8" }}>Primary Model:</label>
            <select
              className="select-input"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.family})
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={loading || text.trim().length < 3}
            onClick={() => runAnalysis()}
          >
            <Brain size={16} /> {loading ? "Running Neural Inference..." : "Analyze Review"}
          </button>
        </div>

        {error && (
          <div className="callout-warn" style={{ marginTop: 12 }}>
            {error}
          </div>
        )}
      </div>

      {result && primary && (
        <>
          {/* KPI Verdict Row */}
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Predicted Sentiment</div>
              <div
                className="kpi-value"
                style={{
                  color: isPos ? "#10b981" : "#ef4444",
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                {isPos ? <CheckCircle2 size={22} /> : <XCircle size={22} />}
                {primary.sentiment}
              </div>
              <div className="kpi-note">{primary.polarity_strength}</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">Model Confidence</div>
              <div className="kpi-value">{(primary.confidence * 100).toFixed(1)}%</div>
              <div className="progress-track" style={{ marginTop: 8 }}>
                <div
                  className="progress-fill"
                  style={{
                    width: `${primary.confidence * 100}%`,
                    background: isPos ? "#10b981" : "#ef4444",
                  }}
                />
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">Positive Probability</div>
              <div className="kpi-value mono">{(primary.positive_prob * 100).toFixed(2)}%</div>
              <div className="kpi-note">Negative: {(primary.negative_prob * 100).toFixed(2)}%</div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">Inference Latency</div>
              <div className="kpi-value mono">{primary.latency_ms.toFixed(2)} ms</div>
              <div className="kpi-note">{primary.name}</div>
            </div>
          </div>

          <div className="grid-2">
            {/* Token-Level Explainability */}
            <div className="card">
              <h3 className="card-title">
                <Activity size={17} color="#38bdf8" /> Token-Level Attention & Occlusion Saliency
              </h3>
              <p className="card-sub">
                Combines BiLSTM Bahdanau attention weights with leave-one-out probability deltas. Hover any token for exact weight and impact.
              </p>
              <div className="token-cloud">
                {(result.token_explanations || []).map((tok, idx) => {
                  let bg = "rgba(148, 163, 184, 0.08)";
                  let border = "rgba(148, 163, 184, 0.2)";
                  let color = "#cbd5e1";

                  if (tok.role === "negation" || tok.role === "contrast") {
                    bg = "rgba(245, 158, 11, 0.16)";
                    border = "rgba(245, 158, 11, 0.45)";
                    color = "#fde68a";
                  } else if (tok.impact > 0.12) {
                    const alpha = Math.min(0.42, 0.1 + tok.impact * 0.35);
                    bg = `rgba(16, 185, 129, ${alpha.toFixed(2)})`;
                    border = "rgba(16, 185, 129, 0.45)";
                    color = "#a7f3d0";
                  } else if (tok.impact < -0.12) {
                    const alpha = Math.min(0.42, 0.1 + Math.abs(tok.impact) * 0.35);
                    bg = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
                    border = "rgba(239, 68, 68, 0.45)";
                    color = "#fecaca";
                  }
                  return (
                    <span
                      key={`${tok.token}-${idx}`}
                      className="token-chip"
                      style={{ background: bg, borderColor: border, color }}
                      title={`Token: "${tok.token}" | Attention: ${(tok.attention * 100).toFixed(1)}% | Impact ΔP: ${(tok.raw_delta * 100).toFixed(2)}%`}
                    >
                      {tok.token}
                      {tok.attention >= 0.55 && (
                        <span style={{ fontSize: "0.68rem", opacity: 0.75 }} className="mono">
                          •{(tok.attention * 10).toFixed(0)}
                        </span>
                      )}
                    </span>
                  );
                })}
              </div>
              <div style={{ display: "flex", gap: 14, flexWrap: "wrap", marginTop: 14, fontSize: "0.76rem", color: "#94a3b8" }}>
                <span><span style={{ color: "#10b981" }}>■</span> Positive Driver</span>
                <span><span style={{ color: "#ef4444" }}>■</span> Negative Driver</span>
                <span><span style={{ color: "#f59e0b" }}>■</span> Negation / Contrast Cue</span>
                <span>•N = High Attention Focus</span>
              </div>
            </div>

            {/* Aspect-Based Sentiment Analysis (ABSA) */}
            <div className="card">
              <h3 className="card-title">
                <Layers size={17} color="#10b981" /> Aspect-Based Sentiment Breakdown (ABSA)
              </h3>
              <p className="card-sub">
                Segments discourse clauses and evaluates each mentioned film dimension with the trained BiLSTM + Linear SVM scorer.
              </p>
              <div style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                {(result.aspects || []).map((asp) => {
                  const pct = asp.score !== null ? asp.score * 100 : 0;
                  const badgeCls = !asp.mentioned
                    ? "badge-muted"
                    : asp.sentiment === "Positive"
                      ? "badge-pos"
                      : asp.sentiment === "Negative"
                        ? "badge-neg"
                        : "badge-neutral";
                  return (
                    <div
                      key={asp.aspect_id}
                      style={{
                        background: "#0b111d",
                        border: "1px solid #1f2d45",
                        borderRadius: 10,
                        padding: "10px 12px",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                        <strong style={{ fontSize: "0.88rem" }}>{asp.aspect}</strong>
                        <span className={`badge ${badgeCls}`}>
                          {asp.sentiment}
                          {asp.score !== null ? ` (${pct.toFixed(0)}%)` : ""}
                        </span>
                      </div>
                      {asp.mentioned && asp.score !== null && (
                        <>
                          <div className="progress-track" style={{ marginTop: 7 }}>
                            <div
                              className="progress-fill"
                              style={{
                                width: `${pct}%`,
                                background:
                                  asp.sentiment === "Positive"
                                    ? "#10b981"
                                    : asp.sentiment === "Negative"
                                      ? "#ef4444"
                                      : "#f59e0b",
                              }}
                            />
                          </div>
                          {asp.evidence && (
                            <div style={{ fontSize: "0.76rem", color: "#94a3b8", marginTop: 5 }}>
                              Clause: “{asp.evidence}”
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Multi-Model Consensus Table */}
          <div className="card">
            <h3 className="card-title">
              <Cpu size={17} color="#f59e0b" /> Cross-Architecture Consensus (Classical ML vs. ANN vs. RNN/Hybrid)
            </h3>
            <p className="card-sub">
              Compare how every model in the thesis responds to this exact input in real time.
            </p>
            <div style={{ overflowX: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Architecture Family</th>
                    <th>Prediction</th>
                    <th>Positive Prob.</th>
                    <th>Confidence</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {result.model_comparison.map((m) => (
                    <tr key={m.model_id}>
                      <td style={{ fontWeight: 600 }}>{m.name}</td>
                      <td style={{ color: "#94a3b8" }}>{m.family}</td>
                      <td>
                        <span className={`badge ${m.sentiment === "Positive" ? "badge-pos" : "badge-neg"}`}>
                          {m.sentiment}
                        </span>
                      </td>
                      <td style={{ minWidth: 160 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <div className="progress-track" style={{ flex: 1 }}>
                            <div
                              className="progress-fill"
                              style={{
                                width: `${m.positive_prob * 100}%`,
                                background: m.sentiment === "Positive" ? "#10b981" : "#ef4444",
                              }}
                            />
                          </div>
                          <span className="mono" style={{ fontSize: "0.8rem", width: 48 }}>
                            {(m.positive_prob * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="mono">{(m.confidence * 100).toFixed(1)}%</td>
                      <td className="mono">{m.latency_ms.toFixed(2)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* NLP Pipeline Inspector */}
          {result.pipeline_inspection && (
            <div className="card">
              <h3 className="card-title">NLP Preprocessing & Negation-Scope Pipeline Inspector</h3>
              <div className="grid-4" style={{ marginTop: 10, marginBottom: 14 }}>
                <div className="kpi-card">
                  <div className="kpi-label">Word / Char Count</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                    {result.pipeline_inspection.raw_word_count}w / {result.pipeline_inspection.raw_char_count}c
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Vocab Coverage</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                    {result.pipeline_inspection.vocab_coverage_pct}%
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Negation Cues</div>
                  <div className="kpi-value" style={{ fontSize: "1rem", color: "#fbbf24" }}>
                    {result.pipeline_inspection.negations_detected.length
                      ? result.pipeline_inspection.negations_detected.join(", ")
                      : "None"}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Contrast Conjunctions</div>
                  <div className="kpi-value" style={{ fontSize: "1rem", color: "#38bdf8" }}>
                    {result.pipeline_inspection.contrast_cues_detected.length
                      ? result.pipeline_inspection.contrast_cues_detected.join(", ")
                      : "None"}
                  </div>
                </div>
              </div>
              <div style={{ fontSize: "0.82rem", color: "#94a3b8" }}>
                <strong>Normalized Sequence:</strong>{" "}
                <span className="mono" style={{ color: "#cbd5e1" }}>
                  {result.pipeline_inspection.normalized_text}
                </span>
              </div>
              <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: 8 }}>
                <strong>Negation-Scoped TF-IDF Tokens:</strong>{" "}
                <span className="mono" style={{ color: "#a5f3fc" }}>
                  {result.pipeline_inspection.negation_scoped_tokens.join(" | ")}
                </span>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
