import React, { useEffect, useRef, useState } from "react";
import { Download, FileSpreadsheet, Play, Upload } from "lucide-react";
import { BatchResponse } from "../types";

const DEFAULT_BATCH = `An extraordinary triumph of cinema with unforgettable acting and haunting music.
Not bad at all! Despite slow pacing early on, the emotional finale completely won me over.
Two hours of my life I will never get back. Wooden dialogue and cheap CGI throughout.
Although the cinematography looks great, the plot is predictable and utterly lifeless.
A gripping thriller from start to finish; razor-sharp writing and stellar direction.`;

export const BatchAnalyzerTab: React.FC<{
  models: { id: string; name: string }[];
}> = ({ models }) => {
  const [batchText, setBatchText] = useState<string>(DEFAULT_BATCH);
  const [modelId, setModelId] = useState<string>("ensemble");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchResponse | null>(null);
  const didAutoRun = useRef<boolean>(false);

  useEffect(() => {
    if (!didAutoRun.current) {
      didAutoRun.current = true;
      void runBatch();
    }
  }, []);

  const runBatch = async () => {
    const reviews = batchText
      .split(/\r?\n/)
      .map((r) => r.trim())
      .filter(Boolean);
    if (!reviews.length) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/analyze/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviews, model_id: modelId }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Batch analysis failed" }));
        throw new Error(err.detail || "Batch analysis failed");
      }
      setResult(await res.json());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Batch error");
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("model_id", modelId);
      const res = await fetch("/api/analyze/csv", { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "CSV upload failed" }));
        throw new Error(err.detail || "CSV upload failed");
      }
      setResult(await res.json());
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Upload error");
    } finally {
      setLoading(false);
    }
  };

  const exportCsv = () => {
    if (!result) return;
    const header = "index,sentiment,positive_prob,confidence,latency_ms,review\n";
    const rows = result.items
      .map(
        (r) =>
          `${r.index},${r.sentiment},${r.positive_prob},${r.confidence},${r.latency_ms},"${r.review.replace(/"/g, '""')}"`
      )
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "cinepulse_batch_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="card">
        <h2 className="card-title">
          <FileSpreadsheet size={18} color="#3b82f6" /> Batch Movie Review & CSV Analyzer
        </h2>
        <p className="card-sub">
          Analyze up to 200 reviews in a single pass—paste one review per line or upload a `.csv` / `.txt` dataset to compute aggregate polarity, aspect ratings, and exportable reports.
        </p>

        <textarea
          className="textarea"
          style={{ minHeight: 150 }}
          value={batchText}
          onChange={(e) => setBatchText(e.target.value)}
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
            <select
              className="select-input"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
            <label className="btn-secondary" style={{ cursor: "pointer" }}>
              <Upload size={15} /> Upload CSV / TXT
              <input
                type="file"
                accept=".csv,.txt"
                style={{ display: "none" }}
                onChange={handleFileUpload}
              />
            </label>
          </div>

          <button type="button" className="btn-primary" disabled={loading} onClick={runBatch}>
            <Play size={15} /> {loading ? "Processing Batch..." : "Run Batch Inference"}
          </button>
        </div>

        {error && (
          <div className="callout-warn" style={{ marginTop: 12 }}>
            {error}
          </div>
        )}
      </div>

      {result && (
        <>
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Reviews Processed</div>
              <div className="kpi-value">{result.total_reviews}</div>
              <div className="kpi-note">{result.model_used}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Positive Share</div>
              <div className="kpi-value" style={{ color: "#10b981" }}>
                {(result.positive_ratio * 100).toFixed(1)}%
              </div>
              <div className="kpi-note">
                {result.positive_count} positive / {result.negative_count} negative
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Total Batch Time</div>
              <div className="kpi-value mono">{result.total_latency_ms.toFixed(1)} ms</div>
              <div className="kpi-note">
                Avg {(result.total_latency_ms / result.total_reviews).toFixed(2)} ms/review
              </div>
            </div>
            <div className="kpi-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div className="kpi-label">Export Report</div>
              <button type="button" className="btn-secondary" onClick={exportCsv}>
                <Download size={15} /> Download CSV
              </button>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Aggregate Aspect Sentiment Summary</h3>
            <div className="grid-3" style={{ marginTop: 12 }}>
              {result.aspect_summary.map((a) => (
                <div key={a.aspect} className="kpi-card">
                  <div className="kpi-label">{a.aspect}</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                    {a.avg_sentiment_score !== null
                      ? `${(a.avg_sentiment_score * 100).toFixed(1)}% Pos`
                      : "No Mentions"}
                  </div>
                  <div className="kpi-note">{a.mentions} mention(s) detected</div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Per-Review Predictions</h3>
            <div style={{ overflowX: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Review Excerpt</th>
                    <th>Verdict</th>
                    <th>Pos Prob</th>
                    <th>Aspects Detected</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {result.items.map((item) => (
                    <tr key={item.index}>
                      <td className="mono">{item.index}</td>
                      <td style={{ maxWidth: 440 }}>{item.review}</td>
                      <td>
                        <span className={`badge ${item.sentiment === "Positive" ? "badge-pos" : "badge-neg"}`}>
                          {item.sentiment}
                        </span>
                      </td>
                      <td className="mono">{(item.positive_prob * 100).toFixed(1)}%</td>
                      <td>
                        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                          {item.aspects_mentioned.length ? (
                            item.aspects_mentioned.map((a) => (
                              <span
                                key={a.aspect}
                                className={`badge ${
                                  a.sentiment === "Positive"
                                    ? "badge-pos"
                                    : a.sentiment === "Negative"
                                      ? "badge-neg"
                                      : "badge-neutral"
                                }`}
                              >
                                {a.aspect.split(" ")[0]}
                              </span>
                            ))
                          ) : (
                            <span style={{ color: "#64748b", fontSize: "0.78rem" }}>General</span>
                          )}
                        </div>
                      </td>
                      <td className="mono">{item.latency_ms.toFixed(2)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
