import React, { useState } from "react";
import { AlertTriangle, Award, BarChart3, ShieldCheck } from "lucide-react";
import { BenchmarksResponse } from "../types";
import { AccuracyF1Chart, LearningCurvesChart, RocCurvesChart } from "./Charts";

export const BenchmarksTab: React.FC<{ data: BenchmarksResponse | null }> = ({ data }) => {
  const [selectedCmId, setSelectedCmId] = useState<string>("bilstm_attention");

  if (!data) {
    return <div className="card">Loading benchmark telemetry...</div>;
  }

  const overfitCurve = data.learning_curves["std_lstm_overfit"];
  const regCurve = data.learning_curves["bilstm_attention"];
  const cmModel = data.models.find((m) => m.id === selectedCmId) || data.models[0];
  const cm = cmModel.metrics.confusion_matrix;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="callout-info">
        <strong>Dataset & Evaluation Split:</strong> {data.dataset_source} — Train:{" "}
        <span className="mono">{data.splits.train}</span> | Val:{" "}
        <span className="mono">{data.splits.val}</span> | Held-Out Test:{" "}
        <span className="mono">{data.splits.test}</span> | Vocab:{" "}
        <span className="mono">{data.vocab_size}</span> | Max Seq Len:{" "}
        <span className="mono">{data.max_len}</span>
      </div>

      {/* Accuracy & F1 Chart */}
      <div className="card">
        <h2 className="card-title">
          <BarChart3 size={18} color="#3b82f6" /> Held-Out Test Performance: Classical ML vs. ANN vs. RNN/Hybrid
        </h2>
        <p className="card-sub">
          Blue bars show Accuracy (%) and green bars show F1-Score (%). Notice the unregularized LSTM baseline (red/orange) suffers from overfitting compared to regularized BiLSTM + Attention.
        </p>
        <AccuracyF1Chart models={data.models} />
      </div>

      {/* Complete Metrics Table */}
      <div className="card">
        <h3 className="card-title">
          <Award size={17} color="#f59e0b" /> Quantitative Evaluation Matrix
        </h3>
        <div style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Family</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
                <th>Params</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {data.models.map((m) => (
                <tr key={m.id}>
                  <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                  <td style={{ color: "#94a3b8" }}>{m.family}</td>
                  <td className="mono">{(m.metrics.accuracy * 100).toFixed(2)}%</td>
                  <td className="mono">{(m.metrics.precision * 100).toFixed(2)}%</td>
                  <td className="mono">{(m.metrics.recall * 100).toFixed(2)}%</td>
                  <td className="mono">{(m.metrics.f1 * 100).toFixed(2)}%</td>
                  <td className="mono">{m.metrics.roc_auc.toFixed(4)}</td>
                  <td className="mono">{m.metrics.pr_auc.toFixed(4)}</td>
                  <td className="mono">{m.metrics.parameters.toLocaleString()}</td>
                  <td className="mono">{m.metrics.latency_ms.toFixed(3)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Overfitting Ablation */}
      {overfitCurve && regCurve && (
        <div className="card">
          <h3 className="card-title">
            <AlertTriangle size={17} color="#f59e0b" /> Overfitting Diagnosis & Regularization Ablation (Thesis Chapter 5 Correction)
          </h3>
          <p className="card-sub">
            The original thesis trained an unregularized LSTM for 20 epochs where validation loss surged while training loss approached zero. Below compares the unregularized LSTM (red) against our regularized BiLSTM + Self-Attention with Dropout (0.35), AdamW Weight Decay, Gradient Clipping, and Early Stopping (green).
          </p>
          <div className="grid-2">
            <div>
              <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: 6 }}>
                Binary Cross-Entropy Loss (Train dashed vs. Val solid)
              </div>
              <LearningCurvesChart overfit={overfitCurve} regularized={regCurve} metric="loss" />
            </div>
            <div>
              <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: 6 }}>
                Classification Accuracy (%) (Train dashed vs. Val solid)
              </div>
              <LearningCurvesChart overfit={overfitCurve} regularized={regCurve} metric="acc" />
            </div>
          </div>
        </div>
      )}

      {/* Confusion Matrix + ROC Curves */}
      <div className="grid-2">
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h3 className="card-title">Confusion Matrix</h3>
            <select
              className="select-input"
              value={selectedCmId}
              onChange={(e) => setSelectedCmId(e.target.value)}
            >
              {data.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.display_name}
                </option>
              ))}
            </select>
          </div>
          <p className="card-sub">Test-set TN / FP / FN / TP breakdown for {cmModel.display_name}.</p>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 10,
              marginTop: 10,
            }}
          >
            <div className="kpi-card" style={{ borderColor: "rgba(16,185,129,0.4)", background: "rgba(16,185,129,0.08)" }}>
              <div className="kpi-label">True Negative (TN)</div>
              <div className="kpi-value mono">{cm[0][0]}</div>
              <div className="kpi-note">Actual Neg → Pred Neg</div>
            </div>
            <div className="kpi-card" style={{ borderColor: "rgba(239,68,68,0.35)", background: "rgba(239,68,68,0.07)" }}>
              <div className="kpi-label">False Positive (FP)</div>
              <div className="kpi-value mono">{cm[0][1]}</div>
              <div className="kpi-note">Actual Neg → Pred Pos</div>
            </div>
            <div className="kpi-card" style={{ borderColor: "rgba(239,68,68,0.35)", background: "rgba(239,68,68,0.07)" }}>
              <div className="kpi-label">False Negative (FN)</div>
              <div className="kpi-value mono">{cm[1][0]}</div>
              <div className="kpi-note">Actual Pos → Pred Neg</div>
            </div>
            <div className="kpi-card" style={{ borderColor: "rgba(16,185,129,0.4)", background: "rgba(16,185,129,0.08)" }}>
              <div className="kpi-label">True Positive (TP)</div>
              <div className="kpi-value mono">{cm[1][1]}</div>
              <div className="kpi-note">Actual Pos → Pred Pos</div>
            </div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">ROC Curves Across Model Families</h3>
          <p className="card-sub">Receiver Operating Characteristic discrimination across all thresholds.</p>
          <RocCurvesChart models={data.models} />
        </div>
      </div>

      {/* Linguistic Stress Test Table */}
      <div className="card">
        <h3 className="card-title">
          <ShieldCheck size={17} color="#10b981" /> Linguistic Stress-Test Suite (Negation, Contrast & Idioms)
        </h3>
        <p className="card-sub">
          Evaluates models on challenging non-bag-of-words phenomena that naive classifiers often mispredict.
        </p>
        <div style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Category</th>
                <th>Review Text</th>
                <th>Expected</th>
                <th>Linear SVM</th>
                <th>Deep ANN</th>
                <th>BiLSTM+Attn</th>
                <th>CNN-BiLSTM</th>
              </tr>
            </thead>
            <tbody>
              {data.stress_tests.map((st, idx) => {
                const renderCell = (prob: number) => {
                  const pred = prob >= 0.5 ? "Positive" : "Negative";
                  const ok = pred === st.expected;
                  return (
                    <span className={`badge ${ok ? "badge-pos" : "badge-neg"}`}>
                      {pred} ({(prob * 100).toFixed(0)}%)
                    </span>
                  );
                };
                return (
                  <tr key={idx}>
                    <td style={{ fontWeight: 600, color: "#fbbf24" }}>{st.category}</td>
                    <td style={{ maxWidth: 360 }}>{st.text}</td>
                    <td>
                      <span className={`badge ${st.expected === "Positive" ? "badge-pos" : "badge-neg"}`}>
                        {st.expected}
                      </span>
                    </td>
                    <td>{renderCell(st.linear_svm_prob)}</td>
                    <td>{renderCell(st.ann_mlp_prob)}</td>
                    <td>{renderCell(st.bilstm_attention_prob)}</td>
                    <td>{renderCell(st.cnn_bilstm_hybrid_prob)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
