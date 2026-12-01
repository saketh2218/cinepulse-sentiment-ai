import React from "react";
import { BenchmarkModel, LearningCurve } from "../types";

export const AccuracyF1Chart: React.FC<{ models: BenchmarkModel[] }> = ({ models }) => {
  const w = 720;
  const h = 300;
  const padL = 185;
  const padR = 45;
  const padT = 18;
  const padB = 28;
  const innerW = w - padL - padR;
  const rowH = (h - padT - padB) / Math.max(1, models.length);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[50, 60, 70, 80, 90, 100].map((tick) => {
        const x = padL + ((tick - 50) / 50) * innerW;
        return (
          <g key={tick}>
            <line x1={x} y1={padT} x2={x} y2={h - padB} stroke="#1f2d45" strokeDasharray="3 3" />
            <text x={x} y={h - 8} fill="#64748b" fontSize="10" textAnchor="middle">
              {tick}%
            </text>
          </g>
        );
      })}
      {models.map((m, idx) => {
        const y = padT + idx * rowH;
        const accPct = Math.max(50, m.metrics.accuracy * 100);
        const f1Pct = Math.max(50, m.metrics.f1 * 100);
        const accW = ((accPct - 50) / 50) * innerW;
        const f1W = ((f1Pct - 50) / 50) * innerW;
        const isOverfit = m.id === "std_lstm_overfit";
        return (
          <g key={m.id}>
            <text x={padL - 8} y={y + rowH * 0.52} fill="#cbd5e1" fontSize="10.5" textAnchor="end">
              {m.display_name}
            </text>
            <rect
              x={padL}
              y={y + 4}
              width={Math.max(2, accW)}
              height={Math.max(6, rowH * 0.34)}
              rx={3}
              fill={isOverfit ? "#ef4444" : "#3b82f6"}
            />
            <rect
              x={padL}
              y={y + 4 + rowH * 0.38}
              width={Math.max(2, f1W)}
              height={Math.max(6, rowH * 0.34)}
              rx={3}
              fill={isOverfit ? "#f97316" : "#10b981"}
            />
            <text x={padL + accW + 5} y={y + rowH * 0.33} fill="#93c5fd" fontSize="9.5">
              {(m.metrics.accuracy * 100).toFixed(1)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const LearningCurvesChart: React.FC<{
  overfit: LearningCurve;
  regularized: LearningCurve;
  metric: "loss" | "acc";
}> = ({ overfit, regularized, metric }) => {
  const w = 520;
  const h = 250;
  const padL = 46;
  const padR = 18;
  const padT = 20;
  const padB = 34;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const oTrain = metric === "loss" ? overfit.train_loss : overfit.train_acc.map((v) => v * 100);
  const oVal = metric === "loss" ? overfit.val_loss : overfit.val_acc.map((v) => v * 100);
  const rTrain = metric === "loss" ? regularized.train_loss : regularized.train_acc.map((v) => v * 100);
  const rVal = metric === "loss" ? regularized.val_loss : regularized.val_acc.map((v) => v * 100);

  const allVals = [...oTrain, ...oVal, ...rTrain, ...rVal];
  const minY = metric === "loss" ? 0 : Math.max(40, Math.floor(Math.min(...allVals) - 4));
  const maxY = metric === "loss" ? Math.max(0.8, Math.ceil(Math.max(...allVals) * 10) / 10) : 100;
  const maxEpoch = Math.max(oTrain.length, rTrain.length, 2);

  const toPath = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = padL + (i / (maxEpoch - 1)) * innerW;
        const y = padT + (1 - (v - minY) / Math.max(1e-6, maxY - minY)) * innerH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const ticks = 4;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {Array.from({ length: ticks + 1 }).map((_, idx) => {
        const ratio = idx / ticks;
        const val = maxY - ratio * (maxY - minY);
        const y = padT + ratio * innerH;
        return (
          <g key={idx}>
            <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1f2d45" strokeDasharray="3 3" />
            <text x={padL - 6} y={y + 3} fill="#64748b" fontSize="10" textAnchor="end">
              {metric === "loss" ? val.toFixed(2) : `${val.toFixed(0)}%`}
            </text>
          </g>
        );
      })}
      <path d={toPath(oTrain)} fill="none" stroke="#94a3b8" strokeWidth="1.6" strokeDasharray="4 3" />
      <path d={toPath(oVal)} fill="none" stroke="#ef4444" strokeWidth="2.3" />
      <path d={toPath(rTrain)} fill="none" stroke="#60a5fa" strokeWidth="1.6" strokeDasharray="4 3" />
      <path d={toPath(rVal)} fill="none" stroke="#10b981" strokeWidth="2.5" />
      <text x={w / 2} y={h - 6} fill="#94a3b8" fontSize="10.5" textAnchor="middle">
        Training Epochs (1 to {maxEpoch})
      </text>
    </svg>
  );
};

export const RocCurvesChart: React.FC<{ models: BenchmarkModel[] }> = ({ models }) => {
  const w = 440;
  const h = 290;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const colors = ["#64748b", "#0ea5e9", "#f59e0b", "#a855f7", "#ec4899", "#ef4444", "#10b981", "#3b82f6"];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const x = padL + t * innerW;
        const y = padT + (1 - t) * innerH;
        return (
          <g key={t}>
            <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1f2d45" strokeDasharray="3 3" />
            <line x1={x} y1={padT} x2={x} y2={h - padB} stroke="#1f2d45" strokeDasharray="3 3" />
            <text x={x} y={h - 14} fill="#64748b" fontSize="9.5" textAnchor="middle">
              {t.toFixed(2)}
            </text>
            <text x={padL - 6} y={y + 3} fill="#64748b" fontSize="9.5" textAnchor="end">
              {t.toFixed(2)}
            </text>
          </g>
        );
      })}
      <line x1={padL} y1={padT + innerH} x2={padL + innerW} y2={padT} stroke="#475569" strokeDasharray="4 4" />
      {models.map((m, i) => {
        const { fpr, tpr } = m.metrics.roc_curve;
        const d = fpr
          .map((xVal, idx) => {
            const px = padL + xVal * innerW;
            const py = padT + (1 - tpr[idx]) * innerH;
            return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
          })
          .join(" ");
        return <path key={m.id} d={d} fill="none" stroke={colors[i % colors.length]} strokeWidth="2" />;
      })}
      <text x={w / 2} y={h - 2} fill="#94a3b8" fontSize="10" textAnchor="middle">
        False Positive Rate (1 - Specificity)
      </text>
    </svg>
  );
};

export const HistogramChart: React.FC<{
  data: { range: string; positive: number; negative: number }[];
  xLabel: string;
}> = ({ data, xLabel }) => {
  const w = 520;
  const h = 230;
  const padL = 42;
  const padR = 14;
  const padT = 14;
  const padB = 38;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const maxVal = Math.max(10, ...data.flatMap((d) => [d.positive, d.negative]));
  const groupW = innerW / Math.max(1, data.length);
  const barW = Math.max(8, groupW * 0.34);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[0, 0.5, 1].map((t) => {
        const y = padT + (1 - t) * innerH;
        return (
          <g key={t}>
            <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1f2d45" strokeDasharray="3 3" />
            <text x={padL - 5} y={y + 3} fill="#64748b" fontSize="9.5" textAnchor="end">
              {Math.round(t * maxVal)}
            </text>
          </g>
        );
      })}
      {data.map((d, i) => {
        const cx = padL + i * groupW + groupW / 2;
        const hp = (d.positive / maxVal) * innerH;
        const hn = (d.negative / maxVal) * innerH;
        return (
          <g key={d.range}>
            <rect x={cx - barW - 1} y={padT + innerH - hp} width={barW} height={hp} rx={2} fill="#10b981" />
            <rect x={cx + 1} y={padT + innerH - hn} width={barW} height={hn} rx={2} fill="#ef4444" />
            <text x={cx} y={h - 18} fill="#94a3b8" fontSize="9" textAnchor="middle">
              {d.range}
            </text>
          </g>
        );
      })}
      <text x={w / 2} y={h - 3} fill="#64748b" fontSize="10" textAnchor="middle">
        {xLabel}
      </text>
    </svg>
  );
};
