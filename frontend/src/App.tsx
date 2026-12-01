import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Database,
  FileSpreadsheet,
  Film,
  Sparkles,
} from "lucide-react";
import {
  BenchmarksResponse,
  SampleReview,
} from "./types";
import { LiveAnalyzerTab } from "./components/LiveAnalyzerTab";
import { BatchAnalyzerTab } from "./components/BatchAnalyzerTab";
import { BenchmarksTab } from "./components/BenchmarksTab";
import { EdaTab } from "./components/EdaTab";

type TabId = "analyzer" | "batch" | "benchmarks" | "eda";

export const App: React.FC = () => {
  const initialTab = (() => {
    const param = new URLSearchParams(window.location.search).get("tab");
    if (param === "batch" || param === "benchmarks" || param === "eda") return param;
    return "analyzer";
  })();
  const [activeTab, setActiveTab] = useState<TabId>(initialTab);
  const [samples, setSamples] = useState<SampleReview[]>([]);
  const [models, setModels] = useState<{ id: string; name: string; family: string }[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [apiHealthy, setApiHealthy] = useState<boolean>(false);

  useEffect(() => {
    Promise.all([
      fetch("/api/health").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/models").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/samples").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/benchmarks").then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([health, modRes, sampRes, benchRes]) => {
        setApiHealthy(Boolean(health?.status === "healthy"));
        if (modRes?.models) setModels(modRes.models);
        if (sampRes?.samples) setSamples(sampRes.samples);
        if (benchRes) setBenchmarks(benchRes);
      })
      .catch(() => setApiHealthy(false));
  }, []);

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: "analyzer", label: "Live Sentiment Lab", icon: <Sparkles size={16} /> },
    { id: "batch", label: "Batch & CSV Analyzer", icon: <FileSpreadsheet size={16} /> },
    { id: "benchmarks", label: "Benchmarks & Ablation", icon: <BarChart3 size={16} /> },
    { id: "eda", label: "Corpus EDA", icon: <Database size={16} /> },
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">
            <Film size={22} />
          </div>
          <div>
            <h1 className="brand-title">CinePulse Sentiment AI</h1>
            <p className="brand-sub">
              Movie Review Sentiment Intelligence • ANN, BiLSTM-Attention & Hybrid CNN-RNN
            </p>
          </div>
        </div>

        <div className="status-pill">
          <span className="status-dot" style={{ background: apiHealthy ? "#10b981" : "#f59e0b" }} />
          {apiHealthy ? `${models.length} Models Online` : "Connecting to Inference Engine..."}
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Main sections">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`nav-tab ${activeTab === t.id ? "active" : ""}`}
            onClick={() => setActiveTab(t.id)}
          >
            {t.icon} {t.label}
          </button>
        ))}
      </nav>

      <main>
        {activeTab === "analyzer" && (
          <LiveAnalyzerTab samples={samples} models={models} />
        )}
        {activeTab === "batch" && <BatchAnalyzerTab models={models} />}
        {activeTab === "benchmarks" && <BenchmarksTab data={benchmarks} />}
        {activeTab === "eda" && <EdaTab data={benchmarks} />}
      </main>
    </div>
  );
};

export default App;
