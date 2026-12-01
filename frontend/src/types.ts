export interface ModelPrediction {
  model_id: string;
  name: string;
  family: string;
  positive_prob: number;
  negative_prob: number;
  sentiment: "Positive" | "Negative";
  confidence: number;
  latency_ms: number;
  polarity_strength?: string;
}

export interface TokenExplanation {
  token: string;
  attention: number;
  impact: number;
  raw_delta: number;
  role: "neutral" | "negation" | "contrast" | "positive_driver" | "negative_driver";
}

export interface AspectResult {
  aspect_id: string;
  aspect: string;
  mentioned: boolean;
  sentiment: string;
  score: number | null;
  evidence: string | null;
}

export interface PipelineInspection {
  raw_char_count: number;
  raw_word_count: number;
  html_tags_stripped: boolean;
  normalized_text: string;
  stopword_filtered_preview: string;
  negation_scoped_tokens: string[];
  negations_detected: string[];
  contrast_cues_detected: string[];
  vocab_coverage_pct: number;
}

export interface AnalyzeResponse {
  primary: ModelPrediction;
  model_comparison: ModelPrediction[];
  token_explanations?: TokenExplanation[];
  aspects?: AspectResult[];
  pipeline_inspection?: PipelineInspection;
}

export interface BatchItem {
  index: number;
  review: string;
  sentiment: "Positive" | "Negative";
  positive_prob: number;
  confidence: number;
  polarity_strength: string;
  latency_ms: number;
  aspects_mentioned: { aspect: string; sentiment: string; score: number }[];
}

export interface BatchResponse {
  model_used: string;
  total_reviews: number;
  positive_count: number;
  negative_count: number;
  positive_ratio: number;
  total_latency_ms: number;
  aspect_summary: { aspect: string; mentions: number; avg_sentiment_score: number | null }[];
  items: BatchItem[];
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  confusion_matrix: number[][];
  roc_curve: { fpr: number[]; tpr: number[] };
  latency_ms: number;
  parameters: number;
}

export interface BenchmarkModel {
  id: string;
  display_name: string;
  family: string;
  metrics: ModelMetrics;
}

export interface LearningCurve {
  train_loss: number[];
  val_loss: number[];
  train_acc: number[];
  val_acc: number[];
}

export interface BenchmarksResponse {
  dataset_source: string;
  splits: { train: number; val: number; test: number };
  vocab_size: number;
  max_len: number;
  models: BenchmarkModel[];
  learning_curves: Record<string, LearningCurve>;
  stress_tests: {
    text: string;
    category: string;
    expected: string;
    linear_svm_prob: number;
    ann_mlp_prob: number;
    bilstm_attention_prob: number;
    cnn_bilstm_hybrid_prob: number;
  }[];
  eda: {
    total_samples: number;
    positive_count: number;
    negative_count: number;
    avg_word_count: number;
    p95_word_count: number;
    word_length_hist: { range: string; positive: number; negative: number }[];
    char_length_hist: { range: string; positive: number; negative: number }[];
    top_unigrams_pos: { term: string; count: number }[];
    top_unigrams_neg: { term: string; count: number }[];
    top_bigrams_pos: { term: string; count: number }[];
    top_bigrams_neg: { term: string; count: number }[];
    top_trigrams_pos: { term: string; count: number }[];
    top_trigrams_neg: { term: string; count: number }[];
  };
}

export interface SampleReview {
  id: string;
  label: string;
  title: string;
  text: string;
}

export interface InternshipInfo {
  project_name: string;
  thesis_title: string;
  student: {
    name: string;
    roll_number: string;
    program: string;
    institution: string;
    university: string;
  };
  supervisor: {
    name: string;
    designation: string;
  };
  internship_highlights: string[];
  tech_stack: { layer: string; tools: string }[];
}
