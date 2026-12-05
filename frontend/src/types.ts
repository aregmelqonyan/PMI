export type Operator = "<=" | "<" | ">=" | ">" | "=";
export type Overall = "pass" | "warn" | "abstain";
export type ReviewStatus = "unreviewed" | "accepted" | "edited" | "rejected";
export type GoldLabel = "requirement" | "non_requirement" | "uncertain";
export type Partition = "unassigned" | "train" | "validation" | "test";
export type SplitName = "train" | "validation" | "test" | "unassigned";
export type AnnotatorRole = "A" | "B" | "adjudicated";

export interface Annotation {
  label: GoldLabel;
  annotator: string;
  note: string | null;
  at: string;
}
export type RequirementType = "functional" | "performance" | "interface" | "safety" | "environmental" | "other";

export interface Constraint {
  parameter: string | null;
  operator: Operator | null;
  value: number | null;
  tolerance: number | null;
  unit: string | null;
  condition: string | null;
  surface_text: string;
  start_char: number | null;
  end_char: number | null;
}

export interface Evidence {
  page: number | null;
  section: string | null;
  block_id: string;
  start_char: number;
  end_char: number;
  quoted_text: string;
  rects: number[][];
}

export interface Requirement {
  requirement_id: string;
  document_id: string;
  source_sha256: string;
  span_id: string;
  source_label: string | null;
  is_requirement: boolean;
  modality: string;
  requirement_type: RequirementType;
  component: string | null;
  action_or_state: string | null;
  negated: boolean;
  condition: string | null;
  exception: string | null;
  constraints: Constraint[];
  evidence: Evidence;
  quality_flags: string[];
  trace: string[];
  method: string;
}

export interface Check {
  id: string;
  label: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface Validation {
  overall: Overall;
  schema_status: string;
  source_alignment_status: string;
  checks: Check[];
}

export type Method = "b0" | "ai";

export interface RecordItem {
  id: string;
  method: Method;
  document_id: string;
  record: Requirement;
  validation: Validation;
  review_status: ReviewStatus;
  reviewer: string | null;
  elapsed_ms: number;
  updated_at: string | null;
  original_overall: Overall;
  original_record?: Requirement | null; // exactly as the method produced it; never changed by review
}

export interface Passage {
  span_id: string;
  document_id: string;
  page: number | null;
  block_id: string;
  section: string | null;
  start_char: number;
  end_char: number;
  text: string;
  rects: number[][];
  detected: boolean;
  modality: string;
  reason: string;
  record_ids: string[];
  gold_label: GoldLabel | null;
  labeled_by: string | null;
  annotations?: Partial<Record<AnnotatorRole, Annotation>>;
  label_status?: string;
  ai: { status: "decided" | "prefiltered" | "error"; is_requirement: boolean | null; modality: string | null; reason: string | null } | null;
}

export interface PageReport {
  page: number;
  status: "processed" | "not_processed_scanned";
  characters: number;
  warnings: string[];
}

export interface PageInfo {
  page: number;
  width: number;
  height: number;
}

export interface RecordCounts {
  total: number;
  reviewed: number;
  accepted: number;
  edited: number;
  rejected: number;
}

export interface LlmRun {
  id: number;
  model: string;
  prompt_version: string;
  status: "running" | "done" | "failed" | "interrupted";
  started_at: string;
  page_from: number | null;
  page_to: number | null;
  candidates: number;
  batches: number;
  batches_done: number;
  batches_failed: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost: number;
  elapsed_ms: number;
  records: number;
  error: string | null;
}

export interface AiStatus {
  configured: boolean;
  model: string;
  max_candidates: number;
  candidates: number;
  external_ok: boolean;
  gate: { gate: string; positive?: number; negative?: number; unscored_spans?: string[] } | null;
  refused: string | null;
  run: LlmRun | null;
}

export interface AiRunConfig {
  constrained: boolean;
  context: boolean;
  gate: "auto" | "b2" | "b1" | "none";
}

export interface DocumentItem {
  id: string;
  filename: string;
  sha256: string;
  uploaded_at: string;
  method: string;
  partition: Partition;
  synthetic: boolean;
  external_ok: boolean;
  pages: PageInfo[];
  page_count?: number;
  page_reports?: PageReport[];
  scanned_pages?: number[];
  warnings: string[];
  records: RecordCounts;
  ai_records: RecordCounts;
  passages: { total: number; labeled: number };
}

export interface HistoryEvent {
  id: number;
  at: string;
  actor: string;
  action: string;
  elapsed_ms: number;
  note: string | null;
  status_before?: string | null;
  status_after?: string | null;
  before?: unknown;
  after?: unknown;
}

export interface AuditEvent extends HistoryEvent {
  record_id: string;
  document_id: string;
}

export interface Prf {
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

export interface Confusion {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface DetectionError {
  kind: "fp" | "fn";
  document_id: string;
  filename: string | null;
  span_id: string;
  page: number | null;
  text: string;
  reason: string;
}

export interface Detection extends Prf {
  confusion: Confusion;
  macro_f1: number | null;
  f1_ci95: [number, number] | null;
  labeled: number;
  uncertain_excluded: number;
  documents: ({ document_id: string; filename: string | null; labeled: number } & Confusion & Prf)[];
  errors: DetectionError[];
}

export interface OutcomeRow {
  total: number;
  accepted: number;
  edited: number;
  rejected: number;
  unreviewed: number;
}

export interface Evaluation {
  partition: string;
  documents: number;
  synthetic_documents: number;
  demo?: boolean;
  detection: Detection;
  review: {
    total_records: number;
    status: Record<ReviewStatus, number>;
    reviewed: number;
    accepted_unchanged_rate: number | null;
    kept_rate: number | null;
    median_ms_per_kept_record: number | null;
    validator_outcomes: Record<Overall, OutcomeRow>;
    field_edits: Record<string, number>;
  };
  llm: LlmComparison;
  learned: LearnedComparison;
  by_partition: ByPartition;
  agreement: Agreement;
}

export interface Agreement {
  status: "ok" | "no_double_annotations";
  label_status: Record<string, number>;
  documents_double_labeled: number;
  passages_double_labeled: number;
  confusion?: Record<string, number>;
  kappa?: MetricValue;
  observed_agreement?: MetricValue;
  spans?: {
    status: "ok" | "no_double_spans";
    passages_missing_spans: number;
    threshold?: number;
    counts?: Record<string, number>;
    agreement?: MetricValue;
    mean_iou?: number | null;
    constraints?: Prf;
    component_agreement?: number | null;
    action_agreement?: number | null;
    modality_agreement?: number | null;
  };
}

export interface SplitManifest {
  version: number;
  manifest_hash: string;
  previous_manifest: string | null;
  created_at: string;
  seed: number;
  counts: Record<"train" | "validation" | "test", number>;
  documents: { id: string; filename: string; split: string; licence_note: string; duplicate_group: number }[];
  duplicate_pairs: { a: string; b: string; reasons: string[]; minhash_jaccard: number; exact_jaccard: number }[];
}

export interface MetricValue {
  value: number | null;
  ci95: [number, number] | null;
}

export interface SplitMetrics {
  documents: number;
  detection: {
    status: "ok" | "no_labels";
    labeled: number;
    uncertain_excluded: number;
    documents_labeled: number;
    confusion: Confusion;
    metrics: Record<"precision" | "recall" | "f1" | "macro_f1", MetricValue> | null;
  };
  constraints: {
    status: "ok" | "no_gold";
    gold_requirements: number;
    passages_in_scope: number;
    requirement_passages_without_gold: number;
    counts: { tp: number; fp: number; fn: number; reversed_operator: number };
    metrics: Record<"precision" | "recall" | "f1", MetricValue> | null;
  };
  source_link: {
    status: "ok" | "no_gold";
    threshold: number;
    counts: { linked: number; gold: number; predicted: number };
    metrics: Record<"accuracy" | "precision", MetricValue> | null;
  };
  unsupported: {
    status: "ok" | "no_records";
    records: number;
    counts: { assertions: number; unsupported: number };
    metrics: { rate: MetricValue } | null;
  };
  by_document: {
    document_id: string;
    filename: string | null;
    labeled: number;
    detection: (Prf & { macro_f1: number | null }) | null;
    gold_requirements: number;
    constraints: Prf | null;
    source_link_accuracy: number | null;
    unsupported_rate: number | null;
  }[];
}

export interface ByPartition {
  method: string;
  span_iou_threshold: number;
  bootstrap_resamples: number;
  partitions: Record<SplitName, SplitMetrics>;
}

export interface GoldConstraint {
  parameter: string | null;
  operator: Operator;
  value: number;
  unit: string | null;
  condition: string | null;
}

export interface GoldRequirement {
  id: number;
  span_id: string;
  document_id: string;
  block_id: string;
  start_char: number;
  end_char: number;
  quoted_text: string;
  constraints: GoldConstraint[];
  annotator: string;
  role: AnnotatorRole;
  component: string | null;
  action_or_state: string | null;
  modality: string;
  created_at: string;
  updated_at: string;
}

export interface Calibration {
  status: "ok" | "no_labels";
  n: number;
  bins?: number;
  ece?: MetricValue;
  brier?: MetricValue;
  reliability?: { low: number; high: number; count: number; mean_score: number | null; requirement_rate: number | null }[];
}

export type LearnedName = "b1" | "b2";

export interface LearnedSplit {
  status: "ok" | "too_few_labels" | "no_predictions";
  reason?: string;
  methods: LearnedName[];
  passages: number;
  documents: number;
  labels: { requirement: number; non_requirement: number };
  prediction_sources: Partial<Record<LearnedName, Record<string, number>>>;
  metrics?: { b0: SplitMetrics } & Partial<Record<LearnedName, SplitMetrics>>;
  calibration?: Partial<Record<LearnedName, Calibration>>;
}

export interface LearnedStatus {
  status: "ok" | "not_trained" | "integrity_error";
  reason?: string;
  model?: {
    method: string;
    created_at: string;
    manifest_hash: string;
    settings: Record<string, string | number | null>;
    cv_f1: number | null;
    validation: string;
    training_documents: number;
    training_passages: number;
  };
}

export interface LearnedComparison {
  status: "ok" | "none_trained";
  methods: Record<LearnedName, LearnedStatus>;
  excluded?: Partial<Record<LearnedName, Record<string, number>>>;
  warnings?: string[];
  span_iou_threshold?: number;
  partitions: Partial<Record<SplitName, LearnedSplit>>;
}

export interface Grounding {
  records: number;
  assertions: number;
  unsupported: number;
  unsupported_rate: number | null;
}

export interface LlmFacts {
  label: string;
  validator: string;
  records: number;
  delivered: number;
  held_for_review_rate: number | null;
  calls: number;
  invalid_outputs: number;
  failed_calls: number;
  gated_out: number;
  quotes_misplaced: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  elapsed_ms: number;
  models: string[];
  prompt_versions: string[];
  shares_calls_with: string | null;
}

export interface LlmSplit {
  status: "ok" | "too_few_labels" | "no_runs";
  reason?: string;
  variants: string[];
  passages: number;
  documents: number;
  fewshot_excluded: number;
  labels: { requirement: number; non_requirement: number };
  metrics?: Record<string, SplitMetrics>;
  facts?: Record<string, LlmFacts>;
}

export interface LlmComparison {
  status: "ok" | "no_runs";
  reason?: string;
  variants: { key: string; label: string }[];
  span_iou_threshold?: number;
  partitions: Partial<Record<SplitName, LlmSplit>>;
}

export interface RegressionResult {
  cases: number;
  confusion: Confusion;
  detection: Prf;
  constraints: Prf;
  constraint_counts: { tp: number; fp: number; fn: number };
  failures: { text: string; expected_detected: boolean; detected: boolean; expected_records: number | null; extracted_records: number }[];
}

export interface PlaygroundResult {
  source: string;
  passages: Passage[];
  records: { record: Requirement; validation: Validation }[];
}

export interface Meta {
  llm: { configured: boolean; model: string; prompt_version: string; max_candidates: number };
  method: string;
  units: string[];
  flags: Record<string, string>;
  evaluation: { span_iou_threshold: number; bootstrap_resamples: number };
  version?: string;
  storage?: "persistent" | "ephemeral";
  limits?: { upload_mb: number; restore_mb: number };
}
