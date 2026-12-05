import type {
  Constraint,
  DocumentItem,
  Evaluation,
  GoldConstraint,
  GoldLabel,
  GoldRequirement,
  HistoryEvent,
  AiRunConfig,
  AnnotatorRole,
  AuditEvent,
  SplitManifest,
  AiStatus,
  Meta,
  Method,
  Partition,
  Passage,
  PlaygroundResult,
  RecordItem,
  RegressionResult,
  RequirementType,
} from "./types";

type Listener = (waking: boolean) => void;
const listeners = new Set<Listener>();

/** Tells the UI when the server is slow to answer (for example a free host waking up from sleep). */
export const connection = {
  subscribe(listener: Listener) {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  },
};
const announce = (waking: boolean) => listeners.forEach((listener) => listener(waking));

const WAKE_RETRIES = 12;
const WAKE_DELAY_MS = 2500;
const sleep = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

/** Read requests are retried while the server wakes up. Changes are never re-sent, so nothing is applied twice. */
async function fetchWithWake(url: string, init?: RequestInit): Promise<Response> {
  const retryable = !init?.method || init.method === "GET";
  for (let attempt = 0; ; attempt += 1) {
    try {
      const response = await fetch(url, init);
      if (retryable && [502, 503, 504].includes(response.status) && attempt < WAKE_RETRIES) {
        announce(true);
        await sleep(WAKE_DELAY_MS);
        continue;
      }
      if (attempt > 0) announce(false);
      return response;
    } catch {
      if (!retryable || attempt >= WAKE_RETRIES) {
        announce(false);
        throw new Error("The EngiReq server is not reachable. Check your connection, or that the backend is running.");
      }
      announce(true);
      await sleep(WAKE_DELAY_MS);
    }
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetchWithWake(url, init);
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
    } catch {
      /* the default message is used */
    }
    throw new Error(message);
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export interface RecordEdits {
  requirement_type?: RequirementType;
  component?: string | null;
  action_or_state?: string | null;
  condition?: string | null;
  exception?: string | null;
  negated?: boolean;
  constraints?: Constraint[];
}

export interface GoldBody {
  quote: string;
  annotator: string;
  role: AnnotatorRole;
  component: string | null;
  action_or_state: string | null;
  modality: string;
  constraints: GoldConstraint[];
}

export interface UploadJob {
  id: string;
  filename: string;
  status: "queued" | "parsing" | "extracting" | "saving" | "done" | "failed";
  pages_done: number;
  pages_total: number;
  message: string | null;
  document: DocumentItem | null;
  duplicate: boolean;
  elapsed_ms: number;
}

export interface Health {
  status: "ok" | "error";
  version: string;
  storage: "persistent" | "ephemeral";
  uptime_s: number;
  demo?: boolean;
}

export type ExportScope = "approved" | "corrected" | "rejected" | "reviewed" | "all";

export const api = {
  health: () => request<Health>("/api/health"),
  meta: () => request<Meta>("/api/meta"),
  documents: () => request<DocumentItem[]>("/api/documents"),
  document: (id: string) => request<DocumentItem>(`/api/documents/${id}`),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ document: DocumentItem; duplicate: boolean }>("/api/documents", { method: "POST", body: form });
  },
  /** Start a background upload; poll ``job`` until it is done or failed. */
  uploadInBackground: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ job: UploadJob }>("/api/documents?background=true", { method: "POST", body: form });
  },
  job: (id: string) => request<UploadJob>(`/api/jobs/${id}`),
  undo: (id: string, reviewer: string) => request<RecordItem>(`/api/records/${id}/undo?reviewer=${encodeURIComponent(reviewer)}`, { method: "POST" }),
  audit: (documentId: string) => request<AuditEvent[]>(`/api/documents/${documentId}/audit`),
  restoreBackup: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ restored: { documents: number; records: number; audit: number }; created_at: string; tool_version: string }>("/api/restore", { method: "POST", body: form });
  },
  sample: () => request<{ document: DocumentItem; duplicate: boolean }>("/api/documents/sample", { method: "POST" }),
  deleteDocument: (id: string) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  setPartition: (id: string, partition: Partition) => request<DocumentItem>(`/api/documents/${id}`, json("PATCH", { partition })),
  records: (id: string, method: Method = "b0") => request<RecordItem[]>(`/api/documents/${id}/records?method=${method}`),
  aiStatus: (id: string, pageFrom?: number | null, pageTo?: number | null, config?: AiRunConfig) => {
    const query = new URLSearchParams();
    if (pageFrom) query.set("page_from", String(pageFrom));
    if (pageTo) query.set("page_to", String(pageTo));
    if (config) {
      query.set("constrained", String(config.constrained));
      query.set("context", String(config.context));
      query.set("gate", config.gate);
    }
    return request<AiStatus>(`/api/documents/${id}/ai?${query}`);
  },
  runAi: (id: string, pageFrom: number | null, pageTo: number | null, config: AiRunConfig) =>
    request<AiStatus>(`/api/documents/${id}/ai`, json("POST", { page_from: pageFrom, page_to: pageTo, ...config })),
  setExternal: (id: string, allowed: boolean) => request<DocumentItem>(`/api/documents/${id}`, json("PATCH", { external_ok: allowed })),
  passages: (id: string) => request<Passage[]>(`/api/documents/${id}/passages`),
  edit: (id: string, edits: RecordEdits, reviewer: string, elapsed_ms: number) =>
    request<RecordItem>(`/api/records/${id}`, json("PATCH", { ...edits, reviewer, elapsed_ms })),
  decide: (id: string, decision: "accepted" | "rejected" | "unreviewed", reviewer: string, elapsed_ms: number) =>
    request<RecordItem>(`/api/records/${id}/decision`, json("POST", { decision, reviewer, elapsed_ms })),
  restore: (id: string, reviewer: string) =>
    request<RecordItem>(`/api/records/${id}/restore?reviewer=${encodeURIComponent(reviewer)}`, { method: "POST" }),
  history: (id: string) => request<HistoryEvent[]>(`/api/records/${id}/history`),
  label: (spanId: string, label: GoldLabel | null, reviewer: string, role: AnnotatorRole = "A") =>
    request<Passage>(`/api/passages/${encodeURIComponent(spanId)}/label`, json("PUT", { label, reviewer, role })),
  split: () => request<{ manifest: SplitManifest | null; versions: number }>("/api/split"),
  gold: (documentId: string) => request<GoldRequirement[]>(`/api/documents/${documentId}/gold`),
  addGold: (spanId: string, body: GoldBody) => request<GoldRequirement>(`/api/passages/${encodeURIComponent(spanId)}/gold`, json("POST", body)),
  editGold: (id: number, body: GoldBody) => request<GoldRequirement>(`/api/gold/${id}`, json("PUT", body)),
  deleteGold: (id: number) => request<void>(`/api/gold/${id}`, { method: "DELETE" }),
  evaluation: (partition: string) => request<Evaluation>(`/api/evaluation?partition=${partition}`),
  regression: () => request<RegressionResult>("/api/evaluation/regression", { method: "POST" }),
  playground: (text: string, method: Method = "b0") => request<PlaygroundResult>("/api/playground", json("POST", { text, method })),
};

export const pageUrl = (documentId: string, page: number) => `/api/documents/${documentId}/pages/${page}.png`;
export const exportUrl = (documentId: string, format: "jsonl" | "csv", scope: ExportScope, method: Method = "b0", includeFailed = false) =>
  `/api/documents/${documentId}/export?format=${format}&scope=${scope}&method=${method}${includeFailed ? "&include_failed=true" : ""}`;
export const auditExportUrl = (format: "jsonl" | "csv", documentId?: string) =>
  `/api/audit/export?format=${format}${documentId ? `&document_id=${documentId}` : ""}`;
export const backupUrl = "/api/backup";
