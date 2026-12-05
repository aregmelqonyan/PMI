import { AlertTriangle, Bot, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { compactNumber, duration, money } from "../format";
import type { AiRunConfig, AiStatus, LlmRun } from "../types";

interface Props {
  documentId: string;
  pageCount: number;
  status: AiStatus | null;
  reviewedAi: number;
  externalOk: boolean;
  onExternalChange: (allowed: boolean) => Promise<void>;
  onStarted: (status: AiStatus) => void;
  onCancel?: () => void;
}

const RUN_TYPES: { id: string; label: string; note: string; config: AiRunConfig; review: boolean }[] = [
  { id: "b4", label: "B4 hybrid (for review)", note: "The detector picks passages; the model extracts; every record is checked. Records go to the review screen.",
    config: { constrained: true, context: true, gate: "auto" }, review: true },
  { id: "b3", label: "B3 LLM only, constrained output", note: "Every passage in the range is sent. For the comparison only; the review screen is not changed.",
    config: { constrained: true, context: true, gate: "none" }, review: false },
  { id: "b3-free", label: "B3 LLM only, unconstrained output", note: "Ablation: the same prompt without an enforced JSON schema.",
    config: { constrained: false, context: true, gate: "none" }, review: false },
  { id: "b4-noctx", label: "B4 without context window", note: "Ablation: no section header or neighbouring passages in the prompt.",
    config: { constrained: true, context: false, gate: "auto" }, review: false },
];

/** Starts an AI extraction run. Text leaves the server only for documents marked for external use. */
export function AiRunForm({ documentId, pageCount, status, reviewedAi, externalOk, onExternalChange, onStarted, onCancel }: Props) {
  const { notify } = useApp();
  const [pageFrom, setPageFrom] = useState(1);
  const [pageTo, setPageTo] = useState(Math.min(pageCount, 20));
  const [runType, setRunType] = useState(RUN_TYPES[0].id);
  const [estimate, setEstimate] = useState<AiStatus | null>(status);
  const [starting, setStarting] = useState(false);
  const [saving, setSaving] = useState(false);
  const selected = RUN_TYPES.find((r) => r.id === runType)!;

  useEffect(() => {
    if (pageFrom < 1 || pageTo < pageFrom || pageTo > pageCount) return;
    const timer = window.setTimeout(() => {
      api.aiStatus(documentId, pageFrom, pageTo, selected.config).then(setEstimate, () => undefined);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [documentId, pageFrom, pageTo, pageCount, selected, externalOk]);

  const validRange = pageFrom >= 1 && pageTo >= pageFrom && pageTo <= pageCount;
  const overCap = !!estimate && estimate.candidates > estimate.max_candidates;
  const configured = status?.configured ?? estimate?.configured ?? false;
  const refused = estimate?.refused ?? null;

  const start = async () => {
    if (selected.review && reviewedAi > 0 && !window.confirm(`Running again replaces the current AI records, including ${reviewedAi} review decisions. Continue?`)) return;
    setStarting(true);
    try {
      onStarted(await api.runAi(documentId, pageFrom, pageTo, selected.config));
    } catch (error) {
      notify((error as Error).message, "error");
    } finally {
      setStarting(false);
    }
  };

  const toggleExternal = async (allowed: boolean) => {
    setSaving(true);
    try {
      await onExternalChange(allowed);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="ai-panel">
      <div className="ai-head">
        <span className="ai-icon"><Bot size={17} /></span>
        <div>
          <strong>AI extraction · B3 / B4</strong>
          <span>{status?.model ?? "Language model"}</span>
        </div>
      </div>
      <p>
        The model returns records in the same format as the rules, one passage per request. Quotes and offsets are kept exactly as the model gives them,
        then checked against the source. Anything that does not match is held back for expert review, not repaired.
      </p>
      {!configured && (
        <div className="ai-warning"><AlertTriangle size={14} /> No API key is configured on the server. Set OPENROUTER_API_KEY to enable this.</div>
      )}
      <label className="ai-consent">
        <input type="checkbox" checked={externalOk} disabled={saving} onChange={(e) => void toggleExternal(e.target.checked)} />
        <span>External use allowed: passage text of this document may be sent to an external AI provider (OpenRouter). Leave this off for restricted or export-controlled documents. The server refuses to send text without it.</span>
      </label>
      <label className="ws-select">
        <span>Run</span>
        <select value={runType} onChange={(e) => setRunType(e.target.value)}>
          {RUN_TYPES.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}
        </select>
      </label>
      <p className="fineprint">{selected.note}</p>
      <div className="ai-range">
        <label>From page<input type="number" min={1} max={pageCount} value={pageFrom} onChange={(e) => setPageFrom(Number(e.target.value))} /></label>
        <label>To page<input type="number" min={1} max={pageCount} value={pageTo} onChange={(e) => setPageTo(Number(e.target.value))} /></label>
        <button type="button" className="btn btn-quiet" onClick={() => { setPageFrom(1); setPageTo(pageCount); }}>All {pageCount}</button>
      </div>
      {refused ? (
        <div className="ai-warning"><AlertTriangle size={14} /> {refused}</div>
      ) : estimate && validRange && (
        <div className={`ai-estimate${overCap ? " over" : ""}`}>
          {overCap
            ? `${estimate.candidates} passages is above the ${estimate.max_candidates} cap. Choose fewer pages.`
            : `${estimate.candidates} passages will be sent, one request each.${estimate.gate && estimate.gate.gate !== "none" ? ` Chosen by the ${estimate.gate.gate.toUpperCase()} detector.` : ""}`}
        </div>
      )}
      <div className="action-row">
        {onCancel && <button type="button" className="btn" onClick={onCancel}>Cancel</button>}
        <button className="btn btn-primary" disabled={!externalOk || !!refused || !configured || !validRange || overCap || starting || estimate?.candidates === 0} onClick={() => void start()}>
          <Bot size={15} /> {starting ? "Starting…" : "Run AI extraction"}
        </button>
      </div>
    </div>
  );
}

export function AiRunProgress({ run }: { run: LlmRun }) {
  const share = run.batches ? (run.batches_done / run.batches) * 100 : 0;
  return (
    <div className="ai-panel">
      <div className="ai-head">
        <span className="ai-icon spinning"><RefreshCw size={16} /></span>
        <div>
          <strong>Extracting with {run.model}</strong>
          <span>{run.batches_done} of {run.batches} requests, one per passage</span>
        </div>
      </div>
      <span className="bar"><i style={{ width: `${share}%` }} /></span>
      <p className="fineprint">
        {compactNumber(run.prompt_tokens + run.completion_tokens)} tokens · {money(run.cost)} so far. You can keep reviewing the rules output meanwhile.
      </p>
    </div>
  );
}

export function AiRunSummary({ run, onRerun }: { run: LlmRun; onRerun: () => void }) {
  const range = run.page_from ? `pages ${run.page_from}–${run.page_to}` : "all pages";
  return (
    <div className="ai-summary">
      <Bot size={14} />
      <span title={`${run.prompt_version} · ${run.prompt_tokens} prompt + ${run.completion_tokens} completion tokens`}>
        {run.records} records · {range} · {money(run.cost)} · {duration(run.elapsed_ms)}
        {run.batches_failed > 0 && <em> · {run.batches_failed} failed or invalid answers</em>}
      </span>
      <button className="link" onClick={onRerun}>Run again</button>
    </div>
  );
}
