import { AlertTriangle, ArrowLeft, Bot, Check, CircleHelp, Download, Inbox, ListChecks, Search, Tags, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, auditExportUrl, exportUrl, type RecordEdits } from "../api";
import { useApp } from "../App";
import { AiRunForm, AiRunProgress, AiRunSummary } from "../components/AiPanel";
import PdfViewer, { type Highlight } from "../components/PdfViewer";
import GoldPanel from "../components/GoldPanel";
import RecordDetail from "../components/RecordDetail";
import { EmptyState, OverallBadge, ReviewBadge } from "../components/Shared";
import { constraintValue, humanize, operatorSymbol } from "../format";
import type { AiStatus, AnnotatorRole, DocumentItem, GoldLabel, GoldRequirement, Meta, Method, Passage, RecordItem } from "../types";

type Filter = "all" | "todo" | "attention" | "accepted" | "corrected" | "rejected";
type PassageFilter = "all" | "detected" | "missed" | "unlabeled";
type SortBy = "document" | "attention" | "type" | "status";

const FILTERS: { id: Filter; label: string; test: (r: RecordItem) => boolean }[] = [
  { id: "all", label: "All", test: () => true },
  { id: "todo", label: "To review", test: (r) => r.review_status === "unreviewed" },
  { id: "attention", label: "Attention", test: (r) => r.validation.overall !== "pass" && r.review_status === "unreviewed" },
  { id: "accepted", label: "Accepted", test: (r) => r.review_status === "accepted" },
  { id: "corrected", label: "Corrected", test: (r) => r.review_status === "edited" },
  { id: "rejected", label: "Rejected", test: (r) => r.review_status === "rejected" },
];

const SEVERITY: Record<string, number> = { abstain: 0, warn: 1, pass: 2 };
const STATUS_ORDER: Record<string, number> = { unreviewed: 0, edited: 1, accepted: 2, rejected: 3 };
const SORTERS: Record<SortBy, (a: RecordItem, b: RecordItem) => number> = {
  document: () => 0,
  attention: (a, b) => SEVERITY[a.validation.overall] - SEVERITY[b.validation.overall],
  type: (a, b) => a.record.requirement_type.localeCompare(b.record.requirement_type),
  status: (a, b) => STATUS_ORDER[a.review_status] - STATUS_ORDER[b.review_status],
};

const SHORTCUTS: [string, string][] = [["J / ↓", "next"], ["K / ↑", "previous"], ["A", "accept"], ["C / E", "correct"], ["R", "reject"], ["U", "undo last action"], ["?", "show or hide this help"]];

const MAX_ELAPSED_MS = 10 * 60 * 1000;

export default function WorkspacePage() {
  const { id = "" } = useParams();
  const { reviewer, notify } = useApp();
  const [document, setDocument] = useState<DocumentItem | null>(null);
  const [method, setMethod] = useState<Method>("b0");
  const [recordSets, setRecordSets] = useState<Record<Method, RecordItem[]>>({ b0: [], ai: [] });
  const records = recordSets[method];
  const methodRef = useRef(method);
  methodRef.current = method;
  const [ai, setAi] = useState<AiStatus | null>(null);
  const [showAiForm, setShowAiForm] = useState(false);
  const [passages, setPassages] = useState<Passage[]>([]);
  const [gold, setGold] = useState<GoldRequirement[]>([]);
  const [role, setRole] = useState<AnnotatorRole>("A");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [tab, setTab] = useState<"records" | "passages">("records");
  const [filter, setFilter] = useState<Filter>("todo");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("all");
  const [query, setQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState("all");
  const [flagFilter, setFlagFilter] = useState("all");
  const [sortBy, setSortBy] = useState<SortBy>("document");
  const [showHelp, setShowHelp] = useState(false);
  const [includeFailed, setIncludeFailed] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedSpan, setSelectedSpan] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [editing, setEditing] = useState(false);
  const [focusToken, setFocusToken] = useState(0);
  const openedAt = useRef(Date.now());

  useEffect(() => {
    let active = true;
    Promise.all([api.document(id), api.records(id), api.records(id, "ai"), api.passages(id), api.meta(), api.aiStatus(id), api.gold(id)]).then(
      ([doc, rows, aiRows, spans, info, aiInfo, goldRows]) => {
        if (!active) return;
        setDocument(doc);
        setGold(goldRows);
        setRecordSets({ b0: rows, ai: aiRows });
        setPassages(spans);
        setMeta(info);
        setAi(aiInfo);
        const first = rows.find((r) => r.review_status === "unreviewed") ?? rows[0];
        if (!rows.some((r) => r.review_status === "unreviewed")) setFilter("all");
        if (first) {
          setSelectedId(first.id);
          setPage(first.record.evidence.page ?? 1);
        }
      },
      (error: Error) => active && setFailed(error.message),
    );
    return () => {
      active = false;
    };
  }, [id]);

  useEffect(() => {
    openedAt.current = Date.now();
  }, [selectedId]);

  const elapsed = () => Math.min(Date.now() - openedAt.current, MAX_ELAPSED_MS);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const test = FILTERS.find((f) => f.id === filter)!.test;
    const matching = records.filter((r) =>
      test(r)
      && (typeFilter === "all" || r.record.requirement_type === typeFilter)
      && (flagFilter === "all" || (flagFilter === "none" ? r.record.quality_flags.length === 0 : r.record.quality_flags.includes(flagFilter)))
      && (!needle || r.record.evidence.quoted_text.toLowerCase().includes(needle) || (r.record.source_label ?? "").toLowerCase().includes(needle)));
    return [...matching].sort(SORTERS[sortBy]); // a stable sort keeps document order within ties
  }, [records, filter, query, typeFilter, flagFilter, sortBy]);
  const typesPresent = useMemo(() => [...new Set(records.map((r) => r.record.requirement_type))].sort(), [records]);
  const flagsPresent = useMemo(() => [...new Set(records.flatMap((r) => r.record.quality_flags))].sort(), [records]);

  const visiblePassages = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return passages.filter((p) => {
      if (needle && !p.text.toLowerCase().includes(needle)) return false;
      if (passageFilter === "detected") return p.detected;
      if (passageFilter === "missed") return !p.detected;
      if (passageFilter === "unlabeled") return !p.annotations?.[role];
      return true;
    });
  }, [passages, passageFilter, query, role]);

  const selected = records.find((r) => r.id === selectedId) ?? null;
  const selectedPassage = passages.find((p) => p.span_id === selectedSpan) ?? null;

  const select = useCallback(
    (record: RecordItem) => {
      setSelectedId(record.id);
      setEditing(false);
      if (record.record.evidence.page) setPage(record.record.evidence.page);
      setFocusToken((n) => n + 1);
    },
    [],
  );

  const replace = useCallback(
    (next: RecordItem) => setRecordSets((sets) => ({ ...sets, [next.method]: sets[next.method].map((r) => (r.id === next.id ? next : r)) })),
    [],
  );

  const openFirst = useCallback(
    (rows: RecordItem[]) => {
      const first = rows.find((r) => r.review_status === "unreviewed") ?? rows[0];
      setFilter(rows.some((r) => r.review_status === "unreviewed") ? "todo" : "all");
      setEditing(false);
      if (first) select(first);
      else setSelectedId(null);
    },
    [select],
  );

  const switchMethod = (next: Method) => {
    if (next === method) return;
    setMethod(next);
    setTab("records");
    setShowAiForm(false);
    openFirst(recordSets[next]);
  };

  const running = ai?.run?.status === "running";

  // While an AI run is active, poll its progress and load its results when it ends.
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(async () => {
      try {
        const status = await api.aiStatus(id);
        setAi(status);
        if (status.run?.status === "running") return;
        if (status.run?.status === "done") {
          const [aiRows, spans] = await Promise.all([api.records(id, "ai"), api.passages(id)]);
          setRecordSets((sets) => ({ ...sets, ai: aiRows }));
          setPassages(spans);
          setShowAiForm(false);
          if (methodRef.current === "ai") openFirst(aiRows);
          notify(`AI extraction finished: ${status.run.records} records.`);
        } else {
          notify(status.run?.error ?? "The AI run did not finish.", "error");
        }
      } catch (error) {
        notify((error as Error).message, "error");
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [running, id, notify, openFirst]);

  const decide = useCallback(
    async (decision: "accepted" | "rejected" | "unreviewed") => {
      if (!selected) return;
      try {
        const updated = await api.decide(selected.id, decision, reviewer, elapsed());
        const index = visible.findIndex((r) => r.id === updated.id);
        const following = decision === "unreviewed" ? null : visible[index + 1] ?? visible[index - 1] ?? null;
        replace(updated);
        if (following && following.id !== updated.id) select(following);
        else openedAt.current = Date.now();
      } catch (error) {
        notify((error as Error).message, "error");
      }
    },
    [selected, reviewer, visible, replace, select, notify],
  );

  const save = async (edits: RecordEdits) => {
    if (!selected) return;
    try {
      const updated = await api.edit(selected.id, edits, reviewer, elapsed());
      replace(updated);
      setEditing(false);
      openedAt.current = Date.now();
      notify(updated.validation.overall === "abstain" ? "Saved but not approved: a check fails against the source." : "Correction saved and checked against the source.", updated.validation.overall === "abstain" ? "error" : "info");
    } catch (error) {
      notify((error as Error).message, "error");
    }
  };

  const undo = useCallback(async () => {
    if (!selected) return;
    try {
      const updated = await api.undo(selected.id, reviewer);
      replace(updated);
      setEditing(false);
      openedAt.current = Date.now();
      notify("Last action undone. Both the action and the undo stay in the change log.");
    } catch (error) {
      notify((error as Error).message, "error");
    }
  }, [selected, reviewer, replace, notify]);

  const restore = async () => {
    if (!selected) return;
    try {
      replace(await api.restore(selected.id, reviewer));
      setEditing(false);
      notify("Original extraction restored.");
    } catch (error) {
      notify((error as Error).message, "error");
    }
  };

  const label = async (passage: Passage, value: GoldLabel) => {
    const next = passage.annotations?.[role]?.label === value ? null : value;
    try {
      const updated = await api.label(passage.span_id, next, reviewer, role);
      setPassages((rows) => rows.map((p) => (p.span_id === updated.span_id ? updated : p)));
    } catch (error) {
      notify((error as Error).message, "error");
    }
  };

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (editing || tab !== "records" || event.metaKey || event.ctrlKey || event.altKey) return;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      const index = visible.findIndex((r) => r.id === selectedId);
      if (event.key === "j" || event.key === "ArrowDown") {
        const next = visible[index + 1];
        if (next) {
          event.preventDefault();
          select(next);
        }
      } else if (event.key === "k" || event.key === "ArrowUp") {
        const previous = visible[index - 1];
        if (previous) {
          event.preventDefault();
          select(previous);
        }
      } else if (event.key === "a" && selected && selected.review_status !== "accepted" && selected.review_status !== "edited") {
        void decide("accepted");
      } else if (event.key === "r" && selected && selected.review_status === "unreviewed") {
        void decide("rejected");
      } else if ((event.key === "e" || event.key === "c") && selected) {
        event.preventDefault();
        setEditing(true);
      } else if (event.key === "u" && selected) {
        void undo();
      } else if (event.key === "?") {
        setShowHelp((shown) => !shown);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [editing, tab, visible, selectedId, selected, select, decide, undo]);

  const highlights: Highlight[] = useMemo(() => {
    if (tab === "passages") {
      return passages
        .filter((p) => p.page === page)
        .map((p) => ({ key: p.span_id, rects: p.rects, tone: p.detected ? "pass" : "muted", label: p.text.slice(0, 120) }));
    }
    return records
      .filter((r) => r.record.evidence.page === page)
      .map((r) => ({
        key: r.id,
        rects: r.record.evidence.rects,
        tone: r.review_status === "rejected" ? "rejected" : r.validation.overall,
        label: r.record.evidence.quoted_text.slice(0, 120),
      }));
  }, [tab, passages, records, page]);

  if (failed) {
    return (
      <div className="page">
        <EmptyState icon={<AlertTriangle size={22} />} title="This document could not be opened">
          <p>{failed}</p>
          <Link className="btn" to="/documents">Back to documents</Link>
        </EmptyState>
      </div>
    );
  }
  if (!document) return <div className="page-loading">Opening document…</div>;

  const reviewed = records.filter((r) => r.review_status !== "unreviewed").length;
  const count = (status: string) => records.filter((r) => r.review_status === status).length;
  const approved = count("accepted") + count("edited");
  const failedEvidence = records.filter((r) => r.validation.source_alignment_status !== "verified" && r.review_status !== "unreviewed").length;
  const pageReport = document.page_reports?.find((r) => r.page === page);
  const labeled = passages.filter((p) => p.gold_label).length;

  return (
    <div className="workspace">
      <header className="ws-head">
        <Link to="/documents" className="icon-btn" aria-label="Back to documents"><ArrowLeft size={16} /></Link>
        <div className="ws-title">
          <h1>{document.filename}</h1>
          <span>{document.synthetic ? "Synthetic document · " : ""}{method === "ai" ? `AI hybrid · ${ai?.run?.model ?? ai?.model ?? ""}` : document.method}</span>
        </div>
        <div className="segmented" role="group" aria-label="Extraction method">
          <button className={method === "b0" ? "active" : ""} aria-pressed={method === "b0"} onClick={() => switchMethod("b0")}>
            <ListChecks size={14} /> Rules <small>{recordSets.b0.length}</small>
          </button>
          <button className={method === "ai" ? "active" : ""} aria-pressed={method === "ai"} onClick={() => switchMethod("ai")}>
            <Bot size={14} /> AI hybrid <small>{running ? "…" : recordSets.ai.length}</small>
          </button>
        </div>
        <div className="ws-progress" aria-label="Review progress">
          <span>{reviewed} of {records.length} reviewed</span>
          <span className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={records.length} aria-valuenow={reviewed}>
            <i style={{ width: `${records.length ? (reviewed / records.length) * 100 : 0}%` }} />
          </span>
          <small>{count("accepted")} accepted · {count("edited")} corrected · {count("rejected")} rejected</small>
        </div>
        <span className="ws-select" title="Set by the seeded split manifest (python -m engireq.split), never by hand">
          <span>Split</span>
          <strong>{({ train: "Train", validation: "Validation", test: "Held-out test", unassigned: "Unassigned" } as Record<string, string>)[document.partition] ?? document.partition}</strong>
        </span>
        <details className="menu">
          <summary className="btn"><Download size={14} /> Export</summary>
          <div className="menu-pop">
            <span className="menu-note">{method === "ai" ? "AI hybrid records" : "Rules (B0) records"}</span>
            {([["approved", "Approved", approved], ["corrected", "Corrected", count("edited")], ["rejected", "Rejected", count("rejected")], ["all", "All", records.length]] as const).map(([scope, name, n]) => (
              <span key={scope} className="menu-line">
                <span>{name} <small>{n}</small></span>
                <a href={exportUrl(id, "jsonl", scope, method, includeFailed)} className={n ? "" : "disabled"}>JSONL</a>
                <a href={exportUrl(id, "csv", scope, method, includeFailed)} className={n ? "" : "disabled"}>CSV</a>
              </span>
            ))}
            <label className="menu-check">
              <input type="checkbox" checked={includeFailed} onChange={(e) => setIncludeFailed(e.target.checked)} />
              <span>Include records whose evidence check failed{failedEvidence ? ` (${failedEvidence})` : ""}, marked “FAILED” in the evidence_check column</span>
            </label>
            <span className="menu-note">Change log of this document</span>
            <span className="menu-line">
              <span>Every review action</span>
              <a href={auditExportUrl("jsonl", id)}>JSONL</a>
              <a href={auditExportUrl("csv", id)}>CSV</a>
            </span>
          </div>
        </details>
      </header>

      {document.warnings.length > 0 && (
        <div className="ws-warnings" role="note">
          <AlertTriangle size={14} />
          <span>{document.warnings.join(" ")}</span>
        </div>
      )}
      {pageReport && pageReport.warnings.length > 0 && (
        <div className={`ws-warnings${pageReport.status === "not_processed_scanned" ? " ws-warnings-strong" : ""}`} role="note">
          <AlertTriangle size={14} />
          <span>
            <strong>Page {page}{pageReport.status === "not_processed_scanned" ? ": not processed (scanned)" : ""}.</strong> {pageReport.warnings.join(" ")}
          </span>
        </div>
      )}

      <div className="ws-grid">
        <PdfViewer
          documentId={id}
          pages={document.pages}
          page={page}
          onPage={setPage}
          highlights={highlights}
          selectedKey={tab === "records" ? selectedId : selectedSpan}
          focusToken={focusToken}
          legend={tab === "records" ? "validation" : "detection"}
          onSelect={(key) => {
            if (tab === "passages") setSelectedSpan(key);
            else {
              const record = records.find((r) => r.id === key);
              if (record) select(record);
            }
          }}
        />

        <section className="queue" aria-label={tab === "records" ? "Requirement records" : "Passages"}>
          <div className="tabs" role="tablist">
            <button role="tab" aria-selected={tab === "records"} className={tab === "records" ? "active" : ""} onClick={() => setTab("records")}>
              <Inbox size={14} /> Records <small>{records.length}</small>
            </button>
            <button role="tab" aria-selected={tab === "passages"} className={tab === "passages" ? "active" : ""} onClick={() => setTab("passages")}>
              <Tags size={14} /> Label passages <small>{labeled}/{passages.length}</small>
            </button>
          </div>
          {tab === "records" && method === "ai" && ai?.run && ai.run.status !== "running" && recordSets.ai.length > 0 && !showAiForm && (
            <AiRunSummary run={ai.run} onRerun={() => setShowAiForm(true)} />
          )}
          {tab === "records" && method === "ai" && (running || showAiForm || recordSets.ai.length === 0) ? (
            <div className="queue-panel">
              {running && ai?.run ? (
                <AiRunProgress run={ai.run} />
              ) : (
                <>
                  {ai?.run && ai.run.status !== "done" && ai.run.status !== "running" && (
                    <div className="ai-warning"><AlertTriangle size={14} /> The last run {ai.run.status}: {ai.run.error ?? "no result"}</div>
                  )}
                  <AiRunForm
                    documentId={id}
                    pageCount={document.pages.length}
                    status={ai}
                    reviewedAi={recordSets.ai.filter((r) => r.review_status !== "unreviewed").length}
                    externalOk={document.external_ok}
                    onExternalChange={async (allowed) => {
                      try {
                        setDocument(await api.setExternal(id, allowed));
                      } catch (error) {
                        notify((error as Error).message, "error");
                      }
                    }}
                    onStarted={(status) => {
                      setAi(status);
                      setShowAiForm(false);
                    }}
                    onCancel={recordSets.ai.length > 0 ? () => setShowAiForm(false) : undefined}
                  />
                </>
              )}
            </div>
          ) : (<>
          <div className="queue-tools">
            <div className="search">
              <Search size={14} />
              <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search text or ID" aria-label="Search" />
            </div>
            {tab === "records" ? (
              <>
                <div className="chips" role="group" aria-label="Filter by review status">
                  {FILTERS.map((f) => (
                    <button key={f.id} className={filter === f.id ? "chip active" : "chip"} aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}>
                      {f.label} <small>{records.filter(f.test).length}</small>
                    </button>
                  ))}
                </div>
                <div className="queue-selects">
                  <label>Type
                    <select value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)}>
                      <option value="all">All types</option>
                      {typesPresent.map((t) => <option key={t} value={t}>{humanize(t)}</option>)}
                    </select>
                  </label>
                  <label>Flag
                    <select value={flagFilter} onChange={(e) => setFlagFilter(e.target.value)}>
                      <option value="all">Any flag</option>
                      <option value="none">No flags</option>
                      {flagsPresent.map((f) => <option key={f} value={f}>{meta?.flags[f] ?? humanize(f)}</option>)}
                    </select>
                  </label>
                  <label>Sort
                    <select value={sortBy} onChange={(e) => setSortBy(e.target.value as SortBy)}>
                      <option value="document">Document order</option>
                      <option value="attention">Failed checks first</option>
                      <option value="status">To review first</option>
                      <option value="type">Requirement type</option>
                    </select>
                  </label>
                </div>
              </>
            ) : (
              <div className="chips">
                <span className="segmented" role="group" aria-label="Annotator">
                  {(["A", "B", "adjudicated"] as AnnotatorRole[]).map((r) => (
                    <button key={r} className={role === r ? "active" : ""} aria-pressed={role === r} onClick={() => setRole(r)}>
                      {r === "adjudicated" ? "Adjudicate" : `Annotator ${r}`}
                    </button>
                  ))}
                </span>
                {(["all", "detected", "missed", "unlabeled"] as PassageFilter[]).map((f) => (
                  <button key={f} className={passageFilter === f ? "chip active" : "chip"} onClick={() => setPassageFilter(f)}>
                    {f === "missed" ? "Not detected" : f.charAt(0).toUpperCase() + f.slice(1)}
                  </button>
                ))}
              </div>
            )}
          </div>

          {tab === "records" && (
            <div className="shortcut-hint" aria-label="Keyboard shortcuts">
              {(showHelp ? SHORTCUTS : SHORTCUTS.slice(0, 6)).map(([key, action]) => (
                <span key={key}><kbd>{key}</kbd> {action}</span>
              ))}
              <button className="link" onClick={() => setShowHelp((shown) => !shown)} aria-expanded={showHelp}>{showHelp ? "Less" : "All shortcuts"}</button>
              {showHelp && <p className="fineprint">Shortcuts act on the selected record. Every record needs your decision; there is no bulk or automatic accept.</p>}
            </div>
          )}
          {tab === "records" ? (
            <ul className="queue-list">
              {visible.map((item) => {
                const first = item.record.constraints[0];
                return (
                  <li key={item.id}>
                    <button className={`queue-item${item.id === selectedId ? " active" : ""}`} onClick={() => select(item)}>
                      <span className="queue-top">
                        <OverallBadge overall={item.validation.overall} compact />
                        <span className="queue-comp">{item.record.component ?? item.record.action_or_state ?? "No subject found"}</span>
                        {item.record.evidence.page && <small>p.{item.record.evidence.page}</small>}
                      </span>
                      <span className="queue-text">{item.record.evidence.quoted_text}</span>
                      <span className="queue-bottom">
                        {first ? (
                          <code>{operatorSymbol(first.operator)} {constraintValue(first)}{item.record.constraints.length > 1 ? ` +${item.record.constraints.length - 1}` : ""}</code>
                        ) : <span />}
                        {item.review_status !== "unreviewed" && <ReviewBadge status={item.review_status} />}
                      </span>
                    </button>
                  </li>
                );
              })}
              {visible.length === 0 && (
                <li className="queue-empty">
                  {records.length === 0 ? "No requirements were detected in this document." : filter === "todo" ? "Nothing left to review here." : "No records match these filters."}
                </li>
              )}
            </ul>
          ) : (
            <ul className="queue-list">
              {visiblePassages.slice(0, 400).map((passage) => (
                <li key={passage.span_id}>
                  <div
                    className={`passage${passage.span_id === selectedSpan ? " active" : ""}`}
                    onClick={() => {
                      setSelectedSpan(passage.span_id);
                      if (passage.page) setPage(passage.page);
                      setFocusToken((n) => n + 1);
                    }}
                  >
                    <p>{passage.text}</p>
                    <div className="passage-foot">
                      <span className="det-group">
                        {passage.annotations && Object.keys(passage.annotations).length > 0 && (
                          <span className="det" title="Each annotator's label, and how the final gold label was decided">
                            {(["A", "B", "adjudicated"] as AnnotatorRole[]).filter((r) => passage.annotations?.[r]).map((r) => `${r === "adjudicated" ? "Adj" : r}: ${humanize(passage.annotations![r]!.label)}`).join(" · ")}
                            {" · "}{passage.label_status === "disputed" ? "disputed, needs adjudication" : `final ${passage.gold_label ? humanize(passage.gold_label) : "none"}`}
                          </span>
                        )}
                        {gold.some((g) => g.span_id === passage.span_id && g.role === role) && (
                          <span className="det yes">Gold ({role === "adjudicated" ? "adjudicated" : role}): {gold.filter((g) => g.span_id === passage.span_id && g.role === role).length}</span>
                        )}
                        <span className={passage.detected ? "det yes" : "det"}>Rules: {passage.detected ? "requirement" : "not"} · {passage.reason}</span>
                        {passage.ai && (
                          <span className={passage.ai.is_requirement ? "det yes" : "det"} title={passage.ai.reason ?? ""}>
                            AI: {passage.ai.status === "error" ? "no answer" : passage.ai.is_requirement ? "requirement" : "not"}
                            {passage.ai.reason ? ` · ${passage.ai.reason}` : ""}
                          </span>
                        )}
                      </span>
                      <div className="label-group" role="group" aria-label="Gold label">
                        <LabelButton passage={passage} role={role} value="requirement" onLabel={label} title="Requirement"><Check size={13} /></LabelButton>
                        <LabelButton passage={passage} role={role} value="non_requirement" onLabel={label} title="Not a requirement"><X size={13} /></LabelButton>
                        <LabelButton passage={passage} role={role} value="uncertain" onLabel={label} title="Uncertain"><CircleHelp size={13} /></LabelButton>
                      </div>
                    </div>
                  </div>
                </li>
              ))}
              {visiblePassages.length > 400 && <li className="queue-empty">Showing the first 400. Use search or a filter to narrow the list.</li>}
              {visiblePassages.length === 0 && <li className="queue-empty">No passages match this view.</li>}
            </ul>
          )}
          </>)}
        </section>

        {tab === "records" && selected && !(method === "ai" && (running || showAiForm)) ? (
          <RecordDetail
            item={selected}
            meta={meta}
            editing={editing}
            onEditing={setEditing}
            onLocate={() => {
              setPage(selected.record.evidence.page ?? 1);
              setFocusToken((n) => n + 1);
            }}
            onDecide={(decision) => void decide(decision)}
            onSave={save}
            onRestore={() => void restore()}
            onUndo={() => void undo()}
          />
        ) : (
          <section className={tab === "passages" && selectedPassage ? "detail" : "detail detail-help"}>
            {tab === "passages" && selectedPassage ? (
              <GoldPanel passage={selectedPassage} meta={meta} gold={gold} reviewer={reviewer} role={role} onChange={setGold} />
            ) : tab === "passages" ? (
              <EmptyState icon={<Tags size={22} />} title="Build the gold sample">
                <p>Label each passage independently of what the rules detected. These labels produce the measured precision, recall and F1 on the Evaluation page.</p>
                <p>Select a passage labeled as a requirement to mark its gold requirements: exact words and numeric limits.</p>
                <ul className="help-list">
                  <li><Check size={13} /> Requirement</li>
                  <li><X size={13} /> Not a requirement</li>
                  <li><CircleHelp size={13} /> Uncertain, excluded from scores</li>
                </ul>
              </EmptyState>
            ) : (
              method === "ai" && recordSets.ai.length === 0 ? (
                <EmptyState icon={<Bot size={22} />} title="Compare with the AI">
                  <p>Run the AI on this document to compare its records with the rules. Its output goes through the same source checks.</p>
                </EmptyState>
              ) : (
                <EmptyState icon={<Inbox size={22} />} title="No record selected" />
              )
            )}
          </section>
        )}
      </div>
    </div>
  );
}

function LabelButton({ passage, role, value, onLabel, title, children }: { passage: Passage; role: AnnotatorRole; value: GoldLabel; onLabel: (p: Passage, v: GoldLabel) => void; title: string; children: React.ReactNode }) {
  const active = passage.annotations?.[role]?.label === value;
  return (
    <button
      className={`label-btn${active ? ` on-${value}` : ""}`}
      title={title}
      aria-label={title}
      aria-pressed={active}
      onClick={(event) => {
        event.stopPropagation();
        onLabel(passage, value);
      }}
    >
      {children}
    </button>
  );
}
