import { AlertTriangle, ArrowRight, DatabaseBackup, Download, FileText, RefreshCw, Sparkles, Trash2, Upload, UploadCloud } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, auditExportUrl, backupUrl, type UploadJob } from "../api";
import { useApp } from "../App";
import { EmptyState } from "../components/Shared";
import type { DocumentItem, Meta } from "../types";

const STAGE: Record<UploadJob["status"], string> = {
  queued: "Waiting to start",
  parsing: "Reading pages",
  extracting: "Finding requirements",
  saving: "Saving",
  done: "Done",
  failed: "Failed",
};

export default function DocumentsPage() {
  const { notify } = useApp();
  const navigate = useNavigate();
  const [documents, setDocuments] = useState<DocumentItem[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [job, setJob] = useState<UploadJob | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const restoreInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(() => {
    setLoadError(null);
    api.documents().then(setDocuments, (error: Error) => setLoadError(error.message));
  }, []);

  useEffect(refresh, [refresh]);
  useEffect(() => {
    api.meta().then(setMeta, () => undefined);
  }, []);

  const finish = (document: DocumentItem, duplicate: boolean) => {
    if (duplicate) notify("This exact file is already in the corpus, so it was not added twice.");
    navigate(`/documents/${document.id}`);
  };

  const upload = async (file?: File) => {
    if (!file) return;
    setUploadError(null);
    const limit = meta?.limits?.upload_mb ?? 60;
    if (!file.name.toLowerCase().endsWith(".pdf") && file.type !== "application/pdf") {
      setUploadError(`“${file.name}” is not a PDF file. Only PDF files are supported.`);
      return;
    }
    if (file.size > limit * 1024 * 1024) {
      setUploadError(`“${file.name}” is ${(file.size / 1048576).toFixed(1)} MB; the limit is ${limit} MB.`);
      return;
    }
    setBusy(`Uploading ${file.name}…`);
    try {
      let { job: current } = await api.uploadInBackground(file);
      setJob(current);
      while (current.status !== "done" && current.status !== "failed") {
        await new Promise((resolve) => window.setTimeout(resolve, 600));
        current = await api.job(current.id);
        setJob(current);
      }
      if (current.status === "failed" || !current.document) {
        setUploadError(current.message ?? "This PDF could not be processed.");
      } else {
        finish(current.document, current.duplicate);
      }
    } catch (error) {
      setUploadError((error as Error).message);
    } finally {
      setBusy(null);
      setJob(null);
    }
  };

  const loadSample = async () => {
    setBusy("Building the sample…");
    setUploadError(null);
    try {
      const { document, duplicate } = await api.sample();
      finish(document, duplicate);
    } catch (error) {
      setUploadError((error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const restore = async (file?: File) => {
    if (!file) return;
    if (!window.confirm(`Restore “${file.name}”? This only works into an empty workspace; nothing existing is overwritten.`)) return;
    setBusy("Restoring backup…");
    try {
      const result = await api.restoreBackup(file);
      notify(`Restored ${result.restored.documents} documents, ${result.restored.records} records and ${result.restored.audit} change-log entries.`);
      refresh();
    } catch (error) {
      notify((error as Error).message, "error");
    } finally {
      setBusy(null);
    }
  };

  const remove = async (document: DocumentItem) => {
    const reviewed = document.records.reviewed + document.passages.labeled;
    const detail = reviewed ? ` This also deletes ${reviewed} review decisions and labels, and their change log. Download a backup first if you may need them.` : "";
    if (!window.confirm(`Delete “${document.filename}”?${detail}`)) return;
    try {
      await api.deleteDocument(document.id);
      refresh();
    } catch (error) {
      notify((error as Error).message, "error");
    }
  };

  const progress = job && job.pages_total ? Math.round((job.pages_done / job.pages_total) * 100) : 0;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <span className="eyebrow">Corpus</span>
          <h1>Documents</h1>
          <p>Turn engineering PDFs into structured requirements, each one tied to the exact words it came from.</p>
        </div>
      </header>

      {documents && documents.length > 0 && <CorpusStats documents={documents} />}

      <div
        className={`dropzone${dragging ? " dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          void upload(event.dataTransfer.files[0]);
        }}
      >
        <UploadCloud size={26} aria-hidden />
        <div className="dropzone-text">
          <strong>{busy ?? "Drop a text-native PDF here"}</strong>
          <span>
            Processed on the EngiReq server you are connected to. Text leaves it only for AI runs on documents marked “External use allowed”.
            Up to {meta?.limits?.upload_mb ?? 60} MB. Scanned pages are reported as not processed; OCR is never run.
          </span>
          {job && (
            <div className="upload-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress} aria-label="Upload progress">
              <span className="bar"><i style={{ width: `${job.status === "parsing" ? progress : job.status === "queued" ? 0 : 100}%` }} /></span>
              <small>{STAGE[job.status]}{job.status === "parsing" ? `: page ${job.pages_done} of ${job.pages_total}` : ""}</small>
            </div>
          )}
        </div>
        <div className="dropzone-actions">
          <button className="btn btn-primary" disabled={!!busy} onClick={() => input.current?.click()}>
            Choose PDF
          </button>
          <button className="btn" disabled={!!busy} onClick={() => void loadSample()}>
            <Sparkles size={14} /> Load synthetic sample
          </button>
        </div>
        <input
          ref={input}
          type="file"
          accept="application/pdf,.pdf"
          hidden
          onChange={(event) => {
            void upload(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
      </div>

      {uploadError && (
        <div className="notice notice-error" role="alert">
          <AlertTriangle size={15} />
          <span>{uploadError}</span>
        </div>
      )}

      {documents === null && !loadError && <div className="page-loading" role="status">Loading documents…</div>}
      {loadError && (
        <EmptyState icon={<AlertTriangle size={22} />} title="The document list could not be loaded">
          <p>{loadError}</p>
          <button className="btn" onClick={refresh}><RefreshCw size={14} /> Try again</button>
        </EmptyState>
      )}

      {documents && documents.length === 0 && (
        <EmptyState icon={<FileText size={22} />} title="No documents yet">
          <p>Upload a PDF, or load the synthetic sample to see the full review flow. If you have a backup, restore it below.</p>
        </EmptyState>
      )}

      {documents && documents.length > 0 && (
        <div className="doc-list">
          {documents.map((document) => {
            const { total, reviewed } = document.records;
            const progressShare = total ? (reviewed / total) * 100 : 0;
            const scanned = document.scanned_pages?.length ?? 0;
            const layout = (document.page_reports ?? []).filter((r) => r.status === "processed" && r.warnings.length).length;
            return (
              <div className="doc-row" key={document.id}>
                <Link className="doc-main" to={`/documents/${document.id}`}>
                  <span className="doc-icon"><FileText size={18} /></span>
                  <span className="doc-name">
                    <strong>{document.filename}</strong>
                    <small>
                      {document.pages.length} {document.pages.length === 1 ? "page" : "pages"} · {document.passages.total} passages · SHA-256 <code title={document.sha256}>{document.sha256.slice(0, 10)}</code>
                    </small>
                  </span>
                  <span className="doc-tags">
                    {document.synthetic && <span className="tag">Synthetic</span>}
                    {scanned > 0 && <span className="tag tag-warn" title={`Pages ${document.scanned_pages!.join(", ")} have no reliable text layer and were not processed.`}>{scanned} not processed (scanned)</span>}
                    {layout > 0 && <span className="tag tag-outline" title="Pages with two columns, tables or footnotes: check the reading order.">{layout} {layout === 1 ? "page" : "pages"} to check</span>}
                    {document.partition !== "unassigned" && <span className="tag tag-outline">{({ train: "Train", validation: "Validation", test: "Held-out test" } as Record<string, string>)[document.partition] ?? document.partition}</span>}
                  </span>
                  <span className="doc-progress">
                    <span className="doc-progress-label">{reviewed} of {total} reviewed</span>
                    <span className="bar"><i style={{ width: `${progressShare}%` }} /></span>
                  </span>
                  <ArrowRight className="doc-go" size={16} aria-hidden />
                </Link>
                <button className="icon-btn" aria-label={`Delete ${document.filename}`} onClick={() => void remove(document)}>
                  <Trash2 size={15} />
                </button>
              </div>
            );
          })}
        </div>
      )}

      <section className="section" id="backup">
        <div className="section-head">
          <div>
            <h2><DatabaseBackup size={16} aria-hidden /> Backup and change log</h2>
            <p className="muted">
              A backup holds every document, label, review decision and the full change log. Restore it into an empty workspace, for example after the
              host lost its storage. Trained models are not included; they can be retrained from the labels.
            </p>
          </div>
        </div>
        <div className="action-row action-row-start">
          <a className="btn" href={backupUrl} download><Download size={14} /> Download backup</a>
          <button className="btn" disabled={!!busy} onClick={() => restoreInput.current?.click()}><Upload size={14} /> Restore backup</button>
          <a className="btn btn-quiet" href={auditExportUrl("csv")} download>Change log (CSV)</a>
          <a className="btn btn-quiet" href={auditExportUrl("jsonl")} download>Change log (JSONL)</a>
        </div>
        <input
          ref={restoreInput}
          type="file"
          accept=".zip,application/zip"
          hidden
          onChange={(event) => {
            void restore(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
      </section>
    </div>
  );
}

/** At-a-glance totals for the corpus: documents, passages, review progress and labels. */
function CorpusStats({ documents }: { documents: DocumentItem[] }) {
  const sum = (pick: (d: DocumentItem) => number) => documents.reduce((total, d) => total + pick(d), 0);
  const pages = sum((d) => d.pages.length);
  const passages = sum((d) => d.passages.total);
  const labeled = sum((d) => d.passages.labeled);
  const records = sum((d) => d.records.total);
  const reviewed = sum((d) => d.records.reviewed);
  const share = (part: number, whole: number) => (whole ? `${Math.round((part / whole) * 100)}%` : "—");
  return (
    <div className="stats" aria-label="Corpus summary">
      <div className="stat">
        <span className="stat-label">Documents</span>
        <span className="stat-value">{documents.length}</span>
        <span className="stat-sub">{pages} pages</span>
      </div>
      <div className="stat">
        <span className="stat-label">Passages</span>
        <span className="stat-value">{passages}</span>
        <span className="stat-sub">{labeled} labeled ({share(labeled, passages)})</span>
      </div>
      <div className="stat">
        <span className="stat-label">Records reviewed</span>
        <span className="stat-value">{share(reviewed, records)}</span>
        <span className="stat-sub">{reviewed} of {records} records</span>
      </div>
      <div className="stat">
        <span className="stat-label">Split</span>
        <span className="stat-value">{documents.filter((d) => d.partition !== "unassigned").length}</span>
        <span className="stat-sub">documents in train / validation / test</span>
      </div>
    </div>
  );
}
