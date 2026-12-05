import { AlertTriangle, Beaker, CheckCircle2, Tags, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useApp } from "../App";
import { EmptyState } from "../components/Shared";
import { compactNumber, duration, humanize, money, percent, score } from "../format";
import type { Agreement, SplitManifest, LearnedComparison, LearnedName, LearnedSplit, LearnedStatus, ByPartition, LlmComparison, Evaluation, MetricValue, Overall, RegressionResult, SplitMetrics } from "../types";

const PARTITIONS = [
  { id: "all", label: "All documents" },
  { id: "train", label: "Train" },
  { id: "validation", label: "Validation" },
  { id: "test", label: "Held-out test" },
  { id: "unassigned", label: "Unassigned" },
];

const OUTCOME_LABEL: Record<Overall, string> = { pass: "Source-verified", warn: "Needs attention", abstain: "Abstained" };

export default function EvaluationPage() {
  const { notify } = useApp();
  const [partition, setPartition] = useState("all");
  const [data, setData] = useState<Evaluation | null>(null);
  const [regression, setRegression] = useState<RegressionResult | null>(null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    let active = true;
    api.evaluation(partition).then((result) => active && setData(result), (error: Error) => notify(error.message, "error"));
    return () => {
      active = false;
    };
  }, [partition, notify]);

  const runRegression = async () => {
    setRunning(true);
    try {
      setRegression(await api.regression());
    } catch (error) {
      notify((error as Error).message, "error");
    } finally {
      setRunning(false);
    }
  };

  const detection = data?.detection;
  const review = data?.review;
  const maxEdits = review ? Math.max(1, ...Object.values(review.field_edits)) : 1;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <span className="eyebrow">Results</span>
          <h1>Evaluation</h1>
          <p>Every number comes from labels and decisions stored in this workspace. Nothing is estimated or pre-filled.</p>
        </div>
        <div className="chips">
          {PARTITIONS.map((p) => (
            <button key={p.id} className={partition === p.id ? "chip active" : "chip"} onClick={() => setPartition(p.id)}>{p.label}</button>
          ))}
        </div>
      </header>

      {data?.demo ? (
        <div className="notice" role="note">
          <AlertTriangle size={15} />
          <span>Demo workspace: every document and label here is synthetic, generated from templates. Training and test share those templates, so learned methods look better than they would on real documents. Use these numbers to show how the evaluation works, never as findings.</span>
        </div>
      ) : data && data.synthetic_documents > 0 && (
        <div className="notice">
          <AlertTriangle size={15} />
          <span>{data.synthetic_documents} of {data.documents} documents here are synthetic. Do not report these scores as research results.</span>
        </div>
      )}

      <nav className="page-nav" aria-label="On this page">
        <a href="#by-split">Rules B0 by split</a>
        <a href="#learned">Learned detectors</a>
        <a href="#llm">LLM and hybrid</a>
        <a href="#agreement">Annotation agreement</a>
        <a href="#split">Document split</a>
        <a href="#detection">Detection details</a>
        <a href="#review">Expert review</a>
        <a href="#regression">Regression check</a>
      </nav>

      <div id="by-split" className="anchor">{data?.by_partition && <SplitSection data={data.by_partition} />}</div>
      <div id="learned" className="anchor">{data?.learned && <LearnedSection learned={data.learned} />}</div>
      <div id="llm" className="anchor">{data?.llm && <LlmSection llm={data.llm} />}</div>
      <div id="agreement" className="anchor">{data?.agreement && <AgreementSection agreement={data.agreement} />}</div>
      <div id="split" className="anchor"><ManifestSection /></div>

      <section className="section" id="detection">
        <h2>Requirement detection · rules B0</h2>
        {detection && detection.labeled === 0 ? (
          <EmptyState icon={<Tags size={22} />} title="No labeled passages in this view">
            <p>Open a document, choose Label passages, and mark what is and is not a requirement. Scores appear here as soon as labels exist.</p>
            <Link className="btn" to="/documents">Go to documents</Link>
          </EmptyState>
        ) : detection && (
          <>
            <div className="tiles">
              <Tile label="F1 (requirement class)" value={score(detection.f1)} sub={detection.f1_ci95 ? `95% CI ${score(detection.f1_ci95[0])}–${score(detection.f1_ci95[1])}` : "Interval needs 2+ documents"} primary />
              <Tile label="Precision" value={score(detection.precision)} sub={`${detection.confusion.tp} of ${detection.confusion.tp + detection.confusion.fp} detected`} />
              <Tile label="Recall" value={score(detection.recall)} sub={`${detection.confusion.tp} of ${detection.confusion.tp + detection.confusion.fn} labeled`} />
              <Tile label="Macro-F1" value={score(detection.macro_f1)} sub={`${detection.labeled} passages${detection.uncertain_excluded ? `, ${detection.uncertain_excluded} uncertain excluded` : ""}`} />
            </div>

            <div className="two-col">
              <div>
                <h3>Confusion matrix</h3>
                <table className="matrix">
                  <thead>
                    <tr><th /><th>Detected</th><th>Not detected</th></tr>
                  </thead>
                  <tbody>
                    <tr><th>Requirement</th><td className="good">{detection.confusion.tp}<small>true positive</small></td><td className="bad">{detection.confusion.fn}<small>missed</small></td></tr>
                    <tr><th>Not a requirement</th><td className="bad">{detection.confusion.fp}<small>false alarm</small></td><td className="good">{detection.confusion.tn}<small>true negative</small></td></tr>
                  </tbody>
                </table>
              </div>
              <div>
                <h3>By document</h3>
                <table className="table">
                  <thead><tr><th>Document</th><th className="num">Labeled</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th></tr></thead>
                  <tbody>
                    {detection.documents.map((row) => (
                      <tr key={row.document_id}>
                        <td><Link to={`/documents/${row.document_id}`}>{row.filename}</Link></td>
                        <td className="num">{row.labeled}</td><td className="num">{score(row.precision)}</td><td className="num">{score(row.recall)}</td><td className="num">{score(row.f1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {detection.errors.length > 0 && (
              <details className="disclosure errors" open={detection.errors.length <= 8}>
                <summary>Error examples ({detection.errors.length})</summary>
                <ul className="error-list">
                  {detection.errors.map((error) => (
                    <li key={error.span_id}>
                      <span className={`err-kind ${error.kind}`}>{error.kind === "fp" ? "False alarm" : "Missed"}</span>
                      <p>{error.text}</p>
                      <small>{error.filename}{error.page ? `, page ${error.page}` : ""} · {error.reason}</small>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}
      </section>

      {review && (
        <section className="section" id="review">
          <h2>Expert review</h2>
          {review.reviewed === 0 ? (
            <p className="muted">No records in this view have been reviewed yet. {review.total_records} are waiting.</p>
          ) : (
            <>
              <div className="tiles">
                <Tile label="Accepted unchanged" value={percent(review.accepted_unchanged_rate)} sub={`${review.status.accepted} of ${review.reviewed} reviewed`} />
                <Tile label="Kept after review" value={percent(review.kept_rate)} sub={`${review.status.edited} corrected, ${review.status.rejected} rejected`} />
                <Tile label="Median time per kept record" value={duration(review.median_ms_per_kept_record)} sub="Measured in the review screen" />
                <Tile label="Remaining" value={String(review.status.unreviewed)} sub={`of ${review.total_records} records`} />
              </div>
              <div className="two-col">
                <div>
                  <h3>Reviewer decision by validator outcome</h3>
                  <table className="table">
                    <thead><tr><th>Validator</th><th className="num">Accepted</th><th className="num">Corrected</th><th className="num">Rejected</th><th className="num">Open</th></tr></thead>
                    <tbody>
                      {(Object.keys(OUTCOME_LABEL) as Overall[]).map((key) => {
                        const row = review.validator_outcomes[key];
                        return <tr key={key}><td>{OUTCOME_LABEL[key]}</td><td className="num">{row.accepted}</td><td className="num">{row.edited}</td><td className="num">{row.rejected}</td><td className="num">{row.unreviewed}</td></tr>;
                      })}
                    </tbody>
                  </table>
                </div>
                <div>
                  <h3>Corrections by field</h3>
                  <ul className="hbars">
                    {Object.entries(review.field_edits).map(([field, count]) => (
                      <li key={field}>
                        <span>{humanize(field)}</span>
                        <span className="hbar"><i style={{ width: `${(count / maxEdits) * 100}%` }} /></span>
                        <span className="num">{count}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </>
          )}
        </section>
      )}

      <section className="section" id="regression">
        <div className="section-head">
          <div>
            <h2>Rule regression check</h2>
            <p className="muted">Synthetic sentences written alongside the rules. This confirms the software still behaves as designed. It says nothing about real-world accuracy.</p>
          </div>
          <button className="btn" disabled={running} onClick={() => void runRegression()}>
            <Beaker size={14} /> {running ? "Running…" : "Run check"}
          </button>
        </div>
        {regression && (
          <div className="regression">
            <span className={regression.failures.length ? "reg-status fail" : "reg-status ok"}>
              {regression.failures.length ? <XCircle size={16} /> : <CheckCircle2 size={16} />}
              {regression.cases - regression.failures.length} of {regression.cases} cases behave as expected
            </span>
            <ul>
              {regression.failures.map((failure) => <li key={failure.text}>{failure.text}</li>)}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}

const LABEL_NAMES: Record<string, string> = { requirement: "Requirement", non_requirement: "Not a requirement", uncertain: "Uncertain" };

/** Agreement between annotators A and B, from their separate annotations. */
function AgreementSection({ agreement }: { agreement: Agreement }) {
  const statuses = Object.entries(agreement.label_status).map(([k, v]) => `${v} ${humanize(k.replace(":", " "))}`).join(" · ");
  const labels = Object.keys(LABEL_NAMES);
  const spans = agreement.spans;
  return (
    <section className="section">
      <h2>Annotation agreement</h2>
      <p className="muted">
        {statuses || "No passages are annotated yet."} Disputed passages have no gold label until someone adjudicates them.
      </p>
      {agreement.status !== "ok" ? (
        <p className="muted">No passage has been labeled by both annotator A and annotator B yet, so there is no agreement to report.</p>
      ) : (
        <>
          <div className="tiles">
            <div className="tile tile-primary">
              <span className="tile-label">Cohen's kappa (labels)</span>
              <span className="tile-value">{score(agreement.kappa?.value)}</span>
              <span className="tile-sub">{agreement.kappa?.ci95 ? `95% CI ${score(agreement.kappa.ci95[0])}–${score(agreement.kappa.ci95[1])}` : "Interval needs 2+ documents"}</span>
            </div>
            <div className="tile">
              <span className="tile-label">Observed agreement</span>
              <span className="tile-value">{percent(agreement.observed_agreement?.value)}</span>
              <span className="tile-sub">{agreement.passages_double_labeled} passages in {agreement.documents_double_labeled} documents</span>
            </div>
            <div className="tile">
              <span className="tile-label">Span agreement</span>
              <span className="tile-value">{spans?.status === "ok" ? score(spans.agreement?.value) : "—"}</span>
              <span className="tile-sub">{spans?.status === "ok" ? `IoU ≥ ${spans.threshold}, mean IoU ${score(spans.mean_iou)}` : "Needs requirements marked by both annotators"}</span>
            </div>
            <div className="tile">
              <span className="tile-label">Constraint agreement (F1)</span>
              <span className="tile-value">{spans?.status === "ok" ? score(spans.constraints?.f1) : "—"}</span>
              <span className="tile-sub">{spans?.status === "ok" ? `component ${percent(spans.component_agreement)} · action ${percent(spans.action_agreement)} · modality ${percent(spans.modality_agreement)}` : "On matched spans"}</span>
            </div>
          </div>
          <table className="matrix">
            <thead><tr><th>A \ B</th>{labels.map((b) => <th key={b}>{LABEL_NAMES[b]}</th>)}</tr></thead>
            <tbody>
              {labels.map((a) => (
                <tr key={a}><th>{LABEL_NAMES[a]}</th>{labels.map((b) => <td key={b} className={a === b ? "good" : ""}>{agreement.confusion?.[`${a}|${b}`] ?? 0}</td>)}</tr>
              ))}
            </tbody>
          </table>
          {spans && spans.passages_missing_spans > 0 && (
            <p className="fineprint">{spans.passages_missing_spans} passages both labeled as requirements are left out of span agreement: one annotator has not marked their requirements.</p>
          )}
        </>
      )}
    </section>
  );
}

/** The current split manifest, read only. Splits are made with the split command, never in the browser. */
function ManifestSection() {
  const [split, setSplit] = useState<{ manifest: SplitManifest | null; versions: number } | null>(null);
  useEffect(() => {
    api.split().then(setSplit, () => undefined);
  }, []);
  if (!split) return null;
  const manifest = split.manifest;
  return (
    <section className="section">
      <h2>Document split</h2>
      {!manifest ? (
        <p className="muted">No split manifest yet. Splits assign whole documents to train, validation and test (about 70/15/15), seeded, with duplicates kept together. Create one with <code>python -m engireq.split</code>; it needs a licence note for every document.</p>
      ) : (
        <>
          <p className="muted">
            Manifest v{manifest.version} <code>{manifest.manifest_hash.slice(0, 12)}</code>, seed {manifest.seed}, {manifest.created_at.slice(0, 10)}: {manifest.counts.train} train · {manifest.counts.validation} validation · {manifest.counts.test} test documents.
            {" "}{manifest.duplicate_pairs.length} duplicate {manifest.duplicate_pairs.length === 1 ? "pair" : "pairs"} kept in the same partition. The manifest cannot be edited; later versions only add documents.
          </p>
          <details className="disclosure">
            <summary>Documents ({manifest.documents.length})</summary>
            <table className="table">
              <thead><tr><th>Document</th><th>Split</th><th>Duplicate group</th><th>Licence note</th></tr></thead>
              <tbody>
                {manifest.documents.map((d) => (
                  <tr key={d.id}><td>{d.filename}</td><td>{d.split}</td><td>{d.duplicate_group}</td><td>{d.licence_note}</td></tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      )}
    </section>
  );
}

function LlmSection({ llm }: { llm: LlmComparison }) {
  const label = Object.fromEntries([["b0", "B0 rules"], ...llm.variants.map((v) => [v.key, v.label])]) as Record<string, string>;
  return (
    <section className="section">
      <div className="section-head">
        <div>
          <h2>LLM extractor B3, hybrid B4 and ablations</h2>
          <p className="muted">
            {llm.status === "ok"
              ? "Every variant on identical passages of real documents, with B0 for reference. Few-shot example passages are left out. Validator ablations re-check the same B4 answers, so they cost no extra calls."
              : llm.reason}
          </p>
        </div>
      </div>
      {llm.status === "ok" && SPLITS.map(({ id, label: splitLabel }) => {
        const split = llm.partitions[id];
        if (!split) return null;
        const counts = `${split.passages} passages in ${split.documents} ${split.documents === 1 ? "document" : "documents"} · ${split.labels.requirement} requirement / ${split.labels.non_requirement} not labeled${split.fewshot_excluded ? ` · ${split.fewshot_excluded} few-shot passages left out` : ""}`;
        if (split.status !== "ok" || !split.metrics || !split.facts) {
          return (
            <div key={id} className="b1-split">
              <h3>{splitLabel}</h3>
              <p className="muted">{split.passages ? `${counts}. ` : ""}Not reported: {split.reason}</p>
            </div>
          );
        }
        const metrics = split.metrics;
        const facts = split.facts;
        const columns = ["b0", ...split.variants];
        const noLabels = (m: SplitMetrics) => (m.detection.status === "no_labels" ? "no labels yet" : null);
        const noGold = (m: SplitMetrics) => (m.constraints.status === "no_gold" ? "no gold yet" : null);
        const rows: { label: string; pick: (m: SplitMetrics) => MetricValue | undefined; missing: (m: SplitMetrics) => string | null; pct?: boolean }[] = [
          { label: "Detection F1", pick: (m) => m.detection.metrics?.f1, missing: noLabels },
          { label: "Precision", pick: (m) => m.detection.metrics?.precision, missing: noLabels },
          { label: "Recall", pick: (m) => m.detection.metrics?.recall, missing: noLabels },
          { label: "Constraint exact match F1", pick: (m) => m.constraints.metrics?.f1, missing: noGold },
          { label: `Source-link accuracy (IoU ≥ ${llm.span_iou_threshold})`, pick: (m) => m.source_link.metrics?.accuracy, missing: noGold, pct: true },
          { label: "Unsupported-output rate", pick: (m) => m.unsupported.metrics?.rate, missing: (m) => (m.unsupported.status === "no_records" ? "no records" : null), pct: true },
        ];
        return (
          <div key={id} className="b1-split">
            <h3>{splitLabel}</h3>
            <p className="muted">{counts}.</p>
            <table className="table compare">
              <thead><tr><th>Metric</th>{columns.map((c) => <th key={c} className="num">{label[c]}</th>)}</tr></thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.label}>
                    <td>{row.label}</td>
                    {columns.map((c) => <MetricCell key={c} metric={row.pick(metrics[c])} missing={row.missing(metrics[c])} asPercent={row.pct} />)}
                  </tr>
                ))}
              </tbody>
            </table>
            <table className="table compare">
              <thead>
                <tr>
                  <th>Variant</th><th>Validator</th><th className="num">Records</th><th className="num">Held for review</th><th className="num">Invalid answers</th>
                  <th className="num">Quotes at wrong offsets</th><th className="num">Calls</th><th className="num">Tokens</th><th className="num">Cost</th><th className="num">Time</th>
                </tr>
              </thead>
              <tbody>
                {split.variants.map((key) => {
                  const f = facts[key];
                  return (
                    <tr key={key} title={`${f.models.join(", ")} · ${f.prompt_versions.join(", ")}`}>
                      <td>{f.label}</td>
                      <td>{f.validator}</td>
                      <td className="num">{f.records}</td>
                      <td className="num">{percent(f.held_for_review_rate)}</td>
                      <td className="num">{f.invalid_outputs}{f.failed_calls ? ` (+${f.failed_calls} failed)` : ""}</td>
                      <td className="num">{f.quotes_misplaced}</td>
                      <td className="num">{f.shares_calls_with ? `same as ${label[f.shares_calls_with]}` : f.calls}</td>
                      <td className="num">{compactNumber(f.prompt_tokens + f.completion_tokens)}</td>
                      <td className="num">{money(f.cost_usd)}</td>
                      <td className="num">{duration(f.elapsed_ms)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        );
      })}
      <ul className="notes">
        <li>B3 delivers every record it produces. B4 delivers only records that pass the validator; the rest are held for expert review, never repaired. "Held for review" is the share held back.</li>
        <li>Invalid answers (not JSON) count as "not a requirement" with no records, so the unconstrained ablation is scored on the same passages.</li>
        <li>"Quotes at wrong offsets" counts quotes that occur in the passage but not at the offsets the model stated. They stay as stated.</li>
      </ul>
    </section>
  );
}

const SPLITS = [
  { id: "train", label: "Train" },
  { id: "validation", label: "Validation" },
  { id: "test", label: "Held-out test" },
  { id: "unassigned", label: "Unassigned" },
] as const;

/** A metric with its document-bootstrap interval, or the reason there is no number. */
function MetricCell({ metric, missing, asPercent, evidence }: { metric: MetricValue | undefined; missing: string | null; asPercent?: boolean; evidence?: boolean }) {
  const extra = evidence ? " col-evidence" : "";
  if (missing) return <td className={`num muted${extra}`}>{missing}</td>;
  const show = asPercent ? percent : score;
  return (
    <td className={`num${extra}`}>
      {show(metric?.value ?? null)}
      <small className="ci">{metric?.ci95 ? `${show(metric.ci95[0])}–${show(metric.ci95[1])}` : "CI needs 2+ documents"}</small>
    </td>
  );
}

function SplitSection({ data }: { data: ByPartition }) {
  const parts = SPLITS.map((s) => ({ ...s, m: data.partitions[s.id] }));
  const noLabels = (m: SplitMetrics) => (m.detection.status === "no_labels" ? "no labels yet" : null);
  const noGold = (m: SplitMetrics) => (m.constraints.status === "no_gold" ? "no gold yet" : null);
  const noRecords = (m: SplitMetrics) => (m.unsupported.status === "no_records" ? "no records" : null);
  const rows: { label: string; hint: string; pick: (m: SplitMetrics) => MetricValue | undefined; missing: (m: SplitMetrics) => string | null; pct?: boolean }[] = [
    { label: "Detection F1", hint: "requirement class", pick: (m) => m.detection.metrics?.f1, missing: noLabels },
    { label: "Precision", hint: "detection", pick: (m) => m.detection.metrics?.precision, missing: noLabels },
    { label: "Recall", hint: "detection", pick: (m) => m.detection.metrics?.recall, missing: noLabels },
    { label: "Macro-F1", hint: "both classes", pick: (m) => m.detection.metrics?.macro_f1, missing: noLabels },
    { label: "Constraint exact match F1", hint: "operator, value, unit and condition", pick: (m) => m.constraints.metrics?.f1, missing: noGold },
    { label: "Source-link accuracy", hint: `span IoU ≥ ${data.span_iou_threshold}`, pick: (m) => m.source_link.metrics?.accuracy, missing: noGold, pct: true },
    { label: "Unsupported-output rate", hint: "field values not found in the source", pick: (m) => m.unsupported.metrics?.rate, missing: noRecords, pct: true },
  ];
  const documents = parts.flatMap((p) => p.m.by_document.map((d) => ({ ...d, split: p.label })));
  return (
    <section className="section">
      <div className="section-head">
        <div>
          <h2>Rules B0 by split</h2>
          <p className="muted">
            From stored gold labels and the original (unreviewed) B0 output. Intervals: 95%, {data.bootstrap_resamples.toLocaleString()} resamples of whole documents.
            Only the held-out test column is evidence for the paper.
          </p>
        </div>
      </div>
      <table className="table compare">
        <thead>
          <tr><th>Metric</th>{parts.map((p) => <th key={p.id} className={`num${p.id === "test" ? " col-evidence" : ""}`}>{p.label}{p.id === "test" && <span className="evidence-tag">evidence</span>}<small className="ci">{p.m.documents} documents</small></th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <td>{row.label}<small className="ci">{row.hint}</small></td>
              {parts.map((p) => <MetricCell key={p.id} metric={row.pick(p.m)} missing={row.missing(p.m)} asPercent={row.pct} evidence={p.id === "test"} />)}
            </tr>
          ))}
          <tr>
            <td>Gold coverage<small className="ci">labeled passages · gold requirements</small></td>
            {parts.map((p) => (
              <td key={p.id} className="num">
                {p.m.detection.labeled} · {p.m.constraints.gold_requirements}
                {p.m.constraints.requirement_passages_without_gold > 0 && (
                  <small className="ci">{p.m.constraints.requirement_passages_without_gold} requirement passages without gold</small>
                )}
              </td>
            ))}
          </tr>
          <tr>
            <td>Reversed operators<small className="ci">counted as errors in exact match</small></td>
            {parts.map((p) => <td key={p.id} className="num">{noGold(p.m) ?? p.m.constraints.counts.reversed_operator}</td>)}
          </tr>
        </tbody>
      </table>

      {documents.length > 0 && (
        <details className="disclosure">
          <summary>By document ({documents.length})</summary>
          <table className="table">
            <thead>
              <tr>
                <th>Document</th><th>Split</th><th className="num">Labeled</th><th className="num">Precision</th><th className="num">Recall</th>
                <th className="num">F1</th><th className="num">Macro-F1</th><th className="num">Constraint F1</th><th className="num">Source link</th><th className="num">Unsupported</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((d) => (
                <tr key={d.document_id}>
                  <td><Link to={`/documents/${d.document_id}`}>{d.filename}</Link></td>
                  <td>{d.split}</td>
                  <td className="num">{d.labeled}</td>
                  {d.detection ? (
                    <>
                      <td className="num">{score(d.detection.precision)}</td><td className="num">{score(d.detection.recall)}</td>
                      <td className="num">{score(d.detection.f1)}</td><td className="num">{score(d.detection.macro_f1)}</td>
                    </>
                  ) : <td className="num muted" colSpan={4}>no labels yet</td>}
                  <td className="num">{d.constraints ? score(d.constraints.f1) : <span className="muted">no gold yet</span>}</td>
                  <td className="num">{d.gold_requirements ? percent(d.source_link_accuracy) : <span className="muted">no gold yet</span>}</td>
                  <td className="num">{percent(d.unsupported_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <ul className="notes">
        <li>Constraint exact match and source links are measured only on passages labeled as requirements that have gold requirements marked. A record counts as correctly linked when its span overlaps one gold requirement with IoU ≥ {data.span_iou_threshold}, one to one.</li>
        <li>The unsupported-output rate needs no labels: every field value is checked against the source text.</li>
      </ul>
    </section>
  );
}

const METHOD_LABEL: Record<"b0" | LearnedName, string> = { b0: "B0 rules", b1: "B1 TF-IDF + LR", b2: "B2 DistilBERT" };

function LearnedSection({ learned }: { learned: LearnedComparison }) {
  const trained = (Object.entries(learned.methods) as [LearnedName, LearnedStatus][]).filter(([, s]) => s.status === "ok");
  return (
    <section className="section">
      <div className="section-head">
        <div>
          <h2>Rules vs learned detectors</h2>
          <p className="muted">
            Every method on identical passages, with the same metric code. B1 and B2 differ from B0 only in detection; their record fields come from B0's slot extractor.
          </p>
        </div>
      </div>
      <ul className="notes">
        {(Object.entries(learned.methods) as [LearnedName, LearnedStatus][]).map(([name, status]) => (
          <li key={name}>
            <strong>{METHOD_LABEL[name]}:</strong>{" "}
            {status.status === "ok" && status.model
              ? <>{status.model.method}, trained {status.model.created_at.slice(0, 10)} on {status.model.training_passages} passages from {status.model.training_documents} train documents. {Object.entries(status.model.settings).map(([k, v]) => `${k} ${v}`).join(", ")}. Chosen by {status.model.validation} (validation F1 {score(status.model.cv_f1)}). Manifest <code>{status.model.manifest_hash.slice(0, 16)}</code>.</>
              : status.reason}
          </li>
        ))}
      </ul>
      {(learned.warnings ?? []).map((warning) => (
        <div className="notice" key={warning}>
          <AlertTriangle size={15} />
          <span>{warning}</span>
        </div>
      ))}
      {trained.length > 0 && SPLITS.map(({ id, label }) => {
        const split = learned.partitions[id];
        if (!split) return null;
        const counts = `${split.passages} passages in ${split.documents} ${split.documents === 1 ? "document" : "documents"} · ${split.labels.requirement} requirement / ${split.labels.non_requirement} not labeled`;
        if (split.status !== "ok" || !split.metrics) {
          return (
            <div key={id} className="b1-split">
              <h3>{label}</h3>
              <p className="muted">{split.passages ? `${counts}. ` : ""}Not reported: {split.reason}</p>
            </div>
          );
        }
        const metrics = split.metrics;
        const columns: ("b0" | LearnedName)[] = ["b0", ...split.methods];
        const missingDetection = (m: SplitMetrics) => (m.detection.status === "no_labels" ? "no labels yet" : null);
        const missingGold = (m: SplitMetrics) => (m.constraints.status === "no_gold" ? "no gold yet" : null);
        const rows: { label: string; pick: (m: SplitMetrics) => MetricValue | undefined; missing: (m: SplitMetrics) => string | null; pct?: boolean }[] = [
          { label: "Detection F1", pick: (m) => m.detection.metrics?.f1, missing: missingDetection },
          { label: "Precision", pick: (m) => m.detection.metrics?.precision, missing: missingDetection },
          { label: "Recall", pick: (m) => m.detection.metrics?.recall, missing: missingDetection },
          { label: "Macro-F1", pick: (m) => m.detection.metrics?.macro_f1, missing: missingDetection },
          { label: "Constraint exact match F1", pick: (m) => m.constraints.metrics?.f1, missing: missingGold },
          { label: `Source-link accuracy (IoU ≥ ${learned.span_iou_threshold})`, pick: (m) => m.source_link.metrics?.accuracy, missing: missingGold, pct: true },
          { label: "Unsupported-output rate", pick: (m) => m.unsupported.metrics?.rate, missing: (m) => (m.unsupported.status === "no_records" ? "no records" : null), pct: true },
        ];
        return (
          <div key={id} className="b1-split">
            <h3>{label}</h3>
            <p className="muted">{counts}.{id === "validation" ? " Validation chose each model's settings, so these scores are optimistic." : ""}</p>
            <table className="table compare">
              <thead><tr><th>Metric</th>{columns.map((c) => <th key={c} className="num">{METHOD_LABEL[c]}</th>)}</tr></thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.label}>
                    <td>{row.label}</td>
                    {columns.map((c) => {
                      const m = metrics[c] as SplitMetrics;
                      return <MetricCell key={c} metric={row.pick(m)} missing={row.missing(m)} asPercent={row.pct} />;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <CalibrationTable split={split} />
          </div>
        );
      })}
    </section>
  );
}

/** Calibration of predicted probabilities, reported separately from detection quality. */
function CalibrationTable({ split }: { split: LearnedSplit }) {
  const entries = split.methods.map((name) => [name, split.calibration?.[name]] as const).filter(([, c]) => c);
  if (entries.length === 0) return null;
  return (
    <details className="disclosure">
      <summary>Calibration of predicted probabilities</summary>
      <table className="table">
        <thead>
          <tr><th>Method</th><th className="num">ECE</th><th className="num">Brier score</th><th>Reliability: mean score → observed requirement rate (count), per bin</th></tr>
        </thead>
        <tbody>
          {entries.map(([name, cal]) => (
            <tr key={name}>
              <td>{METHOD_LABEL[name]}</td>
              {cal!.status !== "ok" ? <td className="num muted" colSpan={3}>no labels yet</td> : (
                <>
                  <MetricCell metric={cal!.ece} missing={null} />
                  <MetricCell metric={cal!.brier} missing={null} />
                  <td className="reliability">
                    {cal!.reliability!.filter((row) => row.count > 0).map((row) => (
                      <span key={row.low}>[{row.low.toFixed(1)}, {row.high.toFixed(1)}) {score(row.mean_score, 2)} → {score(row.requirement_rate, 2)} ({row.count})</span>
                    ))}
                  </td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="fineprint">ECE uses {entries[0][1]!.bins ?? 10} equal-width bins. Lower is better for both ECE and Brier score. No recalibration is applied.</p>
    </details>
  );
}

function Tile({ label, value, sub, primary }: { label: string; value: string; sub: string; primary?: boolean }) {
  return (
    <div className={`tile${primary ? " tile-primary" : ""}`}>
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      <span className="tile-sub">{sub}</span>
    </div>
  );
}
