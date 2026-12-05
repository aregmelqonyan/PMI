import { Bot, ListChecks, Play } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { Checks, ConstraintLine, Field, OverallBadge, Quote } from "../components/Shared";
import { humanize } from "../format";
import type { Method, PlaygroundResult } from "../types";

const EXAMPLES = [
  { label: "Negated limit", text: "During continuous discharge, the battery-case temperature shall not exceed 60 degrees Celsius." },
  { label: "Two obligations", text: "The relay shall open within 50 ms, and the indicator shall illuminate within 2 s." },
  { label: "Range", text: "The unit shall operate between -40 °C and 85 °C." },
  { label: "Not binding", text: "The battery subsystem should be lightweight." },
  { label: "Implicit limit", text: "Maximum allowable load: 150 N" },
  { label: "Unresolved value", text: "The heater power shall be TBD W during lunar night." },
  { label: "Inside a note", text: "Note: Thermal margins shall be reviewed by the design authority before each test campaign." },
];

export default function PlaygroundPage() {
  const { notify } = useApp();
  const [text, setText] = useState(EXAMPLES[0].text);
  const [result, setResult] = useState<PlaygroundResult | null>(null);
  const [running, setRunning] = useState(false);
  const [method, setMethod] = useState<Method>("b0");

  const run = useCallback(
    async (value: string, using: Method) => {
      if (!value.trim()) return;
      setRunning(true);
      try {
        setResult(await api.playground(value, using));
      } catch (error) {
        notify((error as Error).message, "error");
      } finally {
        setRunning(false);
      }
    },
    [notify],
  );

  useEffect(() => {
    void run(EXAMPLES[0].text, "b0");
  }, [run]);

  const nonRequirements = result?.passages.filter((p) => !p.detected) ?? [];

  return (
    <div className="page page-narrow">
      <header className="page-head">
        <div>
          <span className="eyebrow">Playground</span>
          <h1>Try a sentence</h1>
          <p>Compare how the rules and the AI read any wording. Both go through the same source checks. Nothing is saved.</p>
        </div>
        <div className="segmented" role="group" aria-label="Extraction method">
          <button className={method === "b0" ? "active" : ""} aria-pressed={method === "b0"} onClick={() => { setMethod("b0"); void run(text, "b0"); }}>
            <ListChecks size={14} /> Rules B0
          </button>
          <button className={method === "ai" ? "active" : ""} aria-pressed={method === "ai"} onClick={() => { setMethod("ai"); void run(text, "ai"); }}>
            <Bot size={14} /> AI hybrid B4
          </button>
        </div>
      </header>

      <div className="play-input">
        <textarea
          aria-label="Requirement text"
          rows={3}
          maxLength={5000}
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) void run(text, method);
          }}
        />
        <div className="play-bar">
          <div className="chips">
            {EXAMPLES.map((example) => (
              <button
                key={example.label}
                className={text === example.text ? "chip active" : "chip"}
                onClick={() => {
                  setText(example.text);
                  void run(example.text, method);
                }}
              >
                {example.label}
              </button>
            ))}
          </div>
          <button className="btn btn-primary" disabled={running || !text.trim()} onClick={() => void run(text, method)}>
            <Play size={14} /> {running ? (method === "ai" ? "Asking the AI…" : "Extracting…") : "Extract"}
          </button>
        </div>
      </div>

      {result?.records.map(({ record, validation }) => (
        <article className="card" key={record.requirement_id}>
          <div className="card-head">
            <h2>{record.component ?? record.action_or_state ?? "Requirement"}</h2>
            <OverallBadge overall={validation.overall} />
          </div>
          <Quote evidence={record.evidence} constraints={record.constraints} />
          {record.constraints.length > 0 && (
            <div className="constraints">
              {record.constraints.map((constraint, index) => <ConstraintLine key={index} constraint={constraint} />)}
            </div>
          )}
          <div className="play-columns">
            <dl className="fields">
              <Field label="Component" empty={!record.component}>{record.component}</Field>
              <Field label={record.negated && record.constraints.length === 0 ? "Prohibited action" : "Action or state"} empty={!record.action_or_state}>{record.action_or_state}</Field>
              <Field label="Condition" empty={!record.condition}>{record.condition}</Field>
              <Field label="Type">{humanize(record.requirement_type)}</Field>
            </dl>
            <Checks checks={validation.checks} />
          </div>
        </article>
      ))}

      {nonRequirements.map((passage) => (
        <article className="card card-muted" key={passage.span_id}>
          <div className="card-head">
            <h2>No record created</h2>
            <span className="tag">{humanize(passage.modality)}</span>
          </div>
          <blockquote className="quote">{passage.text}</blockquote>
          <p className="fineprint">{passage.reason}.</p>
        </article>
      ))}
    </div>
  );
}
