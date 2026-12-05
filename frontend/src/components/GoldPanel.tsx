import { Pencil, Plus, Tags, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { operatorSymbol, unitSymbol } from "../format";
import type { AnnotatorRole, GoldRequirement, Meta, Operator, Passage } from "../types";
import { EmptyState } from "./Shared";

const OPERATORS: Operator[] = ["<=", "<", ">=", ">", "="];
const MODALITIES = ["mandatory", "recommended", "permitted", "informational"];
const ROLE_NAME: Record<AnnotatorRole, string> = { A: "annotator A", B: "annotator B", adjudicated: "the adjudicator" };

interface Row {
  parameter: string;
  operator: Operator;
  value: string;
  unit: string;
  condition: string;
}

const emptyRow = (): Row => ({ parameter: "", operator: "<=", value: "", unit: "", condition: "" });

/** Gold annotation of one passage by one annotator role: each atomic requirement's exact words, fields and limits. */
export default function GoldPanel({ passage, meta, gold, reviewer, role, onChange }: {
  passage: Passage;
  meta: Meta | null;
  gold: GoldRequirement[];
  reviewer: string;
  role: AnnotatorRole;
  onChange: (next: GoldRequirement[]) => void;
}) {
  const { notify } = useApp();
  const [editingId, setEditingId] = useState<number | "new" | null>(null);
  const [quote, setQuote] = useState("");
  const [component, setComponent] = useState("");
  const [action, setAction] = useState("");
  const [modality, setModality] = useState("mandatory");
  const [rows, setRows] = useState<Row[]>([]);
  const [saving, setSaving] = useState(false);
  const mine = gold.filter((g) => g.span_id === passage.span_id && g.role === role);
  const ownLabel = passage.annotations?.[role]?.label;

  useEffect(() => setEditingId(null), [passage.span_id, role]);

  if (ownLabel !== "requirement") {
    return (
      <EmptyState icon={<Tags size={22} />} title={`Gold requirements · ${ROLE_NAME[role]}`}>
        <p>Label this passage as a requirement as {ROLE_NAME[role]} first. Then mark each requirement it contains, with its exact words, fields and numeric limits. Each annotator's marks are stored separately.</p>
      </EmptyState>
    );
  }

  const open = (item: GoldRequirement | null) => {
    setEditingId(item ? item.id : "new");
    setQuote(item ? item.quoted_text : passage.text);
    setComponent(item?.component ?? "");
    setAction(item?.action_or_state ?? "");
    setModality(item?.modality ?? "mandatory");
    setRows(item ? item.constraints.map((c) => ({ parameter: c.parameter ?? "", operator: c.operator, value: String(c.value), unit: c.unit ?? "", condition: c.condition ?? "" })) : []);
  };

  const update = (index: number, patch: Partial<Row>) => setRows((all) => all.map((row, i) => (i === index ? { ...row, ...patch } : row)));

  const save = async () => {
    if (rows.some((row) => row.value.trim() === "" || Number.isNaN(Number(row.value)))) {
      notify("Every constraint needs a numeric value.", "error");
      return;
    }
    const body = {
      quote, annotator: reviewer, role, modality,
      component: component.trim() || null,
      action_or_state: action.trim() || null,
      constraints: rows.map((row) => ({ parameter: row.parameter.trim() || null, operator: row.operator, value: Number(row.value), unit: row.unit || null, condition: row.condition.trim() || null })),
    };
    setSaving(true);
    try {
      if (editingId === "new") {
        onChange([...gold, await api.addGold(passage.span_id, body)]);
      } else if (editingId !== null) {
        const updated = await api.editGold(editingId, body);
        onChange(gold.map((g) => (g.id === updated.id ? updated : g)));
      }
      setEditingId(null);
    } catch (error) {
      notify((error as Error).message, "error");
    } finally {
      setSaving(false);
    }
  };

  const remove = async (item: GoldRequirement) => {
    try {
      await api.deleteGold(item.id);
      onChange(gold.filter((g) => g.id !== item.id));
    } catch (error) {
      notify((error as Error).message, "error");
    }
  };

  return (
    <div className="gold-panel">
      <div className="block-title"><span>Gold requirements · {ROLE_NAME[role]}</span></div>
      <p className="gold-passage">{passage.text}</p>

      {mine.length === 0 && editingId === null && <p className="muted">None marked yet. A passage with two obligations gets two gold requirements.</p>}
      <ul className="gold-list">
        {mine.map((item) => (
          <li key={item.id}>
            <p>{item.quoted_text}</p>
            <div className="gold-foot">
              <span>
                <small className="muted">{[item.component, item.action_or_state, item.modality].filter(Boolean).join(" · ")} </small>
                {item.constraints.length === 0 ? "No numeric limit" : item.constraints.map((c, i) => (
                  <code key={i}>{c.parameter ? `${c.parameter} ` : ""}{operatorSymbol(c.operator)} {c.value}{c.unit ? ` ${unitSymbol(c.unit)}` : ""}{c.condition ? ` · ${c.condition}` : ""}</code>
                ))}
              </span>
              <span>
                <button className="icon-btn" aria-label="Edit gold requirement" onClick={() => open(item)}><Pencil size={14} /></button>
                <button className="icon-btn" aria-label="Delete gold requirement" onClick={() => void remove(item)}><Trash2 size={14} /></button>
              </span>
            </div>
          </li>
        ))}
      </ul>

      {editingId === null ? (
        <button className="btn" onClick={() => open(null)}><Plus size={14} /> Add gold requirement</button>
      ) : (
        <form
          className="edit"
          onSubmit={(event) => {
            event.preventDefault();
            void save();
          }}
        >
          <label>Exact words of this one requirement (the source span)
            <textarea rows={3} value={quote} onChange={(e) => setQuote(e.target.value)} />
          </label>
          <label>Component<input value={component} onChange={(e) => setComponent(e.target.value)} placeholder="As worded in the source, or empty" /></label>
          <label>Action or state<input value={action} onChange={(e) => setAction(e.target.value)} placeholder="As worded in the source, or empty" /></label>
          <label>Modality
            <select value={modality} onChange={(e) => setModality(e.target.value)}>
              {MODALITIES.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </label>
          <div className="edit-constraints">
            <div className="block-title"><span>Numeric constraints</span></div>
            {rows.map((row, index) => (
              <fieldset key={index}>
                <div className="edit-row">
                  <label>Operator
                    <select value={row.operator} onChange={(e) => update(index, { operator: e.target.value as Operator })}>
                      {OPERATORS.map((op) => <option key={op} value={op}>{op}</option>)}
                    </select>
                  </label>
                  <label>Value
                    <input type="number" step="any" required value={row.value} onChange={(e) => update(index, { value: e.target.value })} />
                  </label>
                  <label>Unit
                    <select value={row.unit} onChange={(e) => update(index, { unit: e.target.value })}>
                      <option value="">None</option>
                      {(meta?.units ?? []).map((unit) => <option key={unit} value={unit}>{unitSymbol(unit)}</option>)}
                    </select>
                  </label>
                  <button type="button" className="icon-btn" aria-label={`Remove constraint ${index + 1}`} onClick={() => setRows((all) => all.filter((_, i) => i !== index))}>
                    <Trash2 size={15} />
                  </button>
                </div>
                <label>Parameter<input value={row.parameter} onChange={(e) => update(index, { parameter: e.target.value })} placeholder="For example temperature, or empty" /></label>
                <label>Condition (as worded in the source, or empty)
                  <input value={row.condition} onChange={(e) => update(index, { condition: e.target.value })} />
                </label>
              </fieldset>
            ))}
            <button type="button" className="btn btn-quiet" onClick={() => setRows((all) => [...all, emptyRow()])}>
              <Plus size={14} /> Add constraint
            </button>
          </div>
          <p className="fineprint">Copy the words exactly from the passage. Write what the source states, not what any method extracted. Leave a field empty when the source does not state it.</p>
          <div className="action-row">
            <button type="button" className="btn" onClick={() => setEditingId(null)}>Cancel</button>
            <button type="submit" className="btn btn-primary" disabled={saving}>{saving ? "Saving…" : "Save gold"}</button>
          </div>
        </form>
      )}
    </div>
  );
}
