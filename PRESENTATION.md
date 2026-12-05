# Presenting EngiReq-AI with the demo workspace

A step-by-step demo of about 15–20 minutes. All data in the demo is **synthetic**: 24 generated specifications plus
one near-duplicate. It lives in `backend/demo-data/` and never touches your real `backend/data/`. Every page shows a
**DEMO** banner.

> **Say this once, early:** "These documents and labels are generated from templates. The numbers show that the
> pipeline and the evaluation work; they are not research results. Real results come from the held-out test split
> of a real, licensed corpus."

---

## Before the presentation (once, about 5 minutes)

```bash
cd ~/Desktop/PMI
./run.sh            # only the first time, to install everything; stop it with Ctrl+C
./run-demo.sh       # builds the demo workspace if needed and starts it
```

Open **http://127.0.0.1:8001** (the demo port; your real app uses 8000).

- `./run-demo.sh --rebuild` deletes and regenerates the demo, which is identical every time (fixed seed). Use it to
  reset after a rehearsal, because your review clicks are saved.
- **Optional B2 (DistilBERT), with your approval of a 270 MB download:**
  `ENGIREQ_DATA_DIR=$PWD/backend/demo-data ENGIREQ_DEMO=1 backend/.venv/bin/python -m engireq.b2 train --allow-download`,
  then the same command with `predict`, run from the repository root.
- **Optional AI (B3/B4):** needs `OPENROUTER_API_KEY`, and every run costs money. Without it, skip the AI step.
- Rehearse once, end to end. Have a browser zoom of about 110% ready for a projector.

---

## The demo, step by step

### 1. The problem (Documents page, 1 minute)
- Show the document list: 25 specifications, each with its page count, SHA-256 and review progress.
- **Point out:** "Every upload records its SHA-256 and page count. Scanned pages are reported, never guessed: see the
  'not processed (scanned)' tag on some documents. Pages with tables or two columns are flagged."
- Show the upload box: the privacy sentence says exactly where text is processed.

### 2. Extraction tied to the source (review screen, 4 minutes)
- Open a specification, for example `DEMO-BAT-100.pdf`.
- Click a record: the **exact source span** lights up on the page, and other highlights dim.
- Show the record's structure: component, action or state, constraints (operator, value, unit), condition, flags.
- Show the **deterministic checks**: the quote matches the source at its offsets, values and units appear in the
  quoted words, and the operator direction fits the wording.
- Find an **abstained** record (filter "Attention", or sort "Failed checks first"), for example a "TBD" value or a
  vague requirement. Explain: "When a check fails, the record is held for an expert, never repaired."

### 3. Human review (review screen, 3 minutes)
- Use the keyboard: `J`/`K` to move, `A` accept, `C` correct, `R` reject, `U` undo, `?` help.
- **Correct** a field: the original output stays next to the new value, and nothing is overwritten.
- Press `U`: the undo is a new entry in the change log. Open "Change log" on the record.
- **Say:** "There is no 'accept all'. Every record needs a person."
- Use the filters (status, type, flag) and watch the progress counter.

### 4. Gold labels and agreement (Label passages tab, 2 minutes)
- Switch to "Label passages" and show **Annotator A**, **Annotator B** and **Adjudicate** modes. Each passage shows
  both labels and how the final label was decided (agreed, disputed, adjudicated).
- Select a requirement passage: its **gold requirements** have exact spans and fields.
- Find a "disputed" passage: "Disagreements are never resolved automatically."

### 5. Source-safe split (Evaluation page, Document split section, 1 minute)
- Show the manifest: seeded, whole documents, about 70/15/15, and the near-duplicate (`…-revB.pdf`) kept in the
  same partition as its original. "The manifest can't be edited, and the test split is never used for any decision."

### 6. Evaluation (Evaluation page, 4 minutes)
- **Annotation agreement:** Cohen's kappa with its interval, and span and field agreement.
- **Rules B0 by split:** show the Held-out test column: detection F1, constraint exact match, source-link accuracy,
  unsupported-output rate, all with 95% intervals from resampling whole documents.
- **Rules vs learned detectors:** B0 against B1 on **identical passages** of the test split.
  - **Talking point (honest and strong):** "B1 looks almost perfect here because the demo text comes from
    templates, so train and test share them. This is exactly why the real study uses real documents and a
    document-level split."
  - Open **Calibration of predicted probabilities**: the reliability table shows how well B1's probabilities match
    reality. This is separate from accuracy.
- **Rule regression check:** "38 of 38 is a behavior check written alongside the rules, not an accuracy claim."

### 7. Export and audit (1 minute)
- Review screen, **Export** menu: approved, corrected, rejected or all records, as JSONL or CSV. "Records whose
  evidence check failed are left out unless you ask, and then they are marked FAILED. Every export carries the tool
  version and, here, a DEMO data label."
- Documents page, **Download backup**: "One file holds every document, label, decision and the full change log."

### 8. Optional: AI extraction (only with a key, 2 minutes)
- **Before the talk:** in a **train** document (see its Split label), accept or correct the records of at least
  3 requirement passages. The AI's few-shot examples come only from reviewer-approved train records, and the demo
  leaves every record unreviewed on purpose.
- In a document's AI panel: "External use allowed" is set for the synthetic documents. Run "B4 hybrid (for review)"
  on a few pages. Explain that offsets and quotes are kept exactly as the model returned them, and failing records
  are held, never repaired.

### 9. Close: limits (1 minute)
- Text-native PDFs only: no OCR, and tables and columns are read as running text.
- B0 misses some phrasings. Show one: filter for passages with "is not to exceed" or "Operating …: … to …".
- Passing the checks means "consistent with the source", not "correct engineering": an engineer decides.

---

## If something goes wrong

- **Port in use:** stop the other server, or change `8001` in `run-demo.sh`.
- **Banner "waking up":** only on a hosted server after sleep. Locally it shouldn't appear.
- **Demo state messed up after a rehearsal:** `./run-demo.sh --rebuild`.
- **Need numbers for slides:** take screenshots of the Evaluation page or run
  `ENGIREQ_DATA_DIR=$PWD/backend/demo-data ENGIREQ_DEMO=1 backend/.venv/bin/python -m engireq.b1 evaluate --split test`
  from the repository root. Label every slide "synthetic demo data".
