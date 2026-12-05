# EngiReq-AI: what was built, and what you need to do

This file lists, for every task in this session, **what was done** and **what you must do**. Nothing has been run on
your real data yet: no git command, no app start on `backend/data/`, no split, no training, no AI call.
All the commands below are run by you.

Your data today: 4 documents, all "Unassigned". `1.pdf` has 17 labels, all "requirement". The other two real files
are deep-learning lecture slides, and the fourth is the synthetic sample.

---

## Part A: do these first, once

### A1. Back up your current data folder (important)

The first app start updates the database (it only adds tables and columns, nothing is deleted). Keep a copy anyway:

```bash
cd ~/Desktop/PMI/backend
cp -R data data-backup-before-upgrade
```

### A2. Install the pinned packages

```bash
cd ~/Desktop/PMI/backend
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/pip install -r requirements-b2.txt        # only if you want B2 (PyTorch, about 300-700 MB; already installed in this .venv)

cd ~/Desktop/PMI/frontend
npm ci
```

### A3. Run all checks (they use a temporary folder, never your data)

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m pytest -q                       # expected: 250 passed, 3 xfailed
.venv/bin/ruff check . && .venv/bin/ruff format --check .

cd ~/Desktop/PMI/frontend
npm test                                             # expected: 9 passed
npm run build
```

If anything fails, stop and send me the output.

### A4. Start the app and look at it

```bash
cd ~/Desktop/PMI
./run.sh                                             # then open http://127.0.0.1:8000
```

On this first start the database is upgraded automatically. Your 17 labels become annotator A's labels, and the new
tables are added.

**Check by hand:** Documents page, a document's review screen (keys J/K/A/C/R/U/?), the Evaluation page, and
"Try a sentence". I have not opened these screens in a browser myself.

### A5. Commit the work (git was never run by me)

The change set is large: the formatter (ruff) reformatted almost every Python file, so most of the diff is
formatting only. Review it and commit it yourself. Make sure `backend/data/` and `backend/.env` are not committed;
`.gitignore` should already exclude them, so check.

---

## Part B: task by task

### Task 1: B1 baseline (TF-IDF + logistic regression)

**Done:**
- Detector in `backend/engireq/methods/b1_tfidf.py`. It fits on **train** and chooses regularization, n-gram set and
  threshold on **validation**. Test is never read.
- Record fields come from B0's slot extractor, so B1 uses the same schema and only detection differs.
- Saves the model, config, training snapshot and a manifest hash in `backend/data/models/b1/`.
- CPU command: `python -m engireq.b1 train | evaluate`.
- Stops and reports nothing when there are too few real labels.

**You must:**
1. First finish Parts C1 to C4 below (corpus, labels, split). B1 needs at least 2 train documents, at least 10
   labels of each class in train, and at least 3 of each class in validation.
2. Then run:
   ```bash
   cd ~/Desktop/PMI/backend
   .venv/bin/python -m engireq.b1 train
   .venv/bin/python -m engireq.b1 evaluate --split test
   ```
3. Retrain whenever train labels change. The Evaluation page warns you when they do.

### Task 2: evaluation module

**Done:**
- **Detection:** precision, recall, F1 and macro-F1, per document and per split.
- **Constraints:** exact match of operator, value, unit and condition. A reversed ≥/≤ counts as an error.
- **Source links:** source-link accuracy, by span IoU against the threshold set in `config.py`.
- **Unsupported output:** the unsupported-output rate.
- **Intervals:** 95% bootstrap intervals from 2,000 resamples of whole documents.
- **No placeholders:** with missing labels it shows "no labels yet", never a number.
- **Tests:** hand-computed fixtures in `tests/test_metrics.py`.

**You must:**
- Mark gold requirements (exact span plus fields) on requirement passages. Without them, constraint match and
  source-link accuracy stay "no gold yet". How to do it is in Part C3.
- Report numbers only from the **Held-out test** column. Validation numbers are optimistic, because validation chose
  the settings.

### Task 3: B1 to the full specification

This is covered in Task 1 above: the search space, the manifest, the CPU command and the too-few-labels stop.
Nothing extra to do.

### Task 4: B2 (DistilBERT)

**Done:**
- **Model:** a fine-tuned DistilBERT detector in `methods/b2_distilbert.py` and `methods/b2_train.py`.
- **Input:** the passage plus its section header and the previous and next passages.
- **Selection:** epochs and threshold are chosen on validation.
- **Reproducibility:** fixed seeds; the model revision, hyperparameters and library versions are logged.
- **Calibration:** reliability table, ECE and Brier score, reported separately.
- **Inference:** runs on CPU. The weights are **not downloaded** until you allow it.

**You must:**
1. Finish Parts C1 to C4 first. B2 has the same label minimums as B1.
2. The first training run downloads about 270 MB of weights. The flag is your approval:
   ```bash
   cd ~/Desktop/PMI/backend
   .venv/bin/python -m engireq.b2 train --allow-download     # later runs: without --allow-download
   .venv/bin/python -m engireq.b2 predict                    # scores non-train documents, on CPU
   .venv/bin/python -m engireq.b2 evaluate --split test
   ```
3. CPU training is fine for a few hundred passages. For more, use `--device cuda` on a GPU (Colab). That means
   copying `backend/` including `data/` there.

### Task 5: B3 (LLM extractor), B4 (hybrid) and ablations

**Done:**
- **Requests:** one passage per request, with strict schema-constrained JSON (or free text for the ablation).
  Deterministic decoding; empty slots allowed and never filled in.
- **Few-shot:** examples come only from the **train** split.
- **B4 and the validator:** B4 is the B2 (or B1) detector, then the LLM, then the validator. Records that fail are
  held for review, never repaired.
- **Ablations:** without validation, without exact-span checks, without the context window, and constrained versus
  free output.
- **Logging:** every call records model, prompt version, decoding settings, tokens, cost and time.
- **Restricted documents:** an "External use allowed" switch per document, **off by default**. The server refuses
  to send any text without it. No real API call has ever been made.

**You must:**
1. Put your key in `backend/.env` as `OPENROUTER_API_KEY=...` (or in the environment). Optionally choose the model
   with `ENGIREQ_LLM_MODEL=...`. Pick a model whose OpenRouter providers support **strict JSON schema** (structured
   outputs). Otherwise constrained runs fail with an error, by design.
2. Switch on "External use allowed" **only** for documents you may send to an external service. That includes the
   train documents the few-shot examples come from.
3. Few-shot needs, in **train** documents marked for external use, 3 passages labeled "requirement" whose B0 records
   you all accepted or corrected, plus 1 passage labeled "not a requirement".
4. Train B1 or B2 first; B4 needs a detector.
5. In a document's AI panel, run these. Each one is a paid network call that you start:
   - "B4 hybrid (for review)": the main run, which feeds the review screen;
   - "B3 constrained" and "B3 unconstrained": the output ablation;
   - "B4 without context": the context ablation.

   The validation ablations need no extra calls.
6. Compare the results on the Evaluation page, test split.

### Task 6: hardened B0 rules and validator

**Done:**
- **B0:** handles comparators written after the number ("5 V or less"), "max."/"min.", "1.000,5", m³/h and rpm, a
  unit shared between two bounds, and placeholders or "to be determined".
- **Validator:** rejects a missing operator or value, the wrong strictness (< versus ≤) and units that aren't
  canonical, and detects lower-above-upper conflicts and unresolved values itself.
- **Tests:** one test per case in `tests/test_hardening.py`. Three known B0 failures are reported as expected
  failures: "is not to exceed", "Operating temperature: -40 °C to 85 °C" and "Load (max): 150 N".

**You must:**
- Know that B0 now **abstains more often**, for example on bare quantities like "operates at 28 V". That's intended.
- Records already stored keep their old validation outcome on screen until edited or re-uploaded. Evaluation
  recomputes everything anyway.
- Decide whether the 3 known failures matter for your corpus. If yes, ask me to address them.

### Task 7: two-annotator gold and source-safe splitting

**Done:**
- **Separate annotators:** labels and gold requirements per annotator A and B, plus an adjudication slot.
  Disagreements are never resolved automatically.
- **Agreement:** Cohen's kappa, span agreement and field agreement on the Evaluation page.
- **Duplicates:** detected by SHA-256 and near-duplicate text (MinHash), and always kept in one split.
- **Split:** seeded, whole documents, about 70/15/15, saved as an **immutable manifest**. The split can't be set
  by hand.
- **Licence notes:** the split command refuses any document without a licence note. I did not choose files or
  download anything.

**You must:** follow Part C below.

### Task 8: software quality (review UI, ingestion, export/audit, deployment, tests)

**Done:**
- **Review UI:**
  - a highlighted span with a page jump;
  - filters and sorting;
  - a progress counter;
  - keyboard shortcuts with a visible hint;
  - original and edited values side by side;
  - undo;
  - better states and contrast.

  There's no bulk or automatic accept.
- **Ingestion:**
  - clear refusals for damaged, encrypted, non-PDF and too-large files;
  - "not processed (scanned)" pages;
  - per-page warnings for two columns, tables and footnotes;
  - upload progress;
  - SHA-256 and page count stored.
- **Exports:**
  - approved, corrected, rejected or all records, with tool version, reviewer and time;
  - records whose evidence check failed excluded unless requested, and then marked `FAILED`;
  - the change log viewable and exportable.
- **Backup and restore:** one ZIP of the whole workspace, restorable into an empty one.
- **Deployment:**
  - `/api/health`;
  - a "waking up" state;
  - a temporary-storage warning;
  - JSON logs that contain metadata only;
  - rate limits and sanitized inputs;
  - corrected privacy wording.
- **Quality net:**
  - golden-file tests that pin B0 and validator output;
  - integration and UI smoke tests;
  - ruff linting and formatting;
  - pinned versions;
  - a new README.

**You must:**
1. **Hosting on Render (free plan): storage is temporary.** Uploads, labels and reviews are lost on every deploy,
   restart and sleep. Either:
   - **download a backup** (Documents page, "Download backup") at the end of **every** session and restore it at
     the start of the next; or
   - pay for a plan with a persistent disk, mount it at `ENGIREQ_DATA_DIR`, and set `ENGIREQ_STORAGE=persistent`.
2. **Deploy:** push your commit; Render redeploys from `main`. In the Render dashboard, set `OPENROUTER_API_KEY`
   only if you want AI there. `render.yaml` now uses `/api/health`. The deployed app has **no login**, so upload only
   shareable documents.
3. **Local use:** back up `backend/data/` regularly (or use "Download backup").
4. **Re-capture the golden files only when you deliberately change the rules:**
   `.venv/bin/python -I tests/golden/capture.py`. Never re-capture just to make a failing test pass.

---

## Part C: the research workflow, in order

### C1. Choose the corpus and check licences (your decision)

- Use **engineering requirement documents**, such as specifications or standards you may use. The two
  deep-learning lecture PDFs probably don't belong in the corpus; delete them or keep them out of the split.
- For every document, find and read its licence or terms of use. Write one short note per document in a file,
  for example `~/Desktop/PMI/notes.json`:
  ```json
  {"doc_09cc0b663c": "Public domain, US government work (checked 2026-12-05)"}
  ```
  Get the document ids with `.venv/bin/python -m engireq.split list` (from `backend/`).
- You need enough documents for a meaningful 70/15/15 split. Three documents is not enough; aim for at least 10–20.

### C2. Upload

- Upload the PDFs on the Documents page. Check each document's warnings: scanned pages, two columns, tables,
  footnotes.
- Switch on "External use allowed" only where the licence allows sending text to an external AI provider.

### C3. Label (annotator A, then annotator B on a sample)

1. Open a document and go to "Label passages". Choose **Annotator A**, then mark each passage as requirement,
   not a requirement, or uncertain.
2. For each requirement passage, select it and add its **gold requirements**: the exact words, component,
   action or state, modality, and limits.
3. A second person does the same as **Annotator B** on a subset, at least 50–100 passages from several documents,
   for kappa.
4. In **Adjudicate** mode, resolve the passages marked "disputed".
5. Review B0's records on the review screen (accept, correct or reject). Accepted or corrected records are also
   the source of few-shot examples.

### C4. Split, once you have enough labeled documents

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m engireq.split check  --documents <id1> <id2> ... --licence-notes ../notes.json   # writes nothing
.venv/bin/python -m engireq.split create --documents <id1> <id2> ... --licence-notes ../notes.json  # writes and applies
```

- The manifest is saved in `backend/data/splits/` and can never be edited. Adding documents later creates a new
  version, and nothing already assigned moves.
- **Never tune anything by looking at test results.** Use train and validation for every decision.

### C5. Train and run the methods

Use B1 (Task 1), then B2 (Task 4), then B3/B4 (Task 5).

### C6. Evaluate and report

- On the Evaluation page or with `engireq.b1/b2 evaluate --split test`, report **only held-out test** numbers, with
  their intervals.
- Report annotation agreement (kappa) and calibration separately.
- The regression check ("38 of 38") is a behavior check, **not** an accuracy result.
- Export the reviewed records and the change log as JSON or CSV for your appendix.

---

## Part E: the demo for presentations (synthetic data)

**Done:**
- `backend/demo/build_demo.py` generates 24 synthetic specifications plus one near-duplicate, about 1,260 passages.
  Annotators A and B are filled in with disagreements, some adjudicated, and the generator then splits the corpus and
  trains B1.
- **Demo mode** (`ENGIREQ_DEMO=1`) allows synthetic data in splits and training. It runs only with its own folder,
  `backend/demo-data/`, and refuses to start on your real `backend/data/`.
- Every page shows a DEMO banner. Exports, the split manifest and model configs are tagged as demo.
- `./run-demo.sh` starts it on **http://127.0.0.1:8001**. `./run-demo.sh --rebuild` resets it.
- `PRESENTATION.md` is a step-by-step demo script: what to click and what to say.
- I already built the demo once and checked that the server starts. Records are left **unreviewed**, so you show
  the review live.

**You must:**
1. Run `./run.sh` once (installation), then `./run-demo.sh`, and rehearse with `PRESENTATION.md`.
2. Label every slide that shows demo numbers "synthetic demo data". B1 looks almost perfect on the demo because train
   and test share templates. Say so: it explains why the real study needs real documents.
3. Optional: B2 in the demo (270 MB download, your approval) and AI runs (your key, costs money), as described in
   `PRESENTATION.md`.

---

## Part D: limits you should mention in the thesis or report

- Text-native PDFs only. No OCR; scanned pages are not processed. Tables and multi-column layouts are read as
  running text.
- B0 misses some phrasings (the 3 known failures above).
- Passing the checks means "consistent with the source text", not "correct engineering". A qualified engineer
  decides.
- On free hosting, data is temporary; use backups.
- Rate limits and upload progress are kept in memory and reset when the server restarts.
