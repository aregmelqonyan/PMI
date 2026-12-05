# EngiReq-AI interim pilot

Turns text-native engineering PDFs into structured requirement records. Each record is tied to the exact
characters it came from, checked by deterministic rules, and routed to a human reviewer.

Research prototype. Passing the checks means a record is consistent with its source text, not that it is correct
engineering. A qualified engineer remains the authority.

## Setup and run

Needs Python 3.11+ and Node 18+ (with npm). From the repository root:

    ./run.sh

Then open http://127.0.0.1:8000. The first run creates `backend/.venv`, installs `backend/requirements.txt` and the
frontend packages, builds the frontend and starts one server for the UI and the API on 127.0.0.1 only.

**The same steps by hand:**

    python3 -m venv backend/.venv
    backend/.venv/bin/pip install -r backend/requirements.txt
    (cd frontend && npm ci && npm run build)
    cd backend && .venv/bin/python -m uvicorn engireq.api:app --host 127.0.0.1 --port 8000 --no-access-log

**Offline, CPU only.** After the installation above, nothing needs the network: parsing, B0, the validator, review,
exports, B1 and evaluation run locally on the CPU. Keep the AI methods off by leaving `OPENROUTER_API_KEY` unset
(they are disabled without it), and never pass `--allow-download` to B2. For a fully offline machine, install from
a prepared wheel folder instead (`pip install --no-index --find-links <folder> -r backend/requirements.txt`).

**Frontend development:** run the server as above (`--reload` is fine) and `npm run dev` in `frontend/`
(http://127.0.0.1:5173, API calls are proxied to port 8000).

## Demo workspace (synthetic, for presentations)

    ./run-demo.sh              # http://127.0.0.1:8001; builds backend/demo-data/ on first use
    ./run-demo.sh --rebuild    # regenerate it (seeded, identical every time)

`backend/demo/build_demo.py` generates 24 synthetic specifications plus a near-duplicate, gold labels from two
simulated annotators with adjudication, a split manifest and a trained B1. Demo mode (`ENGIREQ_DEMO=1`) is the only
mode in which synthetic documents may be split or used for training. It refuses to run on `backend/data/`, and
every page, export, manifest and model config is labelled as demo data. See `PRESENTATION.md` for a demo script.
These numbers show the software working; they are not research results.

## Tests and checks

    cd backend && .venv/bin/python -m pytest -q          # unit, integration, characterization (golden) tests
    cd backend && .venv/bin/ruff check . && .venv/bin/ruff format --check .   # needs requirements-dev.txt
    cd frontend && npm test                               # smoke tests of every page (vitest, jsdom)
    cd frontend && npm run build                          # type check and production build

- **Golden files** (`backend/tests/golden/`) pin the exact output of B0 and the validator on the synthetic sample,
  the regression sentences and the hardening cases. `test_golden.py` fails on any change. Re-capture only after a
  deliberate, reviewed change (`.venv/bin/python -I tests/golden/capture.py`).
- The regression sentences were written alongside the rules. They guard behaviour and are not an accuracy result.
- UI fixtures for the frontend tests are generated from the real API with `backend/tests/ui_fixtures.py`.

## Architecture

    frontend/ (React + TypeScript, built by Vite)  ──HTTP /api──>  backend/engireq/api.py (FastAPI, one process)
                                                                     │
      parse.py      PDF → blocks with character coordinates, per-page reports (PyMuPDF; no OCR)
      baseline.py   B0 rules: passages, detection, record fields            ┐ same record schema (schema.py)
      methods/      B1 TF-IDF, B2 DistilBERT detectors (B0 fills fields)    │ checked by validate.py
      llm.py        B3 LLM extractor and B4 hybrid (optional, OpenRouter)   ┘
      validate.py   deterministic checks: schema, exact span, values, units, operator direction
      store.py      SQLite (backend/data/engireq.sqlite3) + PDFs in backend/data/pdfs/
      evaluate.py, metrics.py   metrics from stored labels only; annotation.py, splitting.py for gold and splits
      jobs.py, backup.py, guard.py, logs.py   background ingestion, backup/restore, limits, structured logs

Every record keeps its original output next to the reviewed value, and every review action is appended to a change
log (`audit` table): old value, new value, statuses, reviewer and time. Nothing in the log is overwritten; an undo is
a new entry.

## Configuration

Only environment variables, referenced by name (locally a `backend/.env` file is read; git ignores it):

| Variable | Default | Purpose |
|---|---|---|
| `ENGIREQ_DATA_DIR` | `backend/data` | Database, PDFs, split manifests, models |
| `ENGIREQ_STORAGE` | `persistent` (`ephemeral` on Render) | Shows a warning and the backup reminder when storage is temporary |
| `ENGIREQ_MAX_UPLOAD_MB` / `ENGIREQ_MAX_RESTORE_MB` | 60 / 500 | Upload size limits |
| `ENGIREQ_UPLOADS_PER_MINUTE` / `ENGIREQ_AI_RUNS_PER_MINUTE` / `ENGIREQ_REQUESTS_PER_MINUTE` | 10 / 5 / 600 | Rate limits per client |
| `ENGIREQ_TRUST_PROXY` | `false` | Use the first `X-Forwarded-For` address behind a proxy |
| `ENGIREQ_LOG_LEVEL` | `INFO` | Structured JSON logs on stderr |
| `ENGIREQ_DEMO` | unset | Demo mode for the synthetic demo workspace only (see above) |
| `OPENROUTER_API_KEY`, `ENGIREQ_LLM_MODEL` | unset | Enable the AI methods (B3/B4) |
| `ENGIREQ_SPAN_IOU_THRESHOLD`, `ENGIREQ_SPLIT_SEED`, `ENGIREQ_MIN_*` | see `config.py` | Evaluation settings |

Logs contain metadata only (event, ids, counts, sizes, status, duration). Document text, quotes, file contents,
file names, reviewer names, client addresses and secrets are never logged.

## Workflow

1. **Documents**: upload a PDF (progress is shown while pages are read), or load the synthetic sample. Damaged,
   password-protected, non-PDF and oversized files are refused with a message; scanned pages and layout risks
   (two columns, tables, footnotes) are reported per page. Every upload records its SHA-256 and page count.
2. **Records**: review each requirement beside the page, with its exact source span highlighted. Filter by status,
   type and quality flag; sort; follow the progress counter. Keys: `J`/`K` next/previous, `A` accept, `C` (or `E`)
   correct, `R` reject, `U` undo the last action, `?` help. Every record needs a person's decision: there is no bulk
   or automatic accept. A correction shows the original output next to the new value, and the original is kept.
3. **Label passages** as annotator A or annotator B (switch in the passage list): requirement, not a requirement, or
   uncertain. Each annotator's labels are stored separately. For a passage you labeled as a requirement, select it to
   mark its **gold requirements**: the exact source words of each atomic requirement, its component, action or
   state, modality, and numeric limits (parameter, operator, value, unit, condition).
   The final gold is the adjudicated answer if there is one, else the shared answer when A and B agree exactly,
   else the single annotation. When A and B disagree, the passage has no gold until someone adjudicates it
   (the "Adjudicate" mode). **Evaluation** reports Cohen's kappa for the labels and span and field agreement.
4. **Split** whole documents into train, validation and test (about 70/15/15) with the split command below.
   Duplicates are found first and kept together; the result is an immutable manifest. Splits cannot be set by hand.
5. **Evaluation**: by split (train, validation, held-out test, unassigned), with 95% intervals from 2,000 resamples of
   whole documents: detection precision, recall, F1 and macro-F1; constraint exact match (operator, value, unit and
   condition must all agree, so a reversed ≥/≤ is an error); source-link accuracy (span IoU at or above
   `ENGIREQ_SPAN_IOU_THRESHOLD`, default 0.5); and the unsupported-output rate. Metrics without gold data show
   "no labels yet" or "no gold yet", never a number.
6. **Export**: approved, corrected, rejected or all records as JSONL or CSV, with document id, source SHA-256, page,
   offsets, quoted text, fields, review status, reviewer, time and tool version. Records whose evidence check failed
   are left out unless you ask for them, and then they are marked `FAILED` in `evidence_check`. The change log is
   viewable per record and exportable per document or for the whole workspace.
7. **Backup**: on the Documents page, download one ZIP with every document, label, review and the change log;
   restore it into an empty workspace to continue a previous session without losing history.

## Implemented from the proposal

| Item | Status |
|---|---|
| PDF parsing with page, block and character coordinates | Done |
| B0 rule baseline with the shared record schema | Done |
| Schema, exact-span, value, unit and polarity checks | Done |
| Abstention, human review with undo, change log, JSONL and CSV export, backup/restore | Done |
| Measured metrics from human labels, with held-out split | Done, needs your labels |
| DOCX, OCR, table-aware parsing | Not built |
| B3 constrained-output LLM extractor, B4 hybrid, validator ablations | Done, via OpenRouter; needs your labels and approval to call |
| B1 TF-IDF + logistic regression detector, compared with B0 on the same passages | Done, needs your labels |
| B2 DistilBERT detector with calibration report | Done, needs your labels (weights downloaded on request) |

## Splitting

From `backend/`. The command never downloads anything and never chooses documents for you:

    .venv/bin/python -m engireq.split list
    .venv/bin/python -m engireq.split check  --documents ID [ID ...] --licence-notes notes.json
    .venv/bin/python -m engireq.split create --documents ID [ID ...] --licence-notes notes.json

`notes.json` maps each document id (or filename) to the licence note you checked, for example
`{"doc_09cc0b663c": "Public domain, US government work"}`. A document without a note is refused, and synthetic
documents never enter a split.

- **Duplicates** are detected before splitting: identical files (SHA-256), identical normalized text (SHA-256), and
  near-duplicate text (MinHash, 128 permutations over word 5-grams, estimated Jaccard of at least 0.8). Duplicates
  always go to the same partition.
- **Assignment** is seeded (`ENGIREQ_SPLIT_SEED`) and by whole documents, never by sentence.
- **Manifest:** `check` shows the result and writes nothing. `create` writes `backend/data/splits/split-v001-<hash>.json`
  read-only, never overwriting a manifest, and applies it. A later manifest only adds documents: nothing already
  assigned moves, and a new duplicate of an assigned document joins its partition.
- **Test is never used for decisions:** B1 and B2 fit on train and choose settings on validation; AI few-shot
  examples come from train; any model touching a test document is refused or left out with a warning.

## AI extraction: B3 and B4

The AI methods need an OpenRouter key in the environment variable `OPENROUTER_API_KEY` (locally in `backend/.env`,
which git ignores). The model is set with `ENGIREQ_LLM_MODEL`.

- **B3** sends one passage per request and gets back JSON in the shared record schema, including the quote and its
  character offsets in the passage. Every slot may be null; the prompt forbids filling a missing value. Decoding is
  deterministic where the provider supports it (temperature 0, fixed seed). With constrained output, the provider
  must enforce a strict JSON schema (OpenRouter `require_parameters`), so a model without that support fails
  visibly instead of running unconstrained.
- **B4** lets the B2 detector (or B1 if B2 is unavailable) choose the passages, with the same no-leakage rules, and
  checks every record with the deterministic validator. Records that fail are held for expert review, never
  repaired: offsets, quotes, units and operators stay exactly as the model returned them.
- **Few-shot examples** (3 requirements, 1 non-requirement, fixed seed) come only from reviewer-approved records in
  real train documents marked for external use. They are left out of evaluation.
- **Ablations:** B4 without validation and B4 without the exact-span check re-check the stored B4 answers, at no
  extra cost. B4 without context and B3 with or without constrained output are separate runs, chosen in the
  document's AI panel.
- **Logging:** every call records the model, prompt template version, decoding settings, few-shot ids, tokens,
  cost, time and the raw answer. The API key is never stored.
- **Restricted documents:** each document has an "External use allowed" switch, off by default. The server refuses
  to send any text from a document without it, and few-shot examples only come from documents with it.

**Evaluation** compares B0, B3, B4 and the ablations on identical passages per split.

## B1 TF-IDF detector

B1 is TF-IDF features with class-weighted logistic regression. It only detects requirements: its record fields come
from B0's fixed slot extractor, so it returns the same schema and only detection differs. CPU only. From `backend/`:

    .venv/bin/python -m engireq.b1 train
    .venv/bin/python -m engireq.b1 evaluate [--split train|validation|test|unassigned|all] [--json results.json]

- **Training data:** real (non-synthetic) **train** labels only. Held-out test documents are never read.
- **Validation:** the validation split. Regularization, n-gram features (word 1-1, word 1-2, word 1-2 plus
  character 3-5) and the decision threshold are chosen together by the highest validation F1.
- **Too few labels:** both commands stop and report nothing below 2 train documents, 10 train labels per class or
  3 validation labels per class (`ENGIREQ_MIN_TRAIN_DOCUMENTS`, `ENGIREQ_MIN_LABELS_PER_CLASS`,
  `ENGIREQ_MIN_VALIDATION_LABELS_PER_CLASS`). The same rule hides learned results per split.
- **Reproducibility:** `backend/data/models/b1/` holds `model.joblib`, `config.json` (search space, chosen settings,
  versions, data fingerprint), `oof.json` (training labels and validation scores) and `manifest.json` (file hashes
  and a manifest hash). Loading refuses
  files that do not match the manifest.
- **Evaluation:** B0 and B1 on identical passages per split. Train documents are not scored (the model saw them);
  validation scores are optimistic because they chose the settings. A test document used to fit or tune B1 is left
  out with a warning. Retrain after changing labels. Only the held-out test numbers are evidence.

## B2 DistilBERT detector

B2 fine-tunes `distilbert-base-uncased` as a binary requirement detector. Its input is the passage plus a context
window (section header, previous and next passage); the context is truncated first, never the passage. Like B1 it
only detects; record fields come from B0's slot extractor. Optional dependencies, then from `backend/`:

    .venv/bin/python -m pip install -r requirements-b2.txt
    .venv/bin/python -m engireq.b2 train [--device cpu|cuda|auto] [--allow-download]
    .venv/bin/python -m engireq.b2 predict
    .venv/bin/python -m engireq.b2 evaluate [--split train|validation|test|unassigned|all] [--json results.json]

- **Weights:** read from `backend/data/hf_cache/`. They are downloaded (about 270 MB) only when you pass
  `--allow-download`. The exact model revision (commit hash) is logged.
- **Same split rules as B1:** fine-tuning on real train labels, the same minimum label counts. The number of epochs
  (1-4) and the threshold are chosen on the validation split, scored after every epoch; the weights after the chosen
  epoch are kept. Seeds are fixed and deterministic algorithms are on; hyperparameters, seed, revision and library versions
  go to `config.json`, with file hashes in `manifest.json`.
- **CPU inference:** `predict` scores documents B2 was not trained on and stores the scores with the model's
  manifest hash and an input hash, so stale scores are never used. Training on CPU works for a few hundred
  passages; `--device cuda` uses a GPU (for example on Colab, with a copy of `backend/` including `data/`).
- **Calibration** (reliability table, ECE with 10 equal-width bins, Brier score, document-bootstrap intervals) is
  reported separately for B1 and B2. No recalibration is applied.
- The app and its evaluation page do not need PyTorch: they read B2's saved files only.

## Data rights

Publicly readable documents are not automatically redistributable. Keep `backend/data/` out of any public repository.
PyMuPDF is AGPL or commercially licensed, so review its terms before distributing this software.

## Deploy on Render

Create a Blueprint from this repository. Render reads `render.yaml` and builds the `Dockerfile`. The health check is
`/api/health`. Render asks for `OPENROUTER_API_KEY` during setup; without it the app works, but AI extraction is
disabled.

- **Storage is temporary on the free plan.** There is no persistent disk: uploads, labels, review decisions and the
  change log are lost on every deploy, restart and sleep (after about 15 idle minutes). The app says so in a banner.
  Download a backup at the end of every session and restore it at the start of the next, or use a paid plan with a
  persistent disk mounted at `ENGIREQ_DATA_DIR` and set `ENGIREQ_STORAGE=persistent`.
- **Cold starts:** a sleeping service takes up to a minute to wake. The UI retries read requests and shows a
  "waking up" message; actions such as decisions are never sent twice.
- **No login:** anyone with the URL can see and delete documents. Upload only documents you may share.
- **Where processing happens:** on the server you are connected to (Render's, when deployed). Passage text leaves
  that server only for AI runs, and only from documents marked "External use allowed".

## Known limitations

- Text-native PDFs only: scanned pages are reported as "not processed (scanned)"; OCR is never run. DOCX is not read.
- Tables, two-column layouts and footnotes are read as running text. They are reported per page, not handled.
- A repaired (damaged) PDF is processed with a warning; some content may be missing.
- B0 misses obligations without a modal verb (for example "is not to exceed") and implicit limits without a leading
  Maximum/Minimum keyword; these are tracked as expected failures in `tests/test_hardening.py`.
- Background upload progress is kept in memory: after a restart an in-flight upload must be repeated.
- Rate limits are in memory per process; they reset on restart and do not coordinate across several instances.
- Backups do not contain trained models (retrain them from the restored labels) and restore only into an empty
  workspace.
- Passing the deterministic checks means a record matches its source text, not that it is correct engineering.
