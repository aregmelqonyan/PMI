# Runbook: Part B with the demo (mock) data, then deployment

You do every task from Part B of `NEXT_STEPS.md` first on the **synthetic demo workspace**, to see that everything
works, and then deploy.

- **Demo data:** lives in `backend/demo-data/` and runs at **http://127.0.0.1:8001**.
- **Real data:** `backend/data/` is never touched by any step here.
- **Already done by you:** Part A1 (backup) and A4 (first start), so the database upgrade is done.
- **Already done by me:** the demo workspace is built: 25 documents, about 1,260 passages, labels from annotators
  A and B, a split of 17 train, 4 validation and 4 test documents, and a trained B1.

Tick each box as you go. If something does not behave as written under **Expect**, stop and send me the output.

---

## 0. Prepare (every time you open a new terminal)

### 0.1 Run all checks once

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m pytest -q                 # Expect: 250 passed, 3 xfailed
.venv/bin/ruff check . && .venv/bin/ruff format --check .
cd ~/Desktop/PMI/frontend
npm test                                       # Expect: 9 passed
npm run build                                  # Expect: "built in …"
```
- [ ] All green.

### 0.2 Start the demo (terminal 1, keep it open)

```bash
cd ~/Desktop/PMI
./run-demo.sh
```
- [ ] **Expect:** "EngiReq-AI DEMO is running at http://127.0.0.1:8001".
- [ ] Open http://127.0.0.1:8001. **Expect:** a purple **DEMO** banner on every page.

### 0.3 Command-line settings for the demo (terminal 2)

Every command-line step below runs in terminal 2, after these two lines:

```bash
cd ~/Desktop/PMI
export ENGIREQ_DATA_DIR="$PWD/backend/demo-data" ENGIREQ_DEMO=1
```
- [ ] Check: `curl -s http://127.0.0.1:8001/api/health`.
  **Expect:** `"status":"ok"` and `"demo":true`.

> Never run `export ENGIREQ_DEMO=1` together with the real data folder: the app refuses that on purpose.
> Close terminal 2 (or run `unset ENGIREQ_DATA_DIR ENGIREQ_DEMO`) before working on your real data again.

---

## Task 1 and 3: B1 (TF-IDF + logistic regression)

### 1.1 Train (CPU, a few seconds)

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m engireq.b1 train
```
- [ ] **Expect:** "trained on … passages from 17 train documents", the chosen features, C and threshold, the
  validation scores, and a manifest hash.

### 1.2 Evaluate on the held-out test split

```bash
.venv/bin/python -m engireq.b1 evaluate --split test
```
- [ ] **Expect:**
  - the DEMO label first;
  - "Held-out test: … passages in 4 documents, identical for every method";
  - a table comparing B0 and B1, with 95% intervals;
  - a calibration block for B1.

### 1.3 See the stop on too few labels

```bash
.venv/bin/python -m engireq.b1 evaluate --split train
```
- [ ] **Expect:** "Not reported" for train. Train documents are never scored by a model trained on them.

### 1.4 Check the saved files

```bash
ls ~/Desktop/PMI/backend/demo-data/models/b1/
```
- [ ] **Expect:** `model.joblib config.json oof.json manifest.json`. `config.json` contains `"demo": true`.

---

## Task 2: evaluation module

In the browser at http://127.0.0.1:8001/evaluation:

- [ ] **Partition chips** (All, Train, Validation, Held-out test, Unassigned): switching them changes the detection
  section.
- [ ] **Rules B0 by split:** every metric shows a value with a "95% CI", or text such as "no labels yet". Never a
  placeholder number.
- [ ] **Constraint exact match F1** and **Source-link accuracy (IoU ≥ 0.5)** have values. The demo has gold
  requirements.
- [ ] **Run check** (rule regression check): **Expect** "38 of 38 cases behave as expected". This is a behavior
  check, not accuracy.

Optional, the metric tests computed by hand:
```bash
cd ~/Desktop/PMI/backend && .venv/bin/python -m pytest -q tests/test_metrics.py   # Expect: all passed
```

---

## Task 4: B2 (DistilBERT), optional

Needs your approval of a **270 MB download**. It takes a few minutes on CPU.

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m engireq.b2 train --allow-download   # first time only downloads the weights
.venv/bin/python -m engireq.b2 predict
.venv/bin/python -m engireq.b2 evaluate --split test
```
- [ ] **Expect (train):** progress lines per epoch, the chosen epochs and threshold, the model revision (commit
  hash) and a manifest hash.
- [ ] **Expect (evaluate):** a "B2 DistilBERT" column next to B0 and B1, and a calibration block for B2 (ECE, Brier,
  reliability bins).
- [ ] In the browser, Evaluation, "Rules vs learned detectors": **Expect** a B2 column and the calibration table.

If you skip B2: **Expect** "B2 has not been trained" in the report. That's fine.

---

## Task 5: B3 / B4 (AI), optional; costs money

1. Put your key in `~/Desktop/PMI/backend/.env` (one line: `OPENROUTER_API_KEY=...`). Optionally add
   `ENGIREQ_LLM_MODEL=...`, choosing a model that supports strict JSON schema output on OpenRouter. Then restart
   terminal 1 (`Ctrl+C`, then `./run-demo.sh`).
2. Find a **train** document:
   ```bash
   cd ~/Desktop/PMI/backend && .venv/bin/python -m engireq.split list | grep train | head -3
   ```
3. Few-shot examples need reviewer-approved records. Open that train document in the browser and **accept (`A`)
   the records of at least 3 requirement passages**.
4. Open any **test** document, then "AI hybrid", then the AI panel. "External use allowed" is already on for the demo
   documents. Choose **"B4 hybrid (for review)"**, pages 1–1, and click **Run AI extraction**.
- [ ] **Expect:** a progress bar, then AI records on the review screen. Failing records are marked "Abstained", not
  repaired.
5. Optional ablations, each a separate paid run: "B3 LLM only, constrained", "B3 unconstrained" and "B4 without
   context window".
- [ ] Evaluation page, "LLM extractor B3, hybrid B4 and ablations": **Expect** a column per variant and a table of
  calls, tokens, cost and time.

Without a key: **Expect** the panel to say no API key is configured, with the button disabled. That's fine.

---

## Task 6: hardened B0 rules and validator

### 6.1 The tests, including the known failures

```bash
cd ~/Desktop/PMI/backend && .venv/bin/python -m pytest -q tests/test_hardening.py -rx
```
- [ ] **Expect:** all passed, plus 3 "XFAIL" lines naming the known B0 failures.

### 6.2 Try sentences in the browser

Use the "Try a sentence" page at http://127.0.0.1:8001/playground. Paste one at a time:
- [ ] `The voltage shall be 5 V or less.` → **Expect:** operator ≤, value 5, unit V, verified.
- [ ] `The pressure shall not exceed 1.000,5 Pa.` → **Expect:** value 1000.5 with the decimal-comma flag.
- [ ] `The heater power shall be TBD W.` → **Expect:** "Abstained" (an unresolved value), no number invented.
- [ ] `For example, the valve shall close within 2 s.` → **Expect:** not a requirement.
- [ ] `The voltage is not to exceed 5 V.` → **Expect:** not detected. This is one of the 3 known failures.

---

## Task 7: two annotators, agreement, splitting

### 7.1 Annotation in the browser

- [ ] Open any document, then "Label passages", then switch **Annotator A / Annotator B / Adjudicate**. **Expect:**
  each passage shows "A: … · B: … · final …". Some say "disputed, needs adjudication".
- [ ] Select a passage labeled "requirement". **Expect:** the gold panel lists its gold requirements, with exact
  words, component, modality and limits.
- [ ] In **Adjudicate** mode, give a disputed passage a label. **Expect:** it changes to "final …".

### 7.2 Agreement

- [ ] On the Evaluation page, "Annotation agreement". **Expect:** Cohen's kappa with a 95% CI, observed agreement,
  span agreement and constraint agreement, plus the A-versus-B table.

### 7.3 Split manifest

```bash
cd ~/Desktop/PMI/backend
.venv/bin/python -m engireq.split list
ls -l demo-data/splits/
```
- [ ] **Expect:** 25 documents with train, validation or test. One manifest file, `split-v001-….json`, read-only.
- [ ] In the browser, Evaluation, "Document split": **Expect** 17 train, 4 validation and 4 test, and
  "1 duplicate pair kept in the same partition" (the `…-revB.pdf` document).
- [ ] A document's review screen: **Expect** the split shown read-only. It can't be changed by hand.

### 7.4 Add a document to the split (optional exercise)

1. Upload any small text PDF of your own on the demo Documents page.
2. Get its id with `.venv/bin/python -m engireq.split list`, and write a note file:
   ```bash
   echo '{"<new id>": "my own test file"}' > /tmp/demo-notes.json
   .venv/bin/python -m engireq.split check  --documents <new id> --licence-notes /tmp/demo-notes.json
   .venv/bin/python -m engireq.split create --documents <new id> --licence-notes /tmp/demo-notes.json
   ```
- [ ] **Expect:** `check` writes nothing; `create` writes `split-v002-….json`; **no earlier document moves**.

---

## Task 8: software quality

### 8.1 Review screen

On any demo document (records tab):
- [ ] Click a record. **Expect:** its exact words are outlined on the page and other highlights fade; the page jumps
  if needed.
- [ ] Use the filter chips (To review, Accepted, Corrected, Rejected), the Type and Flag selects, and Sort.
  **Expect:** the list changes, and the header counter shows "… of … reviewed · … accepted · … corrected · … rejected".
- [ ] Keys: `J`/`K` move, `A` accept, `C` correct, `R` reject, `U` undo, `?` help. **Expect:** the hint bar under the
  filters shows them.
- [ ] Correct a field with `C` and save. **Expect:** "Changes from the original output" shows the original crossed
  out next to the new value.
- [ ] Press `U`. **Expect:** "Last action undone", and the record's "Change log" shows both the action and the undo.
- [ ] **Expect no button** that accepts several records at once.

### 8.2 Ingestion

- [ ] On the Documents page, the documents with a tag "1 not processed (scanned)" and "… pages to check" (tables,
  two columns). Open one: **Expect** a page warning above the viewer on those pages.
- [ ] Upload a fake file:
  `echo "hello" > /tmp/not-a.pdf`, then choose it. **Expect:** "This is not a PDF file…" (red notice), nothing added.
- [ ] Upload a larger real PDF. **Expect:** a progress bar with "Reading pages: page X of Y".
- [ ] Each document row shows "SHA-256 …" and the page count.

### 8.3 Export and change log

- [ ] Review screen, **Export**: download "Approved · CSV" after accepting a few records. **Expect** columns such as
  `source_sha256, page, start_char, end_char, quoted_text, review_status, reviewer, reviewed_at, tool_version,
  evidence_check, data_origin` (the last one says DEMO).
- [ ] Make a record fail its evidence check. Pick a record with a limit (for example "shall not exceed 60 °C"),
  press `C`, change its operator to the opposite (`>=`) and save. **Expect:** "Saved but not approved: a check
  fails against the source". Then click **Accept anyway** and export "Approved". **Expect:** that record is **left
  out**. Tick "Include records whose evidence check failed" and export again. **Expect:** it appears, marked
  `FAILED…`. (Afterwards, press `U` to undo the acceptance, then `C` and **Restore original** to bring back the
  original values. Both steps stay in the change log.)
- [ ] Export, "Every review action · CSV". **Expect:** each edit, decision and undo with its old and new value,
  reviewer and time.

### 8.4 Backup and restore (as on a host that loses its storage)

1. Documents page, **Download backup**. **Expect** a file `engireq-backup-….zip`.
2. Start a second, empty demo server (terminal 3):
   ```bash
   cd ~/Desktop/PMI/backend
   ENGIREQ_DATA_DIR="$PWD/restore-test" ENGIREQ_DEMO=1 .venv/bin/python -m uvicorn engireq.api:app --port 8002 --no-access-log
   ```
3. Open http://127.0.0.1:8002. **Expect** no documents. Click **Restore backup** and choose the ZIP.
- [ ] **Expect:** "Restored 25 documents, … records and … change-log entries". Reviews, labels and the change log
  are all back.
- [ ] Try restoring again into this now non-empty workspace. **Expect:** it is refused ("only into an empty
  workspace").
4. Stop terminal 3 (`Ctrl+C`) and remove the test folder: `rm -rf ~/Desktop/PMI/backend/restore-test`.

### 8.5 Logs and limits

- [ ] Look at terminal 1. **Expect:** one JSON line per request (event, route, status, duration), with **no**
  document text, file names or reviewer names.
- [ ] Health check: `curl -s http://127.0.0.1:8001/api/health`.

---

## Reset the demo before presenting

```bash
cd ~/Desktop/PMI
./run-demo.sh --rebuild     # deletes and regenerates backend/demo-data (identical every time), then starts
```
B1 is retrained by the rebuild. B2 and AI runs are not: repeat them if you want them in the demo.

---

## Deployment (after everything above works)

### D1. Final checks
```bash
cd ~/Desktop/PMI/backend && .venv/bin/python -m pytest -q && .venv/bin/ruff check .
cd ~/Desktop/PMI/frontend && npm test && npm run build
```

### D2. Commit and push (you run git)
```bash
cd ~/Desktop/PMI
git status          # make sure backend/data/, backend/demo-data/ and backend/.env are NOT listed
git add -A
git commit -m "Evaluation, B1/B2/B3/B4, annotation and splitting, quality pass, demo workspace"
git push
```
- [ ] If `git status` lists any data folder or `.env`, **stop**: do not commit it. Check `.gitignore`.

### D3. Render
1. In Render, **New → Blueprint** and choose your repository. Render reads `render.yaml` (Docker, health check
   `/api/health`). If the service already exists, the push redeploys it automatically.
2. Environment, already set by `render.yaml`: `ENGIREQ_STORAGE=ephemeral` and `ENGIREQ_TRUST_PROXY=true`.
   Add `OPENROUTER_API_KEY` **only** if you want AI on the server.
3. Open the URL. **Expect:** "Waking up the server…" on a cold start, then the app with a yellow
   **"Storage on this server is temporary"** banner.
- [ ] `https://<your-app>.onrender.com/api/health` returns `"status":"ok"`.

### D4. Rules for the deployed app
- **Free plan, temporary storage:** everything is lost on deploy, restart or sleep (about 15 idle minutes).
  Download a backup at the end of every session and restore it at the start of the next. Or use a paid plan with a
  persistent disk (`ENGIREQ_STORAGE=persistent`, disk mounted at `ENGIREQ_DATA_DIR`).
- **No login:** anyone with the URL can see and delete documents. Upload only documents you may share.
- **Present from your laptop.** The local demo (`./run-demo.sh`) is the most reliable for a presentation: no sleep,
  no lost data, and B1 is included.

### D5. Showing the demo on Render (only if you need it online)

The deployed server normally starts empty and in normal mode, so it won't show demo data. To run it as a demo
server:
1. In Render, set `ENGIREQ_DEMO=1` **and** `ENGIREQ_DATA_DIR=/app/backend/demo-data`. Demo mode refuses the normal
   data folder, so both are needed.
2. After it starts, use **Restore backup** with a backup downloaded from your local demo (8.4).
3. **Limitation:** backups don't contain trained models, and the free plan has no shell to retrain B1. The B1 column
   then shows "not trained". Everything else works: documents, review, labels, agreement, split and B0 metrics.
   (If you want B1 in an online demo, ask me: it needs a small change so the demo builds itself when the server
   starts.)
4. For real research use later, remove `ENGIREQ_DEMO` and `ENGIREQ_DATA_DIR` again.
