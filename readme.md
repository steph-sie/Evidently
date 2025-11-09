# ABE Drift Demo — Evidently (Scripts)

A script-only workflow to **generate drifted datasets** and **run Evidently** to produce **HTML** and **JSON** drift reports. Designed for CI/cron, offline-friendly once data is built, and account-free.

---

## 1. Overview

1.1 **What this repo provides**
- `src/build_mnist_drift_data.py`: builds a **reference** dataset and several **current** variants with synthetic image drifts (brightness, blur, rotation, noise) and a +10% **weight** shift.
- `src/run_evidently_reports.py`: runs **Evidently** on each current vs. reference pair and writes:
  - `reports/evidently/runs/<name>.html` — drift report (auto-falls back to a minimal HTML if legacy assets are missing).
  - `reports/evidently/runs/<name>.json` — machine-readable metrics.
  - `reports/evidently/summary.json` — drift share per run.
  - `reports/evidently/per_feature.csv` — per-feature p-values and drift flags (when available).

1.2 **Why scripts (not notebooks)?**
- Easier automation (cron/CI).
- Deterministic artifacts (HTML/JSON/CSV) for dashboards and reviews.
- No dependency on external accounts or managed UIs.

---

## 2. Prerequisites

2.1 **Python**
- Python **3.9–3.11** recommended.

2.2 **Environment setup**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

## 3. Folder Structure
.
├─ src/
│  ├─ build_mnist_drift_data.py      # create reference/current datasets (Parquet)
│  └─ run_evidently_reports.py       # generate Evidently HTML + JSON reports
├─ data/                              # generated Parquet (after step 4)
└─ reports/
   └─ evidently/                      # generated reports (after step 5)
      ├─ summary.json
      ├─ per_feature.csv
      └─ runs/
         ├─ clean.html / clean.json
         ├─ brightness.html / brightness.json
         ├─ blur.html / blur.json
         ├─ rotation.html / rotation.json
         └─ noise.html / noise.json

## 4. Build the Datasets

4.1 From OpenML (internet once)

python src/build_mnist_drift_data.py --data-dir data --source openml


4.2 From a local CSV (offline)

python src/build_mnist_drift_data.py --source csv --csv-path data/mnist.csv
# CSV must include: column 'label' + 784 pixel columns


Outputs (in data/)

ref_emb.parquet

cur_clean_emb.parquet

cur_brightness_emb.parquet

cur_blur_emb.parquet

cur_rotation_emb.parquet

cur_noise_emb.parquet

## 5. Run Evidently Reports

python src/run_evidently_reports.py --data-dir data --out-dir reports/evidently
Artifacts

reports/evidently/runs/<name>.html — HTML dashboard (or minimal HTML fallback).

reports/evidently/runs/<name>.json — metrics as JSON.

reports/evidently/summary.json — drift share per run.

reports/evidently/per_feature.csv — per-feature breakdown (if present).

## 6. Open HTML Reports
6.1 Directly (same machine)

File Explorer: open reports/evidently/runs/*.html.

VS Code: right-click an HTML file → Open in Default Browser.

6.2 Command line (Windows)

start .\reports\evidently\runs\clean.html


6.3 Local web server

python -m http.server --directory reports/evidently/runs 8000
# open http://localhost:8000/clean.html

## 7. Interpreting Results

7.1 Clean

Includes a +10% weight shift → expect weight to drift (≈ 1/51).

7.2 Brightness / Blur / Noise / Rotation

Image perturbations shift most embedding dimensions → expect 48–51/51 features to drift.

7.3 Files to consult

HTML: human-readable overview.

JSON: precise metrics for automation.

summary.json: drift share per run.

per_feature.csv: per-feature p-values & flags.

## Comments

Why Not Use Evidently Monitoring UI Here?

Evidently provides a self-hosted or cloud Monitoring UI (projects, time-series, alert routing).

This demo stays account-free and portable with script outputs (HTML/JSON/CSV).

You can adopt the managed Cloud UI or self-host later if needed.