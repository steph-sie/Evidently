#!/usr/bin/env python
"""
Run Evidently data drift reports over parquet datasets created by build_mnist_drift_data.py.

Outputs (in reports/evidently/):
  - runs/<name>.html  (HTML report; falls back to minimal HTML if legacy assets missing)
  - runs/<name>.json  (machine-readable metrics per comparison)
  - summary.json      (drift share per run, when available)
  - per_feature.csv   (per-feature breakdown, when available)

Works with Evidently legacy and newer APIs.
"""

from pathlib import Path
import argparse
import json
import pandas as pd
import html
from datetime import datetime

# Try modern API first, then legacy
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    API = "modern"
except Exception:
    from evidently.legacy.report import Report
    from evidently.legacy.metric_preset import DataDriftPreset, DataQualityPreset
    API = "legacy"

# ColumnMapping location varies across versions; make it optional
try:
    from evidently import ColumnMapping  # newer
except Exception:
    try:
        from evidently.pipeline.column_mapping import ColumnMapping  # some older builds
    except Exception:
        ColumnMapping = None


PAIRS = [
    ("cur_clean_emb.parquet",      "clean"),
    ("cur_brightness_emb.parquet", "brightness"),
    ("cur_blur_emb.parquet",       "blur"),
    ("cur_rotation_emb.parquet",   "rotation"),
    ("cur_noise_emb.parquet",      "noise"),
]


def load_pair(data_dir: Path, ref_name="ref_emb.parquet", cur_name="cur_clean_emb.parquet"):
    ref = pd.read_parquet(data_dir / ref_name)
    cur = pd.read_parquet(data_dir / cur_name)
    # Keep consistent column order
    cols = [c for c in ref.columns if c.startswith("emb_")]
    if "weight" in ref.columns:
        cols += ["weight"]
    ref = ref[cols].copy()
    cur = cur[cols].copy()
    return ref, cur, cols


def build_colmap(cols):
    # If ColumnMapping is unavailable, just return None (Evidently can run without it
    # when everything is numeric and there is no target/prediction).
    if ColumnMapping is None:
        return None
    return ColumnMapping(
        numerical_features=list(cols),
        categorical_features=[],
        target=None,
        prediction=None,
    )


def run_report(ref_df, cur_df, col_map):
    report = Report(metrics=[DataQualityPreset(), DataDriftPreset()])
    if col_map is not None:
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=col_map)
    else:
        report.run(reference_data=ref_df, current_data=cur_df)
    return report


def pull_drift_table(metrics_dict):
    """
    Try to extract a DataDrift 'table' result across Evidently versions.
    Returns a dict or None.
    """
    mlist = metrics_dict.get("metrics", [])
    # modern: metric == "DataDriftTable"
    for m in mlist:
        if m.get("metric") == "DataDriftTable" and "result" in m:
            return m["result"]
    # legacy/best-effort: look for a dict with 'drift_by_columns'
    for m in mlist:
        res = m.get("result")
        if isinstance(res, dict) and "drift_by_columns" in res:
            return res
    return None


def _escape(s):
    return html.escape(str(s)) if s is not None else ""


def write_minimal_html_report(metrics_dict: dict, html_path: Path, title: str):
    """
    Create a lightweight, self-contained HTML report (no JS/CSS assets required).
    Shows a summary and per-feature table based on Evidently's JSON.
    """
    dd = pull_drift_table(metrics_dict) or {}
    share = dd.get("share_of_drifted_columns")
    n_cols = dd.get("number_of_columns")
    n_drift = dd.get("number_of_drifted_columns")
    by_col = dd.get("drift_by_columns") or {}

    # Build rows
    rows_html = []
    if isinstance(by_col, dict) and by_col:
        for feat, info in by_col.items():
            pv = info.get("p_value")
            drifted = info.get("drifted")
            stattest = info.get("stattest_name")
            rows_html.append(
                f"<tr>"
                f"<td>{_escape(feat)}</td>"
                f"<td>{_escape(stattest)}</td>"
                f"<td>{_escape(f'{pv:.4g}' if isinstance(pv, (int, float)) else pv)}</td>"
                f"<td>{'✅' if drifted else '—'}</td>"
                f"</tr>"
            )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<style>
  :root {{ --bg:#0b0d10; --fg:#f3f5f7; --muted:#98a2b3; --card:#131720; --acc:#7aa2ff; }}
  body {{ background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial; margin:0; padding:24px; }}
  .card {{ background:var(--card); border-radius:16px; padding:20px; margin:0 auto 24px; max-width:1080px; box-shadow:0 4px 20px rgba(0,0,0,.25); }}
  h1,h2,h3 {{ margin:0 0 12px 0; }}
  .muted {{ color:var(--muted); font-size:0.95rem; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid #242b38; text-align:left; }}
  th {{ position:sticky; top:0; background:#171b26; }}
  .kpi {{ display:flex; gap:16px; flex-wrap:wrap; }}
  .kpi .item {{ background:#171b26; border-radius:12px; padding:12px 16px; min-width:180px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; background:#1f2635; color:#cbd5e1; font-size:0.85rem; }}
  code {{ background:#1c2331; padding:2px 6px; border-radius:6px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{_escape(title)}</h1>
    <div class="muted">Generated: {generated}</div>
  </div>

  <div class="card">
    <h2>Summary</h2>
    <div class="kpi">
      <div class="item"><div class="muted"># Features</div><div style="font-size:1.6rem">{_escape(n_cols)}</div></div>
      <div class="item"><div class="muted"># Drifted</div><div style="font-size:1.6rem">{_escape(n_drift)}</div></div>
      <div class="item"><div class="muted">Drift Share</div><div style="font-size:1.6rem">{_escape(f"{share:.2%}" if isinstance(share,(int,float)) else share)}</div></div>
    </div>
  </div>

  <div class="card">
    <h2>Per-feature results</h2>
    <table>
      <thead><tr><th>Feature</th><th>Stat test</th><th>p-value</th><th>Drift</th></tr></thead>
      <tbody>
        {''.join(rows_html) if rows_html else '<tr><td colspan="4" class="muted">No per-feature details available in this Evidently version.</td></tr>'}
      </tbody>
    </table>
  </div>

  <div class="card muted">
    <p>This HTML was generated without Evidently's nbextension assets (legacy build fallback). For the full interactive dashboard, upgrade Evidently:</p>
    <p><code>pip install -U "evidently&gt;=0.7.0"</code></p>
  </div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Run Evidently drift reports.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Folder with parquet data")
    ap.add_argument("--out-dir", type=Path, default=Path("reports") / "evidently", help="Output folder")
    args = ap.parse_args()

    out_dir = args.out_dir
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evidently API detected: {API}")

    summary_rows = []
    per_feat_rows = []

    for fname, name in PAIRS:
        # Load
        ref_df, cur_df, cols = load_pair(args.data_dir, "ref_emb.parquet", fname)
        print(f"\n=== {name.upper()} ===")

        # Column mapping (optional)
        col_map = build_colmap(cols)

        # Run report
        report = run_report(ref_df, cur_df, col_map)

        # JSON (always)
        metrics = report.as_dict()
        json_path = runs_dir / f"{name}.json"
        json_path.write_text(json.dumps(metrics, indent=2))
        print(f"  ✓ JSON: {json_path}")

        # HTML (try Evidently's HTML first; fall back to minimal HTML if assets missing)
        html_path = runs_dir / f"{name}.html"
        try:
            report.save_html(str(html_path))
            print(f"  ✓ HTML: {html_path}")
        except FileNotFoundError as e:
            # Legacy bug: missing nbextension/static/index.js. Fall back to minimal HTML.
            print(f"  ⚠️ Evidently assets missing, writing minimal HTML instead → {html_path.name}")
            write_minimal_html_report(metrics, html_path, title=f"Evidently Data Drift — {name}")
        except Exception as e:
            # Any other HTML rendering error → still write minimal HTML
            print(f"  ⚠️ Could not render Evidently HTML ({e.__class__.__name__}). Writing minimal HTML.")
            write_minimal_html_report(metrics, html_path, title=f"Evidently Data Drift — {name}")

        # Parse drift summary (best-effort across versions)
        dd = pull_drift_table(metrics)
        if dd:
            share = dd.get("share_of_drifted_columns")
            n_cols = dd.get("number_of_columns")
            n_drift = dd.get("number_of_drifted_columns")
            if share is not None or n_cols is not None or n_drift is not None:
                summary_rows.append({
                    "run": name,
                    "share_of_drifted_columns": share,
                    "number_of_columns": n_cols,
                    "number_of_drifted_columns": n_drift,
                })
            # Per-feature (if available)
            by_col = dd.get("drift_by_columns")
            if isinstance(by_col, dict):
                for feat, info in by_col.items():
                    per_feat_rows.append({
                        "run": name,
                        "feature": feat,
                        "stat_test": info.get("stattest_name"),
                        "p_value": info.get("p_value"),
                        "drift": info.get("drifted"),
                    })

    # Save rollups
    if summary_rows:
        (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2))
        print(f"\n✓ Saved summary.json to {out_dir}")

    if per_feat_rows:
        pd.DataFrame(per_feat_rows).to_csv(out_dir / "per_feature.csv", index=False)
        print(f"✓ Saved per_feature.csv to {out_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
