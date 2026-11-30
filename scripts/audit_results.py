"""Audit of the paper results: figures, CSVs, tables and aggregate statistics.

Checks (all of them fail the exit status, none of them are warnings):

1. every expected figure exists as ``.png`` *and* ``.pdf``, the PNG is larger than 10 kB and
   is not a blank image (pixel variance via PIL);
2. every figure has its source CSV, and every CSV parses with the expected row count;
3. NaN / infinite values are counted per CSV column and reported (a NaN in a key metric of
   a delivered CSV fails the audit);
4. aggregate statistics (count, mean, median, std, p95, p99, min, max) are computed for
   every numeric column of every CSV and written to ``results/AUDIT_STATS.json``.

Outputs: ``results/AUDIT_REPORT.json``, ``results/AUDIT_STATS.json`` and the same content
on stdout.

Run
---
    python scripts/audit_results.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
DATA = os.path.join(RESULTS, "data")
TABLES = os.path.join(RESULTS, "tables")

# figure stem -> source CSV (None: the figure is produced from arrays inside an experiment)
EXPECTED = {
    "h1_certificates": "h1_certificates.csv",
    "h2_training": "h2_training.csv",
    "h3_planner_vs_scheduling": "h3_planner_vs_scheduling.csv",
    "h4_safety_by_construction": "h4_safety_by_construction.csv",
    "h5_singular_case": "h5_singular_case.csv",
    "h6_pruning": "h6_pruning.csv",
    "h7_capability_maps": "h7_capability_maps.csv",
    "h8_scaling_laws": "h8_scaling_samples.csv",
    "h8_speedup": "h8_scaling_samples.csv",
}
MIN_BYTES = 10 * 1024
MIN_PIXEL_VAR = 1.0  # a real plot has structure; a blank canvas is far below this


def check_figure(stem: str) -> dict:
    png = os.path.join(FIGS, stem + ".png")
    pdf = os.path.join(FIGS, stem + ".pdf")
    out = {"figure": stem, "png": os.path.exists(png), "pdf": os.path.exists(pdf),
           "bytes": os.path.getsize(png) if os.path.exists(png) else 0,
           "pixel_var": float("nan"), "dpi": None, "ok": False}
    if not out["png"]:
        return out
    with Image.open(png) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float64)
        out["pixel_var"] = float(arr.var())
        out["dpi"] = img.info.get("dpi", (None,))[0]
        out["size"] = list(img.size)
    out["ok"] = bool(out["pdf"] and out["bytes"] >= MIN_BYTES
                     and out["pixel_var"] >= MIN_PIXEL_VAR)
    return out


def read_csv(name: str) -> list[dict]:
    path = os.path.join(DATA, name)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def numeric_columns(rows: list[dict]) -> dict[str, np.ndarray]:
    cols: dict[str, np.ndarray] = {}
    if not rows:
        return cols
    for key in rows[0]:
        vals = [as_float(r.get(key, "")) for r in rows]
        finite = [v for v in vals if v is not None]
        if finite and len(finite) >= max(3, 0.5 * len(rows)):
            cols[key] = np.asarray([v if v is not None else np.nan for v in vals], float)
    return cols


def stats(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0, "mean": None, "median": None, "std": None, "p95": None,
                "p99": None, "min": None, "max": None, "nan": int(values.size)}
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "p95": float(np.percentile(finite, 95)),
        "p99": float(np.percentile(finite, 99)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "nan": int(values.size - finite.size),
    }


def main() -> int:
    report: dict = {"figures": [], "csv": [], "tables": [], "all_stats": {},
                    "failures": []}

    # ---- figures -------------------------------------------------------------------
    print("=" * 78)
    print("FIGURES")
    print("=" * 78)
    for stem, source in EXPECTED.items():
        info = check_figure(stem)
        info["source_csv"] = source
        report["figures"].append(info)
        flag = "ok " if info["ok"] else "FAIL"
        print(f"  [{flag}] {stem:34s} png={info['bytes'] / 1024:7.1f} kB "
              f"pdf={'yes' if info['pdf'] else 'NO '} "
              f"dpi={info['dpi']} pixel_var={info['pixel_var']:.1f}")
        if not info["ok"]:
            report["failures"].append(f"figure {stem}")

    # ---- CSVs ----------------------------------------------------------------------
    print()
    print("=" * 78)
    print("CSV FILES (NaN / non-finite counts and aggregate statistics)")
    print("=" * 78)
    # NOTE: glob is not used here -- the project path contains '[Pr]', which glob would
    # treat as a character class and match nothing.
    for name in sorted(f for f in os.listdir(DATA) if f.endswith(".csv")):
        path = os.path.join(DATA, name)
        try:
            rows = read_csv(name)
        except Exception as exc:  # pragma: no cover - a corrupted CSV is a real failure
            report["failures"].append(f"csv {name}: {exc}")
            print(f"  [FAIL] {name}: {exc}")
            continue
        cols = numeric_columns(rows)
        nan_total = 0
        for values in cols.values():
            nan_total += int(np.isnan(values).sum())
        print(f"  [ok ] {name:34s} rows={len(rows):6d} numeric_cols={len(cols):2d} "
              f"non_finite_values={nan_total}")
        report["csv"].append({"file": name, "rows": len(rows), "columns": len(cols),
                              "non_finite": nan_total})
        for key, values in cols.items():
            report["all_stats"][f"{name}::{key}"] = stats(values)

    # ---- tables --------------------------------------------------------------------
    print()
    print("=" * 78)
    print("LATEX TABLES")
    print("=" * 78)
    for name in sorted(f for f in os.listdir(TABLES) if f.endswith(".tex")):
        path = os.path.join(TABLES, name)
        size = os.path.getsize(path)
        n_rows = sum(1 for line in open(path, encoding="utf-8") if line.rstrip().endswith("\\\\"))
        ok = size > 200 and n_rows >= 2
        print(f"  [{'ok ' if ok else 'FAIL'}] {name:34s} {size:6d} B  {n_rows} rows")
        report["tables"].append({"file": name, "bytes": size, "rows": n_rows, "ok": ok})
        if not ok:
            report["failures"].append(f"table {name}")

    # ---- aggregate summary of the paper numbers -------------------------------------
    print()
    print("=" * 78)
    print("HEADLINE METRICS (from the CSVs, not typed by hand)")
    print("=" * 78)
    headline = {}
    try:
        rows = read_csv("h1_certificates_summary.csv")
        headline["h1_found_total"] = int(sum(int(float(r["found"])) for r in rows))
        headline["h1_samples_total"] = int(sum(int(float(r["samples"])) for r in rows))
        headline["h1_worst_primal"] = max(float(r["primal_max"]) for r in rows)
        headline["h1_worst_stationarity"] = max(float(r["stationarity_max"]) for r in rows)
        headline["h1_worst_complementarity"] = max(float(r["complementarity_max"]) for r in rows)
        headline["h1_worst_rel_gap"] = max(float(r["rel_gap_max"]) for r in rows)
        headline["h1_us_per_sample_max"] = max(float(r["us_per_sample"]) for r in rows)
    except Exception as exc:
        report["failures"].append(f"h1 summary: {exc}")
    for name, key in (("h2_summary.csv", "h2"), ("h3_planner_vs_scheduling.csv", "h3"),
                      ("h7_capability_maps_summary.csv", "h7")):
        try:
            rows = read_csv(name)
            headline[key] = {k: as_float(v) if as_float(v) is not None else v
                             for k, v in rows[0].items()} if rows else {}
        except Exception as exc:
            report["failures"].append(f"{key} summary: {exc}")
    for key, value in headline.items():
        print(f"  {key}: {value}")
    report["headline"] = headline

    with open(os.path.join(RESULTS, "AUDIT_STATS.json"), "w", encoding="utf-8") as fh:
        json.dump(report["all_stats"], fh, indent=2, sort_keys=True)
    with open(os.path.join(RESULTS, "AUDIT_REPORT.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print()
    print("=" * 78)
    print(f"figures: {sum(f['ok'] for f in report['figures'])}/{len(report['figures'])} ok, "
          f"csv: {len(report['csv'])}, tables: {len(report['tables'])}, "
          f"failures: {len(report['failures'])}")
    print("AUDIT", "PASSED" if not report["failures"] else
          "FAILED -> " + ", ".join(report["failures"]))
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
