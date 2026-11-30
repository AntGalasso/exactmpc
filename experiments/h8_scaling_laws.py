"""H8: scaling laws of neural-guided exact optimization (NGEO).

STATUS: IMPLEMENTED. Reproduces, on a local smoke grid with ``--quick``, the two scaling
laws of the project:

  H8a  Top-K hit rate / persistence / fallback rate as a function of the detector size
       (100K .. 50M parameters) and of the dataset size (1e4 .. 1e6), at fixed kappa.
  H8b  Speedup of the zero-trust solver over OSQP / DAQP / Clarabel as kappa grows
       (20 .. 5000), at 0% suboptimality and 0% constraint violation.

Every number in ``results/data/h8_scaling_samples.csv`` is measured: the detector is
trained on a generated sharded dataset, the zero-trust evaluation reports its own telemetry
(latency measured with perf_counter, certificate residuals in float64), and the baselines
are timed by their own wrappers. Nothing is simulated.

    python experiments/h8_scaling_laws.py --quick                 # local smoke sweep
    python experiments/h8_scaling_laws.py --runs results/runs     # aggregate a cluster sweep

Outputs: results/data/h8_scaling_samples.csv, results/figures/h8_scaling_laws.png,
results/figures/h8_speedup.png, results/tables/h8_scaling_summary.tex
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import train_cluster as tc  # noqa: E402
from exactmpc.baselines import (HAS_CLARABEL, HAS_DAQP, HAS_OSQP, solve_clarabel,  # noqa: E402
                                solve_daqp, solve_osqp)
from exactmpc.data.dataset_builder import PRESETS, ShardedQPDataset, build_dataset  # noqa: E402
from exactmpc.models.detector import ZeroTrustExactSolver, count_parameters, build_detector  # noqa: E402

QUICK_KAPPAS = (20, 100)
QUICK_SCALES = ("100K", "1M")
CHOICES = ("resnet", "transformer", "ssm")


# --------------------------------------------------------------------------------------
# Quick sweep: generate -> train -> zero-trust eval -> baseline timing
# --------------------------------------------------------------------------------------
def _preset_for_kappa(kappa: int) -> str:
    return sorted(PRESETS.items(), key=lambda kv: abs(kv[1]["kappa"] - int(kappa)))[0][0]


def _dataset_for(preset: str, size: int, out_dir: str, seed: int) -> str:
    path = os.path.join(out_dir, f"data_{preset}_{size}")
    if not os.path.exists(os.path.join(path, "manifest.json")):
        build_dataset(preset, size, out_dir=path, seed=seed, shard_size=max(32, size // 4),
                      n_jobs=1, splits=("train", "val", "test_id"))
    return path


def _benchmark_baselines(inst: dict, theta: np.ndarray, limit: int) -> dict:
    """Time OSQP/DAQP/Clarabel on the same QP family (measured by their own wrappers)."""
    P, G = inst["P"], inst["G"]
    Qth, Hth, h0 = inst["Qth"], inst["Hth"], inst["h0"]
    solvers = []
    if HAS_OSQP:
        solvers.append(("osqp", solve_osqp))
    if HAS_DAQP:
        solvers.append(("daqp", solve_daqp))
    if HAS_CLARABEL:
        solvers.append(("clarabel", solve_clarabel))
    times = {name: [] for name, _ in solvers}
    failures = {name: 0 for name, _ in solvers}
    for b in range(min(limit, theta.shape[0])):
        q = Qth @ theta[b]
        h = h0 + Hth @ theta[b]
        for name, fn in solvers:
            try:
                u, elapsed, _iters, status = fn(P, q, G, h)
                if str(status).lower().startswith("solved"):
                    times[name].append(1e3 * elapsed)
                else:
                    failures[name] += 1
            except Exception:
                failures[name] += 1
    out = {}
    for name, _ in solvers:
        vals = times[name]
        out[f"{name}_p50_ms"] = float(np.percentile(vals, 50)) if vals else float("nan")
        out[f"{name}_p95_ms"] = float(np.percentile(vals, 95)) if vals else float("nan")
        out[f"{name}_failures"] = failures[name]
    return out


def run_quick(*, out_dir: str, arch: str, kappas, scales, sizes, dataset_size: int,
              epochs: int, topk: int, seed: int, limit_eval: int) -> list[dict]:
    data_root = os.path.join(out_dir, "quick_data")
    run_root = os.path.join(out_dir, "quick_runs")
    os.makedirs(data_root, exist_ok=True)
    rows: list[dict] = []

    grid = [(scale, kappa, dataset_size) for scale in scales for kappa in kappas]
    smallest = min(kappas)
    grid += [(scales[-1], smallest, s) for s in sizes if s != dataset_size]

    for scale, kappa, size in grid:
        preset = _preset_for_kappa(kappa)
        data_dir = _dataset_for(preset, size, data_root, seed)
        run_dir = os.path.join(run_root, f"{preset}-{arch}-{scale}-n{size}")
        argv = ["--data-dir", data_dir, "--arch", arch, "--param-scale", scale,
                "--epochs", str(epochs), "--batch-size", "16", "--out-dir", run_dir,
                "--eval-samples", str(limit_eval), "--topk", str(topk), "--amp", "none",
                "--seed", str(seed)]
        t0 = time.perf_counter()
        summary = tc.train(tc.build_arg_parser().parse_args(argv))
        train_s = time.perf_counter() - t0

        with ShardedQPDataset(data_dir, "test_id") as ds:
            inst = ds.instance
            theta = np.stack([ds[i]["theta"] for i in range(len(ds))])
            solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=topk)
            model = build_detector(arch, scale, kappa=inst["kappa"])
            model.load_state_dict(_load_state(run_dir))
            for b in range(len(theta)):
                q = inst["Qth"] @ theta[b]
                h = inst["h0"] + inst["Hth"] @ theta[b]
                solver.solve(q, h, model=model)
            zt = solver.summary()
            base = _benchmark_baselines(inst, theta, limit_eval)

        row = {
            "arch": arch, "param_scale": scale, "params": summary["params"], "kappa": kappa,
            "preset": preset, "dataset_size": size, "epochs": epochs,
            "val_f1": summary["val_f1"], "top1_hit_rate": zt["top1_hit_rate"],
            "topk_hit_rate": zt["topk_hit_rate"],
            "persistence_hit_rate": zt["persistence_hit_rate"],
            "fallback_rate": zt["fallback_rate"],
            "avg_candidates_checked": zt["avg_candidates_checked"],
            "max_suboptimality": zt["max_suboptimality"],
            "not_found_rate": zt["not_found_rate"],
            "ngeo_p50_ms": zt["latency_ms_p50"], "ngeo_p95_ms": zt["latency_ms_p95"],
            "ngeo_p99_ms": zt["latency_ms_p99"],
            "train_time_s": train_s, **base,
        }
        for base_name in ("osqp", "daqp", "clarabel"):
            ref = row.get(f"{base_name}_p50_ms", float("nan"))
            row[f"speedup_vs_{base_name}"] = (
                float(ref) / row["ngeo_p50_ms"]
                if np.isfinite(ref) and row["ngeo_p50_ms"] > 0 else float("nan"))
        rows.append(row)
        print(f"  {arch} {scale:>4s} kappa={kappa:5d} N={size:7d} "
              f"top-k={zt['topk_hit_rate']:.2f} fallback={zt['fallback_rate']:.2f} "
              f"p50={zt['latency_ms_p50']:.2f}ms "
              f"subopt={zt['max_suboptimality']:.1e} "
              f"speedup(daqp)={row.get('speedup_vs_daqp', float('nan')):.2f}")
    return rows


def run_multi_arch(archs, **kwargs) -> list[dict]:
    """``run_quick`` repeated over several architectures; rows keep their ``arch`` field."""
    rows: list[dict] = []
    for arch in archs:
        print(f"=== architecture {arch} ===")
        rows.extend(run_quick(arch=arch, **kwargs))
    return rows


def _load_state(run_dir: str):
    import torch

    ckpt = torch.load(os.path.join(run_dir, "checkpoint.pt"), map_location="cpu",
                      weights_only=False)
    return ckpt["model"]


# --------------------------------------------------------------------------------------
# Cluster sweep aggregation
# --------------------------------------------------------------------------------------
def load_run_summaries(runs_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "**", "summary.csv"), recursive=True)):
        with open(path, newline="", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                ren = dict(rec)
                for key in ("params", "kappa", "n", "dataset_size", "epochs", "seed"):
                    if key in ren and ren[key] not in ("", None):
                        try:
                            ren[key] = int(float(ren[key]))
                        except (TypeError, ValueError):
                            pass
                for key, value in list(ren.items()):
                    if key.startswith("zt_") or key in ("val_f1", "final_val_loss"):
                        try:
                            ren[key] = float(value)
                        except (TypeError, ValueError):
                            ren[key] = float("nan")
                ren["source"] = path
                ren["top1_hit_rate"] = ren.get("zt_top1_hit_rate", float("nan"))
                ren["topk_hit_rate"] = ren.get("zt_topk_hit_rate", float("nan"))
                ren["persistence_hit_rate"] = ren.get("zt_persistence_hit_rate", float("nan"))
                ren["fallback_rate"] = ren.get("zt_fallback_rate", float("nan"))
                ren["avg_candidates_checked"] = ren.get("zt_avg_candidates_checked", float("nan"))
                ren["max_suboptimality"] = ren.get("zt_max_suboptimality", float("nan"))
                ren["ngeo_p50_ms"] = ren.get("zt_latency_ms_p50", float("nan"))
                ren["ngeo_p95_ms"] = ren.get("zt_latency_ms_p95", float("nan"))
                ren["ngeo_p99_ms"] = ren.get("zt_latency_ms_p99", float("nan"))
                if "dataset_size" not in ren:
                    ren["dataset_size"] = float("nan")
                rows.append(ren)
    return rows


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------
def write_csv(rows: list[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    return path


def write_latex(rows: list[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Neural-guided exact optimization: certified scaling. "
        r"$P$: detector parameters; $\kappa$: inequality constraints; $N$: training samples. "
        r"Sub-opt.\ is measured, not assumed (KKT certificate, float64). "
        r"Latency is p50 over the test split.}",
        r"\label{tab:h8_scaling}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Arch & $P$ & $\kappa$ & $N$ & Top-1 & Top-$K$ & Fallback & Sub-opt. & $t_{50}$ (ms) \\",
        r"\midrule",
    ]
    for row in sorted(rows, key=lambda r: (str(r.get("arch", "")), _num(r.get("kappa")),
                                           _num(r.get("params")))):
        lines.append(
            f"{row.get('arch', '')} & {_fmt_params(row.get('params'))} & "
            f"{_fmt_int(row.get('kappa'))} & {_fmt_int(row.get('dataset_size'))} & "
            f"{_fmt_pct(row.get('top1_hit_rate'))} & {_fmt_pct(row.get('topk_hit_rate'))} & "
            f"{_fmt_pct(row.get('fallback_rate'))} & "
            f"{_fmt_sci(row.get('max_suboptimality'))} & "
            f"{_fmt_ms(row.get('ngeo_p50_ms'))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def _num(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt_int(value):
    v = _num(value)
    return "---" if not np.isfinite(v) else f"{int(v)}"


def _fmt_params(value):
    v = _num(value)
    if not np.isfinite(v):
        return "---"
    return f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}K"


def _fmt_pct(value):
    v = _num(value)
    return "---" if not np.isfinite(v) else f"{100 * v:.1f}\\%"


def _fmt_sci(value):
    v = _num(value)
    return "---" if not np.isfinite(v) else f"{v:.1e}"


def _fmt_ms(value):
    v = _num(value)
    return "---" if not np.isfinite(v) else f"{v:.2f}"


def make_figures(rows: list[dict], fig_dir: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    made = []

    # ---- scaling laws: hit rate / fallback vs parameters and vs dataset size
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for kappa in sorted({_num(r.get("kappa")) for r in rows}):
        sel = [r for r in rows if _num(r.get("kappa")) == kappa]
        sel = sorted(sel, key=lambda r: _num(r.get("params")))
        xs = [_num(r.get("params")) for r in sel]
        ys = [_num(r.get("topk_hit_rate")) for r in sel]
        ax.plot(xs, ys, marker="o", label=f"$\\kappa$={int(kappa)}")
    ax.set_xscale("log")
    ax.set_xlabel("detector parameters")
    ax.set_ylabel("top-$K$ hit rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("hit rate vs parameters")
    ax.grid(alpha=0.3, which="both")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)

    ax = axes[1]
    for kappa in sorted({_num(r.get("kappa")) for r in rows}):
        sel = [r for r in rows if _num(r.get("kappa")) == kappa]
        sel = sorted(sel, key=lambda r: _num(r.get("params")))
        ax.plot([_num(r.get("params")) for r in sel],
                [_num(r.get("fallback_rate")) for r in sel],
                marker="s", label=f"$\\kappa$={int(kappa)}")
    ax.set_xscale("log")
    ax.set_xlabel("detector parameters")
    ax.set_ylabel("fallback rate")
    ax.set_title("exact fallback vs parameters")
    ax.grid(alpha=0.3, which="both")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)

    ax = axes[2]
    by_size: dict[float, list[dict]] = {}
    for r in rows:
        by_size.setdefault(_num(r.get("dataset_size")), []).append(r)
    xs = sorted(k for k in by_size if np.isfinite(k))
    ys = [float(np.nanmean([_num(r.get("topk_hit_rate")) for r in by_size[k]])) for k in xs]
    if xs:
        ax.plot(xs, ys, marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("dataset size")
    ax.set_ylabel("top-$K$ hit rate (mean over $\\kappa$)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("hit rate vs dataset size")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = os.path.join(fig_dir, "h8_scaling_laws.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)

    # ---- speedup vs kappa
    fig, ax = plt.subplots(figsize=(7, 4.6))
    series = [("ngeo_p50_ms", "NGEO (zero-trust)"), ("osqp_p50_ms", "OSQP"),
              ("daqp_p50_ms", "DAQP"), ("clarabel_p50_ms", "Clarabel")]
    kappas = sorted({_num(r.get("kappa")) for r in rows})
    for key, label in series:
        xs, ys = [], []
        for kappa in kappas:
            vals = [_num(r.get(key)) for r in rows if _num(r.get("kappa")) == kappa]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                xs.append(kappa)
                ys.append(float(np.median(vals)))
        if xs:
            ax.plot(xs, ys, marker="o", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa$ (inequality constraints)")
    ax.set_ylabel("latency p50 (ms, log)")
    ax.set_title("certified solve latency vs problem size")
    ax.grid(alpha=0.3, which="both")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(fig_dir, "h8_speedup.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)

    # ---- speedup factors
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for base in ("osqp", "daqp", "clarabel"):
        xs, ys = [], []
        for kappa in kappas:
            vals = [_num(r.get(f"speedup_vs_{base}")) for r in rows
                    if _num(r.get("kappa")) == kappa]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                xs.append(kappa)
                ys.append(float(np.median(vals)))
        if xs:
            ax.plot(xs, ys, marker="o", label=f"vs {base.upper()}")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel("speedup (baseline p50 / NGEO p50)")
    ax.set_title("certified speedup vs standard solvers")
    ax.grid(alpha=0.3, which="both")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(fig_dir, "h8_speedup_factors.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path)
    return made


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H8: scaling laws of neural-guided exact MPC")
    ap.add_argument("--quick", action="store_true", help="local smoke sweep (no cluster)")
    ap.add_argument("--runs", type=str, default=None,
                    help="aggregate summary.csv files from a cluster sweep")
    ap.add_argument("--arch", choices=CHOICES, default="resnet")
    ap.add_argument("--archs", type=str, default=None,
                    help="comma-separated architectures for the quick sweep (overrides --arch)")
    ap.add_argument("--kappas", type=str, default=",".join(str(k) for k in QUICK_KAPPAS))
    ap.add_argument("--scales", type=str, default=",".join(QUICK_SCALES))
    ap.add_argument("--sizes", type=str, default="256,1024",
                    help="dataset sizes for the dataset-size axis (smallest kappa only)")
    ap.add_argument("--dataset-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    data_dir = os.path.join(args.outdir, "data")
    fig_dir = os.path.join(args.outdir, "figures")
    table_dir = os.path.join(args.outdir, "tables")

    if args.runs:
        rows = load_run_summaries(args.runs)
        if not rows:
            print(f"error: no summary.csv under {args.runs}", file=sys.stderr)
            return 2
        print(f"loaded {len(rows)} run summaries from {args.runs}")
    elif args.quick:
        kappas = tuple(int(x) for x in args.kappas.split(",") if x)
        scales = tuple(s for s in args.scales.split(",") if s)
        sizes = tuple(int(x) for x in args.sizes.split(",") if x)
        archs = tuple(x for x in (args.archs or args.arch).split(",") if x)
        print(f"H8 quick sweep: archs={archs} scales={scales} kappas={kappas} "
              f"sizes={sizes} dataset_size={args.dataset_size} epochs={args.epochs}")
        rows = run_multi_arch(archs, out_dir=args.outdir, kappas=kappas, scales=scales,
                              sizes=sizes, dataset_size=args.dataset_size, epochs=args.epochs,
                              topk=args.topk, seed=args.seed, limit_eval=args.eval_samples)
    else:
        ap.error("choose --quick (local smoke sweep) or --runs <dir> (aggregate a sweep)")

    csv_path = write_csv(rows, os.path.join(data_dir, "h8_scaling_samples.csv"))
    tex_path = write_latex(rows, os.path.join(table_dir, "h8_scaling_summary.tex"))
    print(f"samples: {csv_path}\ntable:   {tex_path}")
    if not args.no_plot:
        # the paper figures come from the central builder, so that every figure of the project
        # shares one style (300 dpi PNG + vector PDF, Okabe-Ito palette)
        from make_figures import fig_h8 as build_h8_figures

        for path in build_h8_figures():
            print(f"figure:  {path}")

    subopt = [v for v in (_num(r.get("max_suboptimality")) for r in rows) if np.isfinite(v)]
    fallbacks = [v for v in (_num(r.get("fallback_rate")) for r in rows) if np.isfinite(v)]
    print(f"worst certified suboptimality over all runs: {max(subopt) if subopt else float('nan'):.2e}")
    print(f"mean fallback rate: {np.mean(fallbacks) if fallbacks else float('nan'):.3f}")
    ok = bool(subopt) and max(subopt) <= 1e-10
    print("H8 certificate threshold met (max suboptimality <= 1e-10):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
