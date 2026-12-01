"""Publication figures that are rebuilt from the result CSVs alone.

H1, H2, H3 and H7 emit their own figure inside the experiment (through the same
``paper_style`` module), because they need in-memory arrays that are not stored in the
CSV. Every other figure of the paper is built here, from the CSV only, so it can be
regenerated without re-running any experiment:

    results/figures/h4_safety_by_construction.{png,pdf}
    results/figures/h5_singular_case.{png,pdf}
    results/figures/h6_pruning.{png,pdf}
    results/figures/h8_scaling_laws.{png,pdf}
    results/figures/h8_speedup.{png,pdf}

All figures are 300 dpi PNG plus vector PDF, colourblind-safe (Okabe-Ito), with units on
the axes, a light grid and ``tight_layout``.

Run
---
    python scripts/make_figures.py
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import paper_style  # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIGS = os.path.join(ROOT, "results", "figures")


def read_csv(name: str) -> list[dict]:
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run the corresponding experiment first")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([float(r[key]) for r in rows], dtype=float)


# --------------------------------------------------------------------------------------
def fig_h4() -> str:
    rows = read_csv("h4_safety_by_construction.csv")
    n_active = col(rows, "n_active_exact")
    exact = col(rows, "exact_violates")
    naive = col(rows, "naive_violates")
    n = len(rows)

    fig, axes = paper_style.figure(figsize=(9.2, 3.5), ncols=2)
    ax = axes[0]
    bars = ax.bar(["exact solver", "unconstrained\ncontroller"], [exact.sum(), naive.sum()],
                  color=[paper_style.BLUE, paper_style.VERMILION], width=0.55)
    for rect, value in zip(bars, [exact.sum(), naive.sum()]):
        ax.annotate(f"{int(value)}/{n}", (rect.get_x() + rect.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_ylabel("samples violating a limit")
    ax.set_title("constraint violations on sampled states")
    ax.set_ylim(0, max(n * 1.12, 1))

    ax = axes[1]
    ax.hist(n_active, bins=np.arange(-0.5, n_active.max() + 1.5, 1.0), rwidth=0.8,
            color=paper_style.GREEN, alpha=0.85, edgecolor="white")
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("active constraints at the exact optimum")
    ax.set_ylabel("samples")
    ax.set_title("activity of the limits")
    return paper_style.save(fig, os.path.join(FIGS, "h4_safety_by_construction"))[0]


def fig_h5() -> str:
    rows = read_csv("h5_singular_case.csv")
    off0 = col(rows, "null_off_daqp0")
    offr = col(rows, "null_off_daqp_random")
    cost = col(rows, "cost_diff_daqp")
    finite0 = off0[np.isfinite(off0)]
    finiter = offr[np.isfinite(offr)]

    fig, axes = paper_style.figure(figsize=(9.2, 3.5), ncols=2)
    ax = axes[0]
    bins = np.logspace(np.log10(max(min(finite0.min(), finiter.min()), 1e-18)),
                       np.log10(max(finite0.max(), finiter.max()) + 1e-12), 30)
    ax.hist(finite0, bins=bins, color=paper_style.BLUE, alpha=0.7,
            label="DAQP from $u_0=0$")
    ax.hist(finiter, bins=bins, color=paper_style.VERMILION, alpha=0.7,
            label="DAQP random start")
    ax.set_xscale("log")
    ax.set_xlabel(r"distance from $u^\star$ inside the null space $\|P_{N}(u-u^\star)\|_2$")
    ax.set_ylabel("samples")
    ax.set_title("solutions on a singular Hessian")
    ax.legend(loc="best")

    ax = axes[1]
    finite_cost = cost[np.isfinite(cost)]
    bins = np.logspace(-18, -12, 35)
    ax.hist(np.maximum(finite_cost, 1e-18), bins=bins, color=paper_style.GREEN, alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel(r"cost difference to the exact solver $|c_{\rm DAQP}-c^\star|$")
    ax.set_ylabel("samples")
    ax.set_title("optimality gap of the null-space component")
    return paper_style.save(fig, os.path.join(FIGS, "h5_singular_case"))[0]


def fig_h6() -> str:
    rows = read_csv("h6_pruning.csv")
    plants = sorted({r["plant"] for r in rows})
    fig, axes = paper_style.figure(figsize=(9.2, 3.5), ncols=2)

    ax = axes[0]
    for i, plant in enumerate(plants):
        sub = [r for r in rows if r["plant"] == plant]
        kappas = sorted({int(float(r["kappa"])) for r in sub})
        frac = [float(np.mean([float(r["fraction"]) for r in sub
                               if int(float(r["kappa"])) == k])) for k in kappas]
        found = [float(np.mean([float(r["found"]) for r in sub
                                if int(float(r["kappa"])) == k])) for k in kappas]
        ax.plot(kappas, frac, color=paper_style.PALETTE[i], ls="none",
                marker=paper_style.MARKERS[i], ms=8,
                label=f"{plant}: candidates visited")
        ax.plot(kappas, found, color=paper_style.PALETTE[i], ls="none", marker="s", ms=7,
                label=f"{plant}: certified")
    ax.set_xticks([3, 4])
    ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa$ (inequality constraints)")
    ax.set_ylabel("fraction of the active-set candidates")
    ax.set_title("pruning of the exact enumeration")
    ax.legend(loc="best", fontsize=7)

    ax = axes[1]
    for i, plant in enumerate(plants):
        sub = [r for r in rows if r["plant"] == plant]
        kappas = sorted({int(float(r["kappa"])) for r in sub})
        visited = [float(np.median([float(r["visited"]) for r in sub
                                    if int(float(r["kappa"])) == k])) for k in kappas]
        ax.plot(kappas, visited, color=paper_style.PALETTE[i], ls="none",
                marker=paper_style.MARKERS[i], ms=8, label=plant)
    ax.set_xticks([3, 4])
    ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel("candidates evaluated (median per instance)")
    ax.set_title("absolute work per solve")
    ax.legend(loc="best", fontsize=7)
    return paper_style.save(fig, os.path.join(FIGS, "h6_pruning"))[0]


def fig_h8() -> list[str]:
    rows = read_csv("h8_scaling_samples.csv")
    for r in rows:  # numeric fields coming back as strings
        for key in list(r):
            try:
                r[key] = float(r[key])
            except (TypeError, ValueError):
                pass
    archs = sorted({str(r["arch"]) for r in rows})
    kappas = sorted({int(r["kappa"]) for r in rows})
    made: list[str] = []

    # ---- scaling laws: hit rate and fallback per architecture and kappa
    fig, axes = paper_style.figure(figsize=(9.2, 3.5), ncols=2)
    ax = axes[0]
    xs = np.arange(len(archs) * len(kappas))
    labels = [f"{a}\n$\\kappa$={k}" for k in kappas for a in archs]
    topk, fallback = [], []
    for k in kappas:
        for a in archs:
            sel = [r for r in rows if str(r["arch"]) == a and int(r["kappa"]) == k]
            topk.append(float(np.mean([r["topk_hit_rate"] for r in sel])) if sel
                        else float("nan"))
            fallback.append(float(np.mean([r["fallback_rate"] for r in sel])) if sel
                            else float("nan"))
    ax.bar(xs - 0.2, topk, 0.4, label="top-$K$ hit rate", color=paper_style.BLUE)
    ax.bar(xs + 0.2, fallback, 0.4, label="exact fallback rate",
           color=paper_style.VERMILION)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("architecture and constraint count")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("detector quality (measured, not assumed)")
    ax.legend(loc="upper left")

    # ---- latency vs kappa, one line per solver
    ax = axes[1]
    series = [("ngeo_p50_ms", "NGEO (certified)"), ("osqp_p50_ms", "OSQP"),
              ("daqp_p50_ms", "DAQP"), ("clarabel_p50_ms", "Clarabel")]
    for i, (key, label) in enumerate(series):
        xs_k, ys = [], []
        for k in kappas:
            vals = [r[key] for r in rows if int(r["kappa"]) == k and np.isfinite(r[key])]
            if vals:
                xs_k.append(k)
                ys.append(float(np.median(vals)))
        if xs_k:
            ax.plot(xs_k, ys, color=paper_style.PALETTE[i], marker=paper_style.MARKERS[i],
                    label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa$ (inequality constraints)")
    ax.set_ylabel("solve latency $t_{50}$ (ms)")
    ax.set_title("certified solve latency")
    ax.legend(loc="best")
    made.append(paper_style.save(fig, os.path.join(FIGS, "h8_scaling_laws"))[0])

    # ---- speedup against the standard solvers
    fig, axes = paper_style.figure(figsize=(7.2, 3.6))
    ax = axes
    width = 0.8 / max(1, len(kappas))
    for i, k in enumerate(kappas):
        vals = {name: [] for name in ("osqp", "daqp", "clarabel")}
        for name in vals:
            for r in rows:
                if int(r["kappa"]) == k and np.isfinite(r.get(f"speedup_vs_{name}", np.nan)):
                    vals[name].append(r[f"speedup_vs_{name}"])
        pos = np.arange(3) + (i - (len(kappas) - 1) / 2) * width
        ax.bar(pos, [float(np.median(v)) if v else float("nan") for v in vals.values()],
               width * 0.92, color=paper_style.PALETTE[i], label=f"$\\kappa$={k}")
    ax.axhline(1.0, color=paper_style.BLACK, ls="--", lw=0.8)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["vs OSQP", "vs DAQP", "vs Clarabel"])
    ax.set_yscale("log")
    ax.set_ylabel("speedup (baseline $t_{50}$ / NGEO $t_{50}$)")
    ax.set_title("certified speedup over standard QP solvers")
    ax.legend(loc="lower right")
    made.append(paper_style.save(fig, os.path.join(FIGS, "h8_speedup"))[0])
    return made


def main() -> int:
    os.makedirs(FIGS, exist_ok=True)
    builders = [("h4", fig_h4), ("h5", fig_h5), ("h6", fig_h6), ("h8", fig_h8)]
    failed = 0
    for name, fn in builders:
        try:
            out = fn()
            paths = out if isinstance(out, list) else [out]
            for p in paths:
                print(f"figure {name}: {os.path.relpath(p, ROOT)}")
        except SystemExit as exc:
            print(f"figure {name}: SKIPPED ({exc})", file=sys.stderr)
            failed += 1
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
