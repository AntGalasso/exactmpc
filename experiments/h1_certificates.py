"""H1: the KKT certificate holds on every instance of the sampled set.

Claim (docs/hypotheses.md): for the condensed MPC QP, the exact solver returns a point
whose primal violation, dual violation, stationarity residual, complementarity residual and
relative duality gap are all <= 1e-9 -- on *all* samples, not on average.

What is measured
----------------
* each sample is solved exactly, in float64, and its five KKT residuals are recorded
  (``results/data/h1_certificates.csv``, one row per sample);
* a subset is re-solved independently with SLSQP and the objective values are compared
  (``v_slsqp``, ``rel_gap_slsqp`` columns);
* ``results/figures/h1_certificates.{png,pdf}`` shows the residual distributions.

Scaling: the input weight is set relative to ``sigma_max(M)^2`` (so ``cond(P)`` is
controlled by ``--w3-rel``) and the limits are placed at quantiles of the unconstrained
solution, so limits are active in a sizeable fraction of the samples. Without this the
placeholder feed drive (tiny prediction matrix at Ts = 1 ms) gives a trivial or badly
scaled problem.

PLACEHOLDER PLANT. ``exactmpc.models`` contains no measured CNC model: ``feed_drive``,
``dual_drive`` and ``double_integrator`` are all placeholders (see the module docstring of
``src/exactmpc/models/plants.py``). There is no ``src/exactmpc/plants/`` package. The
``feed_drive`` and ``double_integrator`` variants below are therefore the only two plants
that exist in the repository, and both are reported.

Run
---
    python experiments/h1_certificates.py --samples 2000 --f 20 --w3-rel 1e-6
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import paper_style  # noqa: E402

from exactmpc.baselines import solve_slsqp  # noqa: E402
from exactmpc.eval import certificate_summary  # noqa: E402
from exactmpc.exact import ExactQP  # noqa: E402
from exactmpc.models import double_integrator, feed_drive  # noqa: E402
from exactmpc.mpc import CondensedMPC, Limits  # noqa: E402


def _setup(plant_name: str, f: int, w3_rel: float, seed: int, n_samples: int):
    """Plant, calibrated MPC (limits at quantiles of the free optimum) and theta samples."""
    rng = np.random.default_rng(seed)
    if plant_name == "feed_drive":
        plant = feed_drive()
        probe = CondensedMPC(plant, f, w4=1.0, w3=0.0)
        w3 = w3_rel * np.linalg.norm(probe.M, 2) ** 2
        free = CondensedMPC(plant, f, w4=1.0, w3=w3)
        x = rng.standard_normal((plant.nx, n_samples)) * np.array([[1e-3], [1e-2]])
        r = np.repeat(rng.standard_normal((1, n_samples)) * 1e-2, f, axis=0)
        theta = free.theta(x, r)
        q, _ = free.qh(theta)
        ustar = -np.linalg.solve(free.P, q)
        zN = (free.O @ x + free.M @ ustar)[-1]
        u_max = float(np.quantile(np.abs(ustar[0]), 0.7))
        z_hi = float(np.quantile(zN, 0.8))
        mpc = CondensedMPC(plant, f, w4=1.0, w3=w3,
                           limits=Limits(u_max=u_max, u_steps=(0,), z_hi=z_hi, z_steps=(f,)))
    else:
        plant = double_integrator()
        f = min(f, 10)
        mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                           limits=Limits(u_max=2.0, u_steps=(0,), z_hi=1.0, z_steps=(3, f)))
        x = rng.standard_normal((plant.nx, n_samples)) * 0.3
        r = rng.standard_normal((f, n_samples)) * 0.3
        theta = mpc.theta(x, r)
    return plant, mpc, theta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H1: certificate on all sampled instances")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--f", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--w3-rel", type=float, default=1e-6,
                    help="input weight relative to sigma_max(M)^2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", type=int, default=-1,
                    help="samples re-solved with SLSQP (-1 = all of them)")
    ap.add_argument("--plants", nargs="+", default=["feed_drive", "double_integrator"])
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)

    if a.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2

    data_dir = os.path.join(a.outdir, "data")
    fig_dir = os.path.join(a.outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    rows = []
    summary = {}
    for plant_name in a.plants:
        plant, mpc, theta = _setup(plant_name, a.f, a.w3_rel, a.seed, a.samples)
        qp = ExactQP(mpc.P, mpc.G, tol=a.tol)
        q, h = mpc.qh(theta)
        n_samples = theta.shape[1]

        t0 = time.perf_counter()
        res = qp.solve(q, h)
        dt = time.perf_counter() - t0
        s = certificate_summary(res)

        f_ex = np.full(n_samples, np.nan)
        f_ref = np.full(n_samples, np.nan)
        for b in range(n_samples):
            if res.found[b]:
                f_ex[b] = 0.5 * res.u[:, b] @ mpc.P @ res.u[:, b] + q[:, b] @ res.u[:, b]
        n_check = n_samples if a.check < 0 else min(a.check, n_samples)
        for b in range(n_check):
            if not res.found[b]:
                continue
            _, f_ref[b], _ = solve_slsqp(mpc.P, q[:, b], mpc.G, h[:, b])
        rel = (f_ex - f_ref) / np.where(np.abs(f_ref) > 0, np.abs(f_ref), np.nan)

        for b in range(n_samples):
            rows.append({
                "plant": plant_name,
                "sample_idx": b,
                "seed": a.seed,
                "kappa": int(mpc.kappa),
                "n": int(mpc.n),
                "cond_P": float(np.linalg.cond(mpc.P)),
                "found": int(bool(res.found[b])),
                "n_active": int(res.active[:, b].sum()),
                "price": float(res.price[b]) if res.found[b] else float("nan"),
                "primal": float(res.primal_violation[b]),
                "dual": float(res.dual_violation[b]),
                "stationarity": float(res.stationarity[b]),
                "complementarity": float(res.complementarity[b]),
                "rel_gap": float(res.gap[b]),
                "v_exact": float(f_ex[b]),
                "v_slsqp": float(f_ref[b]),
                "rel_gap_slsqp": float(rel[b]),
            })

        summary[plant_name] = {
            "plant": plant_name, "f": int(mpc.f), "n": int(mpc.n), "kappa": int(mpc.kappa),
            "samples": n_samples, "found": int(s["found"]),
            "solve_s": float(dt), "us_per_sample": 1e6 * dt / max(1, n_samples),
            "cond_P": float(np.linalg.cond(mpc.P)),
            "primal_max": s["primal_violation_max"],
            "dual_max": s["dual_violation_max"],
            "stationarity_max": s["stationarity_max"],
            "complementarity_max": s["complementarity_max"],
            "rel_gap_max": s["relative_gap_max"],
            "distinct_active_sets": int(s["distinct_active_sets"]),
            "active_fraction": float(np.mean(res.active.any(axis=0))),
            "slsqp_checked": int(np.isfinite(rel).sum()),
            "rel_gap_slsqp_max": float(np.nanmax(rel)) if np.isfinite(rel).any() else float("nan"),
        }
        print(f"plant={plant_name} f={mpc.f} n={mpc.n} kappa={mpc.kappa} "
              f"candidates={qp.n_candidates} cond(P)={summary[plant_name]['cond_P']:.2e}")
        print(f"  solved {n_samples} states in {1e3 * dt:.1f} ms "
              f"({1e6 * dt / n_samples:.1f} us/state, one CPU core, NumPy/Python)")
        for k in ("found", "primal_violation_max", "dual_violation_max", "complementarity_max",
                  "stationarity_max", "relative_gap_max", "distinct_active_sets"):
            print(f"  {k}: {s[k]}")
        print(f"  samples with at least one active limit: "
              f"{int(res.active.any(axis=0).sum())}/{n_samples}")
        if np.isfinite(rel).any():
            print(f"  (V_exact - V_SLSQP)/|V_SLSQP| over {int(np.isfinite(rel).sum())} samples: "
                  f"max {np.nanmax(rel):.2e}, min {np.nanmin(rel):.2e}")

    fields = ["plant", "sample_idx", "seed", "kappa", "n", "cond_P", "found", "n_active",
              "price", "primal", "dual", "stationarity", "complementarity", "rel_gap",
              "v_exact", "v_slsqp", "rel_gap_slsqp"]
    csv_path = os.path.join(data_dir, "h1_certificates.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    sum_path = os.path.join(data_dir, "h1_certificates_summary.csv")
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(summary.values())).keys()))
        w.writeheader()
        for row in summary.values():
            w.writerow(row)

    # ---- figure ----------------------------------------------------------------
    fig, axes = paper_style.figure(figsize=(9.6, 3.4), nrows=1, ncols=3)
    residuals = [("primal", "primal violation"), ("stationarity", "stationarity residual"),
                 ("rel_gap", "relative duality gap")]
    for ax, (key, label) in zip(axes, residuals):
        for i, (plant_name, s) in enumerate(summary.items()):
            vals = [r[key] for r in rows if r["plant"] == plant_name]
            vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
            if vals.size == 0:
                continue
            vals = np.maximum(vals, 1e-18)
            data = np.sort(vals)
            ax.plot(data, np.arange(1, data.size + 1) / data.size,
                    color=paper_style.PALETTE[i], marker=paper_style.MARKERS[i],
                    markevery=max(1, data.size // 12), label=plant_name)
        ax.axvline(1e-9, color=paper_style.BLACK, ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("empirical CDF")
        ax.set_title(f"{label} (dashed: 1e-9)")
        ax.set_xlim(1e-18, 1e-4)
    axes[0].legend(loc="lower right")
    paper_style.save(fig, os.path.join(fig_dir, "h1_certificates"))

    h1_ok = all(v["found"] == v["samples"] for v in summary.values()) and all(
        max(v["primal_max"], v["dual_max"], v["stationarity_max"], v["complementarity_max"],
            v["rel_gap_max"]) <= 1e-9 for v in summary.values())
    print(f"csv: {csv_path}")
    print("H1 threshold met on this run:", h1_ok)
    return 0 if h1_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
