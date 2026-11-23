"""H5: Singular Hessian: initialisation dependence.

Compares the exact singular (minimum-norm) solver with warm-started DAQP/OSQP
on the dual-drive plant (singular Hessian), measuring null-space dependence
on initialisation.

Run:  PYTHONPATH=src python experiments/h5_singular_case.py --samples 100 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.baselines import solve_daqp, solve_osqp
from exactmpc.exact.singular import ExactSingularQP, solve_exact_singular
from exactmpc.models import dual_drive
from exactmpc.mpc import CondensedMPC, Limits


def _cost(P, q, u):
    if np.any(np.isnan(u)):
        return float("nan")
    return float(0.5 * (u @ P @ u) + q @ u)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H5: singular case experiment")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)

    plant = dual_drive()
    f = 4
    mpc = CondensedMPC(plant, f, w4=1.0, w3=0.0,
                        limits=Limits(u_max=1.0, u_steps=(0,), z_hi=0.5, z_steps=(4,)))
    P = mpc.P
    G = mpc.G
    n = P.shape[0]
    qp_singular = ExactSingularQP(P, G)

    n_samples = int(args.samples)
    x = rng.standard_normal((plant.nx, n_samples)) * 1e-2
    r = rng.standard_normal((f, n_samples)) * 1e-2
    theta = mpc.theta(x, r)

    rows = []
    null_diffs = []
    warm_sens_list = []
    daqp_solved = 0
    osqp_solved = 0
    found_exact_count = 0
    sensitive_count = 0

    for b in range(n_samples):
        th = theta[:, b]
        q, h = mpc.qh(th[:, None])
        q = q.ravel()
        h = h.ravel()

        res_ex = qp_singular.solve(q[:, None], h[:, None])
        found_ex = bool(res_ex.found[0])
        u_exact = res_ex.u[:, 0].copy() if found_ex else np.full(n, np.nan)
        if found_ex:
            found_exact_count += 1
        n_active_ex = int(res_ex.active[:, 0].sum()) if found_ex else 0

        N = qp_singular.N

        # DAQP x0=zeros
        x0_zero = np.zeros(n)
        try:
            u_d0, _, _, st_d0 = solve_daqp(P, q, G, h, x0=x0_zero)
        except Exception as exc:
            u_d0 = np.full(n, np.nan)
            st_d0 = f"error: {exc}"
        # DAQP x0=random
        x0_rand = rng.standard_normal(n)
        try:
            u_d1, _, _, st_d1 = solve_daqp(P, q, G, h, x0=x0_rand)
        except Exception as exc:
            u_d1 = np.full(n, np.nan)
            st_d1 = f"error: {exc}"

        if st_d0 == "solved":
            daqp_solved += 1

        # OSQP x0=zeros
        try:
            u_osqp, _, _, st_osqp = solve_osqp(P, q, G, h, x0=x0_zero)
        except Exception as exc:
            u_osqp = np.full(n, np.nan)
            st_osqp = f"error: {exc}"
        if st_osqp == "solved":
            osqp_solved += 1

        # null diff daqp
        if found_ex and st_d0 == "solved":
            diff = u_d0 - u_exact
            null_diff = float(np.linalg.norm(N.T @ diff))
        else:
            null_diff = float("nan")
        # cost diff
        if found_ex and st_d0 == "solved":
            cost_diff = _cost(P, q, u_d0) - _cost(P, q, u_exact)
        else:
            cost_diff = float("nan")
        # warmstart sens
        if st_d0 == "solved" and st_d1 == "solved":
            warm_sens = float(np.linalg.norm(u_d1 - u_d0))
        else:
            warm_sens = float("nan")

        if np.isfinite(null_diff):
            null_diffs.append(null_diff)
        if np.isfinite(warm_sens):
            warm_sens_list.append(warm_sens)
            if warm_sens > 1e-8:
                sensitive_count += 1

        rows.append({
            "sample_idx": b,
            "found_exact": int(found_ex),
            "daqp_status": st_d0,
            "osqp_status": st_osqp,
            "null_diff_daqp": null_diff,
            "cost_diff_daqp": cost_diff,
            "warmstart_sens": warm_sens,
            "n_active_exact": n_active_ex,
        })

    # output
    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "h5_singular_case.csv")
    fieldnames = ["sample_idx", "found_exact", "daqp_status", "osqp_status",
                  "null_diff_daqp", "cost_diff_daqp", "warmstart_sens", "n_active_exact"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    null_mean = float(np.nanmean(null_diffs)) if null_diffs else float("nan")
    frac_sens = (sensitive_count / len(warm_sens_list)) if warm_sens_list else 0.0
    print(f"samples={n_samples} found_exact={found_exact_count} daqp_solved={daqp_solved} osqp_solved={osqp_solved}")
    print(f"null_diff mean={null_mean:.3e} frac warm-start sensitive={frac_sens:.3f}")
    verdict = "SUPPORT" if (np.isfinite(null_mean) and (null_mean > 1e-6 or frac_sens > 0.1)) else "KILL"
    print(f"H5 verdict: {verdict}")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            nd = [r["null_diff_daqp"] for r in rows if np.isfinite(r["null_diff_daqp"])]
            ws = [r["warmstart_sens"] for r in rows if np.isfinite(r["warmstart_sens"])]
            axes[0].hist(nd, bins=30, alpha=0.75)
            axes[0].set_title("null_diff_daqp")
            axes[0].set_xlabel("||N^T(u_daqp0-u_exact)||")
            axes[1].hist(ws, bins=30, alpha=0.75)
            axes[1].set_title("warmstart_sens")
            axes[1].set_xlabel("||u_daqp1-u_daqp0||")
            fig.tight_layout()
            fig_path = os.path.join(fig_dir, "h5_singular_case.png")
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
        except ImportError:
            print("Warning: matplotlib not available; skipping plot", file=sys.stderr)
        except Exception as exc:
            print(f"Warning: plot failed (non-fatal): {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY