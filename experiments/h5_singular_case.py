"""H5: Singular Hessian: initialisation dependence.

Compares the exact singular (minimum-norm) solver with warm-started DAQP/OSQP on the
dual-drive plant (singular Hessian), measuring null-space dependence on initialisation.

Well-posedness (why the units and the limits changed)
-----------------------------------------------------
The dual drive has two collinear input columns, so with zero input weight the condensed
Hessian P = 2 M' W4 M is singular (rank f, not 2f) and the minimiser is unique only
modulo null(M). That singularity is the object of H5 and is preserved here. Two things
made the earlier instance ill-conditioned rather than singular:

* units. At the raw sampling time Ts = 1e-3 the discrete input map is O(Ts^2) ~ 1e-6
  while the states are O(1), so P ~ 1e-14..1e-10 and the minimiser sat at |u| ~ 1e5 with
  a cost flat to ~1e-10: every residual is then dominated by rounding, not by the method.
  The plant is therefore nondimensionalised by measuring time in sampling intervals
  (Ts = 1, mass and gain 1, damping 0.5 per sampling interval), which makes C B ~ 0.2 and
  the optimal input O(1).
* limits. Only step 0 was bounded, so the feasible set was unbounded in the other 2(f-1)
  directions. All input steps are bounded here (u_steps = 0..f-1), which makes the
  feasible set compact and the minimum-norm representative a well-defined O(1) point,
  while the flat directions of P remain free at the optimum.

Nothing else changes: same plant family, same zero input weight (P singular), same
horizon, same egress constraint at z_f.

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

# Nondimensional plant: time in sampling intervals (Ts = 1), so the sampled input map is O(1).
ND_TS = 1.0
F = 4
# State/reference amplitude in the nondimensional units.
AMP = 0.1
# |u_k| <= U_MAX at every step of the horizon (box) and z_f <= Z_HI (egress).
U_MAX = 1.0
Z_HI = 0.05
# A null-space offset or warm-start spread below this fraction of ||u_exact|| is immaterial:
# it is the rounding level of the certificate, not a difference between the methods.
REL_TOL = 1e-3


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

    plant = dual_drive(Ts=ND_TS)
    f = F
    mpc = CondensedMPC(plant, f, w4=1.0, w3=0.0,
                        limits=Limits(u_max=U_MAX, u_steps=tuple(range(f)),
                                      z_hi=Z_HI, z_steps=(f,)))
    P = mpc.P
    G = mpc.G
    n = P.shape[0]
    qp_singular = ExactSingularQP(P, G)
    N = qp_singular.N

    n_samples = int(args.samples)
    x = rng.standard_normal((plant.nx, n_samples)) * AMP
    r = rng.standard_normal((f, n_samples)) * AMP
    theta = mpc.theta(x, r)
    q_all, h_all = mpc.qh(theta)
    # batched over samples: same result as one solve per sample, without re-enumerating
    # the candidates 200 times
    res_all = qp_singular.solve(q_all, h_all)

    rows = []
    null_off0_list = []
    null_off_rand_list = []
    warm_sens_rel_list = []
    u_norms = []
    daqp_solved = 0
    osqp_solved = 0
    found_exact_count = 0
    sensitive_count = 0
    worst = {"pv": 0.0, "dv": 0.0, "stat": 0.0, "comp": 0.0}

    for b in range(n_samples):
        q = q_all[:, b]
        h = h_all[:, b]

        found_ex = bool(res_all.found[b])
        u_exact = res_all.u[:, b].copy() if found_ex else np.full(n, np.nan)
        if found_ex:
            found_exact_count += 1
            u_norms.append(float(np.linalg.norm(u_exact)))
            worst["pv"] = max(worst["pv"], float(res_all.primal_violation[b]))
            worst["dv"] = max(worst["dv"], float(res_all.dual_violation[b]))
            worst["stat"] = max(worst["stat"], float(res_all.stationarity[b]))
            worst["comp"] = max(worst["comp"], float(res_all.complementarity[b]))
        n_active_ex = int(res_all.active[:, b].sum()) if found_ex else 0

        # DAQP x0=zeros
        x0_zero = np.zeros(n)
        try:
            u_d0, _, _, st_d0 = solve_daqp(P, q, G, h, x0=x0_zero)
        except Exception as exc:
            u_d0 = np.full(n, np.nan)
            st_d0 = f"error: {exc}"
        # DAQP x0=random
        x0_rand = rng.standard_normal(n) * AMP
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

        # null-space offset of each DAQP point from the exact minimum-norm point
        if found_ex and st_d0 == "solved":
            null_off0 = float(np.linalg.norm(N.T @ (u_d0 - u_exact)))
        else:
            null_off0 = float("nan")
        if found_ex and st_d1 == "solved":
            null_off_rand = float(np.linalg.norm(N.T @ (u_d1 - u_exact)))
        else:
            null_off_rand = float("nan")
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

        if np.isfinite(null_off0):
            null_off0_list.append(null_off0)
        if np.isfinite(null_off_rand):
            null_off_rand_list.append(null_off_rand)
        if np.isfinite(warm_sens):
            scale = max(float(np.linalg.norm(u_exact)), 1e-12) if found_ex else 1.0
            warm_sens_rel = warm_sens / scale
            warm_sens_rel_list.append(warm_sens_rel)
            if warm_sens_rel > REL_TOL:
                sensitive_count += 1

        rows.append({
            "sample_idx": b,
            "found_exact": int(found_ex),
            "daqp_status": st_d0,
            "osqp_status": st_osqp,
            "u_norm_exact": float(np.linalg.norm(u_exact)) if found_ex else float("nan"),
            "null_off_daqp0": null_off0,
            "null_off_daqp_random": null_off_rand,
            "cost_diff_daqp": cost_diff,
            "warmstart_sens": warm_sens,
            "n_active_exact": n_active_ex,
            "pv_exact": float(res_all.primal_violation[b]) if found_ex else float("nan"),
            "dv_exact": float(res_all.dual_violation[b]) if found_ex else float("nan"),
            "stat_exact": float(res_all.stationarity[b]) if found_ex else float("nan"),
            "comp_exact": float(res_all.complementarity[b]) if found_ex else float("nan"),
        })

    # output
    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "h5_singular_case.csv")
    fieldnames = ["sample_idx", "found_exact", "daqp_status", "osqp_status",
                  "u_norm_exact", "null_off_daqp0", "null_off_daqp_random",
                  "cost_diff_daqp", "warmstart_sens", "n_active_exact",
                  "pv_exact", "dv_exact", "stat_exact", "comp_exact"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    abs_null0 = float(np.nanmedian(null_off0_list)) if null_off0_list else float("nan")
    abs_null_rand = float(np.nanmedian(null_off_rand_list)) if null_off_rand_list else float("nan")
    u_med = float(np.median(u_norms)) if u_norms else float("nan")
    u_max = float(np.max(u_norms)) if u_norms else float("nan")
    rel_null = abs_null_rand / max(u_med, 1e-12) if np.isfinite(abs_null_rand) else float("nan")
    warm_med = float(np.nanmedian(warm_sens_rel_list)) if warm_sens_rel_list else float("nan")
    frac_sens = (sensitive_count / len(warm_sens_rel_list)) if warm_sens_rel_list else 0.0
    print(f"samples={n_samples} found_exact={found_exact_count}/{n_samples} "
          f"daqp_solved={daqp_solved} osqp_solved={osqp_solved} "
          f"(dim n={n}, kappa={G.shape[0]} rows: {2 * f} box + 1 egress)")
    print(f"KKT max over certified samples: primal={worst['pv']:.2e} dual={worst['dv']:.2e} "
          f"stationarity={worst['stat']:.2e} complementarity={worst['comp']:.2e} "
          f"(tolerance 1e-10)")
    print(f"input norm ||u_exact||: median={u_med:.3f} max={u_max:.3f} "
          f"(each step bounded by {U_MAX})")
    print(f"null-space offset ||N'(u_daqp - u_exact)||: x0=0 median={abs_null0:.2e} "
          f"x0=random median={abs_null_rand:.2e} (relative to ||u_exact||: {rel_null:.2e})")
    print(f"warm-start spread ||u(x0_rand) - u(x0=0)|| / ||u_exact||: median={warm_med:.2e} "
          f"fraction above {REL_TOL:g}={frac_sens:.3f}")
    verdict = "SUPPORT" if (np.isfinite(rel_null) and (rel_null > REL_TOL or frac_sens > 0.1)) else "KILL"
    print(f"H5 verdict: {verdict}")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            nd = [r["null_off_daqp_random"] for r in rows if np.isfinite(r["null_off_daqp_random"])]
            ws = [r["warmstart_sens"] for r in rows if np.isfinite(r["warmstart_sens"])]
            axes[0].hist(nd, bins=30, alpha=0.75)
            axes[0].set_title("null-space offset, random x0")
            axes[0].set_xlabel("||N^T(u_daqp - u_exact)||")
            axes[1].hist(ws, bins=30, alpha=0.75)
            axes[1].set_title("warmstart_sens")
            axes[1].set_xlabel("||u_daqp(x0_rand) - u_daqp(x0=0)||")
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
