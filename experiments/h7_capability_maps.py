"""H7: Capability maps match finite-difference re-solves.

Verifies that the price Delta(theta) and its gradient (envelope theorem) agree
with finite-difference re-solves, and identifies the binding constraint.

Run:  PYTHONPATH=src python experiments/h7_capability_maps.py --samples 200 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.exact.price import price_gradient
from exactmpc.exact.solver import ExactQP
from exactmpc.models import double_integrator, feed_drive
from exactmpc.mpc import CondensedMPC, Limits


def _build_mpc(plant_name):
    if plant_name == "feed_drive":
        from exactmpc.models import feed_drive as fd
        plant = fd()
        f = 20
        mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                           limits=Limits(u_max=1.0, u_steps=(0,), z_hi=1.0, z_steps=(f,)))
        scale_x = 1e-2
        scale_r = 1e-2
    else:
        plant = double_integrator()
        f = 6
        mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                           limits=Limits(u_max=2.0, u_steps=(0,), z_hi=1.0, z_steps=(3, 6)))
        scale_x = 0.1
        scale_r = 0.1
    return mpc, scale_x, scale_r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H7: capability maps experiment")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant", choices=["double_integrator", "feed_drive"],
                    default="double_integrator")
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)
    mpc, scale_x, scale_r = _build_mpc(args.plant)

    nx = mpc.plant.nx
    f = mpc.f
    n_samples = int(args.samples)

    x = rng.standard_normal((nx, n_samples)) * scale_x
    r = rng.standard_normal((f, n_samples)) * scale_r
    theta = mpc.theta(x, r)  # (theta_dim, B)
    B = theta.shape[1]
    theta_dim = theta.shape[0]

    q0, h0 = mpc.qh(theta)  # q (n,B), h (kappa,B)
    qp = ExactQP(mpc.P, mpc.G)
    res = qp.solve(q0, h0)

    grad_analytic = price_gradient(qp, res, mpc.Qth, mpc.Hth)  # (theta_dim, B)

    # finite differences
    grad_fd = np.full((theta_dim, B), np.nan, dtype=np.float64)
    price_plus_arr = None
    for i in range(theta_dim):
        th_p = theta.copy()
        th_m = theta.copy()
        th_p[i] += args.eps
        th_m[i] -= args.eps
        qp_p, hp = mpc.qh(th_p)
        qp_m, hm = mpc.qh(th_m)
        rp = qp.solve(qp_p, hp)
        rm = qp.solve(qp_m, hm)
        pp = rp.price
        pm = rm.price
        grad_fd[i] = (pp - pm) / (2.0 * args.eps)

    # binding constraint + n_active
    nu = res.nu  # (kappa, B)
    active = res.active  # (kappa, B) bool
    n_active = active.sum(axis=0)
    binding = np.full(B, -1, dtype=int)
    for b in range(B):
        if not res.found[b]:
            continue
        if n_active[b] == 0:
            binding[b] = -1
            continue
        # active with max multiplier
        idxs = np.where(active[:, b])[0]
        if len(idxs) == 0:
            binding[b] = -1
        else:
            binding[b] = int(idxs[np.argmax(nu[idxs, b])])

    # max abs error per sample
    err = np.abs(grad_analytic - grad_fd)  # (theta_dim, B)
    grad_max_abs_error = np.nanmax(err, axis=0)
    # where not found, nan
    grad_max_abs_error = np.where(res.found, grad_max_abs_error, np.nan)

    # output dirs
    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "h7_capability_maps.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_idx", "price", "n_active", "binding_constraint", "grad_max_abs_error"])
        for b in range(B):
            writer.writerow([
                b,
                float(res.price[b]) if res.found[b] else float("nan"),
                int(n_active[b]),
                int(binding[b]),
                float(grad_max_abs_error[b]),
            ])

    # summary
    valid = res.found
    errs_valid = grad_max_abs_error[valid]
    mean_err = float(np.nanmean(errs_valid)) if errs_valid.size else float("nan")
    median_err = float(np.nanmedian(errs_valid)) if errs_valid.size else float("nan")
    max_err = float(np.nanmax(errs_valid)) if errs_valid.size else float("nan")
    print(f"plant={args.plant} samples={B} found={int(valid.sum())} eps={args.eps}")
    print(f"grad error: mean={mean_err:.3e} median={median_err:.3e} max={max_err:.3e}")
    verdict = "SUPPORT" if (np.isfinite(mean_err) and mean_err <= 1e-6) else "KILL"
    print(f"H7 verdict: {verdict}")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            ax = axes[0]
            ax.scatter(n_active[valid], errs_valid, alpha=0.6, s=12)
            ax.set_xlabel("n_active")
            ax.set_ylabel("grad max abs error")
            ax.set_yscale("log")
            ax.set_title("error vs n_active")
            ax2 = axes[1]
            ax2.hist(errs_valid, bins=30, alpha=0.75)
            ax2.set_xlabel("grad max abs error")
            ax2.set_ylabel("count")
            ax2.set_title("error histogram")
            fig.tight_layout()
            fig_path = os.path.join(fig_dir, "h7_capability_maps.png")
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