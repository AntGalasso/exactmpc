"""H7: the price gradient of the capability map matches finite-difference re-solves.

The capability map is Delta(theta), the price of the constraints (the extra cost of the
active limits over the unconstrained optimum). Its derivative is given in closed form by
the envelope theorem,

    dDelta/dtheta = -(G P^{-1} Qth + Hth)' nu,

and this experiment checks that expression against a central-difference re-solve of the
whole QP for every parameter direction, on every sample.

Limits are *calibrated* on the unconstrained optimum: ``u_max`` and ``z_hi`` are set at
quantiles of ``|u*|`` and of the terminal output of the free solution, so a controlled
fraction of the samples has a binding constraint. With fixed, loose limits the price is
identically zero on almost all samples and the gradient check is vacuous -- that was the
defect of the earlier version of this experiment.

Outputs
-------
``results/data/h7_capability_maps.csv``  one row per sample
``results/data/h7_capability_maps_summary.csv``
``results/figures/h7_capability_maps.{png,pdf}``

Run
---
    python experiments/h7_capability_maps.py --samples 300 --quantile 0.6
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import paper_style  # noqa: E402

from exactmpc.exact.price import price_gradient  # noqa: E402
from exactmpc.exact.solver import ExactQP  # noqa: E402
from exactmpc.models import double_integrator, feed_drive  # noqa: E402
from exactmpc.mpc import CondensedMPC, Limits  # noqa: E402


def calibrated_mpc(plant_name: str, theta: np.ndarray, quantile: float):
    """MPC whose limits sit at ``quantile`` of the free optimum, so limits do bind."""
    if plant_name == "feed_drive":
        plant, f, w3 = feed_drive(), 20, 1e-2
    else:
        plant, f, w3 = double_integrator(), 6, 1e-2
    free = CondensedMPC(plant, f, w4=1.0, w3=w3)
    q, _ = free.qh(theta)
    ustar = -np.linalg.solve(free.P, q)
    zN = (free.O @ theta[: free.nx] + free.M @ ustar)[-1]
    u_max = float(np.quantile(np.abs(ustar[0]), quantile))
    z_hi = float(np.quantile(zN, quantile))
    mpc = CondensedMPC(plant, f, w4=1.0, w3=w3,
                       limits=Limits(u_max=u_max, u_steps=(0,), z_hi=z_hi, z_steps=(f,)))
    return mpc, u_max, z_hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H7: capability map and its gradient")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant", choices=["double_integrator", "feed_drive"],
                    default="double_integrator")
    ap.add_argument("--quantile", type=float, default=0.6,
                    help="limits are placed at this quantile of the free optimum")
    ap.add_argument("--eps", type=float, default=1e-6, help="central-difference step")
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)

    if a.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2
    if not 0.0 < a.quantile < 1.0:
        print("error: --quantile must be in (0, 1)", file=sys.stderr)
        return 2

    rng = np.random.default_rng(a.seed)
    # theta is drawn in the same box the calibration uses
    nx, f = (2, 20) if a.plant == "feed_drive" else (2, 6)
    scale = 1e-2 if a.plant == "feed_drive" else 0.3
    x = rng.standard_normal((nx, a.samples)) * scale
    r = rng.standard_normal((f, a.samples)) * scale

    probe = CondensedMPC(feed_drive() if a.plant == "feed_drive" else double_integrator(),
                         f, w4=1.0, w3=1e-2)
    theta = probe.theta(x, r)
    mpc, u_max, z_hi = calibrated_mpc(a.plant, theta, a.quantile)

    q0, h0 = mpc.qh(theta)
    qp = ExactQP(mpc.P, mpc.G)
    res = qp.solve(q0, h0)
    grad_analytic = price_gradient(qp, res, mpc.Qth, mpc.Hth)

    # central differences: one re-solve per parameter direction
    grad_fd = np.full_like(grad_analytic, np.nan)
    for i in range(theta.shape[0]):
        th_p, th_m = theta.copy(), theta.copy()
        th_p[i] += a.eps
        th_m[i] -= a.eps
        qp_p, hp = mpc.qh(th_p)
        qm, hm = mpc.qh(th_m)
        grad_fd[i] = (qp.solve(qp_p, hp).price - qp.solve(qm, hm).price) / (2.0 * a.eps)

    err = np.abs(grad_analytic - grad_fd)
    grad_max_abs_error = np.where(res.found, np.nanmax(err, axis=0), np.nan)
    n_active = res.active.sum(axis=0).astype(int)

    binding = np.full(a.samples, -1, dtype=int)
    for b in range(a.samples):
        if not res.found[b] or n_active[b] == 0:
            continue
        idx = np.where(res.active[:, b])[0]
        binding[b] = int(idx[np.argmax(res.nu[idx, b])])

    data_dir = os.path.join(a.outdir, "data")
    fig_dir = os.path.join(a.outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "h7_capability_maps.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_idx", "price", "n_active", "binding_constraint",
                    "grad_max_abs_error"])
        for b in range(a.samples):
            w.writerow([b,
                        float(res.price[b]) if res.found[b] else float("nan"),
                        int(n_active[b]), int(binding[b]),
                        float(grad_max_abs_error[b])])

    valid = np.isfinite(grad_max_abs_error)
    errs = grad_max_abs_error[valid]
    summary = {
        "plant": a.plant, "samples": a.samples, "found": int(res.found.sum()),
        "u_max": u_max, "z_hi": z_hi, "quantile": a.quantile, "eps": a.eps,
        "samples_with_active_limit": int((n_active > 0).sum()),
        "mean_n_active": float(n_active.mean()),
        "mean_price": float(np.nanmean(res.price)),
        "distinct_active_sets": int(len({tuple(np.where(res.active[:, b])[0])
                                         for b in range(a.samples) if res.found[b]})),
        "grad_err_mean": float(np.mean(errs)) if errs.size else float("nan"),
        "grad_err_median": float(np.median(errs)) if errs.size else float("nan"),
        "grad_err_max": float(np.max(errs)) if errs.size else float("nan"),
    }
    spath = os.path.join(data_dir, "h7_capability_maps_summary.csv")
    with open(spath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print(f"plant={a.plant} samples={a.samples} found={summary['found']} "
          f"u_max={u_max:.3f} z_hi={z_hi:.3f} (quantile {a.quantile})")
    print(f"  samples with a binding limit: {summary['samples_with_active_limit']}"
          f"/{a.samples} (mean n_active {summary['mean_n_active']:.2f}, "
          f"{summary['distinct_active_sets']} distinct active sets)")
    print(f"  mean price {summary['mean_price']:.3e}")
    print(f"  |dDelta/dtheta - FD|: mean {summary['grad_err_mean']:.3e} "
          f"median {summary['grad_err_median']:.3e} max {summary['grad_err_max']:.3e}")

    # ---- figure --------------------------------------------------------------------
    fig, axes = paper_style.figure(figsize=(9.2, 3.6), nrows=1, ncols=2)
    ax = axes[0]
    ax.scatter(n_active[valid], errs, color=paper_style.BLUE, marker="o", s=12,
               alpha=0.7, label="samples")
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(np.nanmin(errs) * 0.1, 1e-18) if errs.size else 1e-18)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("active constraints at the optimum")
    ax.set_ylabel(r"$\max_i |\partial\Delta/\partial\theta_i - \mathrm{FD}_i|$")
    ax.set_title("envelope gradient vs finite differences")
    ax.legend(loc="lower left")
    ax.annotate("0 active constraints:\nerror = 0.0 (exact match)", xy=(0.03, 0.97),
                xycoords="axes fraction", ha="left", va="top", fontsize=7,
                color=paper_style.BLACK)

    ax = axes[1]
    bins = np.logspace(-11, np.log10(errs.max()), 30)
    ax.hist(errs, bins=bins, color=paper_style.GREEN, alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel(r"gradient error (max over $\theta$ directions)")
    ax.set_ylabel("samples")
    ax.set_title("error distribution")
    paper_style.save(fig, os.path.join(fig_dir, "h7_capability_maps"))
    print(f"csv: {csv_path}\nsummary: {spath}")

    ok = (summary["found"] == a.samples and summary["samples_with_active_limit"] > 0.5 * a.samples
          and summary["grad_err_mean"] <= 1e-5)
    print("H7 verdict:", "SUPPORT" if ok else "KILL",
          f"(found {summary['found']}/{a.samples}, active "
          f"{summary['samples_with_active_limit']}/{a.samples}, "
          f"mean grad error {summary['grad_err_mean']:.2e} vs threshold 1e-5)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
