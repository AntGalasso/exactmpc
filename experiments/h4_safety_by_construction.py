"""H4: Safety by construction.

Verifies that inside the guard set A0 (no-limit polyhedron) the exact solver
never activates limits, while a naive unconstrained controller violates them.

Run:  PYTHONPATH=src python experiments/h4_safety_by_construction.py --samples 200 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.exact.solver import ExactQP
from exactmpc.models import double_integrator, feed_drive
from exactmpc.mpc import CondensedMPC, Limits
from exactmpc.interface.polyhedron import no_limit_polyhedron


def _build_mpc(plant_name):
    if plant_name == "feed_drive":
        plant = feed_drive()
        f = 20
        mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                           limits=Limits(u_max=1.0, u_steps=(0,), z_hi=1.0, z_steps=(f,)))
    else:
        plant = double_integrator()
        f = 6
        mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                           limits=Limits(u_max=2.0, u_steps=(0,), z_hi=1.0, z_steps=(3, 6)))
    return mpc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H4: safety by construction experiment")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant", choices=["double_integrator", "feed_drive"],
                    default="double_integrator")
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2

    mpc = _build_mpc(args.plant)
    P = mpc.P
    G = mpc.G
    Pinv = np.linalg.inv(P)
    q0 = np.zeros(mpc.n, dtype=np.float64)
    A, b = no_limit_polyhedron(Pinv, G, q0, mpc.Qth, mpc.h0, mpc.Hth)

    from exactmpc.interface.guard_set import GuardSet
    guard = GuardSet(A, b)

    N = int(args.samples)
    try:
        thetas = guard.sample(N, seed=int(args.seed))
    except Exception as exc:
        print(f"error sampling guard set: {exc}", file=sys.stderr)
        return 1
    thetas = np.asarray(thetas, dtype=np.float64)
    if thetas.shape[0] != N:
        # pad/truncate not ideal; but keep
        pass

    qp = ExactQP(P, G)

    rows = []
    exact_violates_count = 0
    naive_violates_count = 0

    for i in range(thetas.shape[0]):
        th = thetas[i]
        q, h = mpc.qh(th[:, None])
        q = q.ravel()
        h = h.ravel()
        res = qp.solve(q[:, None], h[:, None])
        found = bool(res.found[0])
        active_count = int(res.active[:, 0].sum()) if found else 0
        u_exact = res.u[:, 0] if found else np.full(mpc.n, np.nan)

        # naive unconstrained
        u_naive = -Pinv @ q
        naive_viol = bool(np.any(G @ u_naive > h + 1e-9))
        if naive_viol:
            naive_violates_count += 1

        exact_viol = False
        if found:
            if active_count > 0:
                exact_viol = True
            if np.any(G @ u_exact > h + 1e-9):
                exact_viol = True
        if exact_viol:
            exact_violates_count += 1

        rows.append({
            "sample_idx": i,
            "n_active_exact": active_count,
            "exact_violates": int(exact_viol),
            "naive_violates": int(naive_viol),
        })

    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "h4_safety_by_construction.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_idx", "n_active_exact", "exact_violates", "naive_violates"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    n = len(rows)
    print(f"plant={args.plant} samples={n} exact_violations={exact_violates_count} "
          f"naive_violation_rate={naive_violates_count / max(n, 1):.4f}")
    verdict = "SUPPORT" if (exact_violates_count == 0 and naive_violates_count > 0) else "KILL"
    print(f"H4 verdict: {verdict}")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(["exact", "naive"], [exact_violates_count, naive_violates_count])
            ax.set_ylabel("violations")
            ax.set_title("H4 safety by construction")
            fig.tight_layout()
            fig_path = os.path.join(fig_dir, "h4_safety_by_construction.png")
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