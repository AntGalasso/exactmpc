"""H6: Pruning visits far fewer than 2^kappa - 1 candidates.

Measures how many candidate active sets `exact.pruning.solve_exact_pruned_batch`
actually evaluates compared to the full enumeration (2^kappa - 1), on plants with a
positive-definite Hessian (P > 0), and writes CSV (+ optional parquet) plus a
figure. Kill criterion (docs/hypotheses.md): mean fraction visited/total > 0.5.

Run:  PYTHONPATH=src python experiments/h6_pruning.py --samples 2000 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.exact.pruning import solve_exact_pruned_batch
from exactmpc.models import double_integrator, feed_drive
from exactmpc.mpc import CondensedMPC, Limits


def _calibrate_feed_drive(plant, f, rng, n_samples):
    probe = CondensedMPC(plant, f, w4=1.0, w3=0.0)
    w3 = 1e-6 * (np.linalg.norm(probe.M, 2) ** 2)
    free = CondensedMPC(plant, f, w4=1.0, w3=w3)
    x = rng.standard_normal((plant.nx, n_samples)) * np.array([[1e-3], [1e-2]])
    r = np.repeat(rng.standard_normal((1, n_samples)) * 1e-2, f, axis=0)
    theta = free.theta(x, r)
    q0, _ = free.qh(theta)
    ustar = -np.linalg.solve(free.P, q0)
    zN = (free.O @ x + free.M @ ustar)[-1]
    u_max = float(np.quantile(np.abs(ustar[0]), 0.7))
    z_hi = float(np.quantile(zN, 0.8))
    mpc = CondensedMPC(plant, f, w4=1.0, w3=w3, limits=Limits(u_max=u_max, u_steps=(0,), z_hi=z_hi, z_steps=(f,)))
    return mpc, x, r


def _setup_double_integrator(plant, f, rng, n_samples):
    w3 = 1e-2
    mpc = CondensedMPC(plant, f, w4=1.0, w3=w3, limits=Limits(u_max=2.0, u_steps=(0,), z_hi=1.0, z_steps=(3, 6)))
    x = rng.standard_normal((plant.nx, n_samples)) * 0.1
    r = rng.standard_normal((f, n_samples)) * 0.1
    return mpc, x, r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H6: pruning efficiency experiment")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plants", nargs="+", choices=["feed_drive", "double_integrator"],
                    default=["feed_drive", "double_integrator"])
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.samples <= 0:
        print("error: --samples must be positive", file=sys.stderr)
        return 2
    if args.chunk <= 0:
        print("error: --chunk must be positive", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)

    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    all_rows = []
    summary = {}
    fractions_by_plant = {}

    for plant_name in args.plants:
        if plant_name == "feed_drive":
            plant = feed_drive()
            f = 20
            mpc, x, r = _calibrate_feed_drive(plant, f, rng, args.samples)
        else:
            plant = double_integrator()
            f = 6
            mpc, x, r = _setup_double_integrator(plant, f, rng, args.samples)

        kappa = int(mpc.kappa)
        n_samples = int(x.shape[1])

        visited_all = []
        total_all = []
        found_count = 0
        fracs_this = []

        for start in range(0, n_samples, args.chunk):
            end = min(start + args.chunk, n_samples)
            xc = x[:, start:end]
            rc = r[:, start:end]
            theta_c = mpc.theta(xc, rc)
            q, h = mpc.qh(theta_c)
            u, nu, active, visited, total = solve_exact_pruned_batch(mpc.P, q, mpc.G, h)
            found = ~np.isnan(u[0])
            n_active = active.sum(axis=0)
            B = end - start
            for i in range(B):
                tot_i = int(total[i])
                vis_i = int(visited[i])
                frac = (vis_i / tot_i) if tot_i > 0 else 0.0
                all_rows.append({
                    "plant": plant_name,
                    "seed": int(args.seed),
                    "sample_idx": int(start + i),
                    "kappa": kappa,
                    "visited": vis_i,
                    "total": tot_i,
                    "fraction": float(frac),
                    "found": int(bool(found[i])),
                    "n_active": int(n_active[i]),
                })
                fracs_this.append(float(frac))
            visited_all.extend(int(v) for v in visited.tolist())
            total_all.extend(int(t) for t in total.tolist())
            found_count += int(found.sum())

        visited_arr = np.asarray(visited_all, dtype=np.float64)
        total_arr = np.asarray(total_all, dtype=np.float64)
        frac_arr = visited_arr / np.where(total_arr > 0, total_arr, 1.0)
        summary[plant_name] = {
            "n": n_samples,
            "found": found_count,
            "kappa": kappa,
            "visited_mean": float(visited_arr.mean()) if visited_arr.size else 0.0,
            "frac_mean": float(frac_arr.mean()) if frac_arr.size else 0.0,
            "frac_median": float(np.median(frac_arr)) if frac_arr.size else 0.0,
            "frac_max": float(frac_arr.max()) if frac_arr.size else 0.0,
        }
        fractions_by_plant[plant_name] = fracs_this

    # Write CSV
    csv_path = os.path.join(data_dir, "h6_pruning.csv")
    fieldnames = ["plant", "seed", "sample_idx", "kappa", "visited", "total", "fraction", "found", "n_active"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    # Optional parquet
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pa.Table.from_pylist(all_rows)
        pq.write_table(table, os.path.join(data_dir, "h6_pruning.parquet"))
    except ImportError:
        print("pyarrow not available; skipping parquet output", file=sys.stderr)
    except Exception as exc:  # pragma: no cover - best effort
        print(f"parquet write failed (non-fatal): {exc}", file=sys.stderr)

    # Optional figure
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            nplants = len(args.plants)
            fig, axes = plt.subplots(1, nplants, figsize=(6 * nplants, 4), squeeze=False)
            for idx, plant_name in enumerate(args.plants):
                ax = axes[0, idx]
                fracs = fractions_by_plant[plant_name]
                ax.hist(fracs, bins=30, alpha=0.75, label=plant_name, color=None)
                ax.set_title(f"{plant_name} (kappa={summary[plant_name]['kappa']})")
                ax.set_xlabel("visited / total")
                ax.set_ylabel("count")
                ax.legend()
            fig.tight_layout()
            fig_path = os.path.join(fig_dir, "h6_pruning.png")
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
        except ImportError:
            print("Warning: matplotlib not available; skipping plot", file=sys.stderr)
        except Exception as exc:
            print(f"Warning: plot failed (non-fatal): {exc}", file=sys.stderr)

    # Summary
    for plant_name in args.plants:
        s = summary[plant_name]
        print(f"plant={plant_name} samples={s['n']} found={s['found']} kappa={s['kappa']} "
              f"visited_mean={s['visited_mean']:.3f} frac_mean={s['frac_mean']:.4f} "
              f"frac_median={s['frac_median']:.4f} frac_max={s['frac_max']:.4f}")
        verdict = "KILL" if s["frac_mean"] > 0.5 else "SUPPORT"
        print(f"  H6 verdict: {verdict}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
