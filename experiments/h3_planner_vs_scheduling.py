"""H3: Planner vs scheduling (TOPP baselines).

Computes time-optimal cycle times (TOPP) on standard contours as a scheduling
baseline. Planner comparison remains blocked by torch; this provides the
scheduling reference numbers.

Run:  PYTHONPATH=src python experiments/h3_planner_vs_scheduling.py --points 50
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.baselines import solve_topp


def make_circle(n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.5 + 0.4 * np.cos(t)
    y = 0.5 + 0.4 * np.sin(t)
    return np.column_stack([x, y])


def make_square(n):
    # distribute points along perimeter
    pts = []
    per_side = max(1, n // 4)
    # side bottom: left->right
    xs = np.linspace(0.1, 0.9, per_side)
    ys = np.full(per_side, 0.1)
    pts.append(np.column_stack([xs, ys]))
    # right
    ys = np.linspace(0.1, 0.9, per_side)
    xs = np.full(per_side, 0.9)
    pts.append(np.column_stack([xs, ys]))
    # top right->left
    xs = np.linspace(0.9, 0.1, per_side)
    ys = np.full(per_side, 0.9)
    pts.append(np.column_stack([xs, ys]))
    # left bottom->top? actually top->bottom
    ys = np.linspace(0.9, 0.1, per_side)
    xs = np.full(per_side, 0.1)
    pts.append(np.column_stack([xs, ys]))
    path = np.vstack(pts)
    # trim/pad to n
    if path.shape[0] > n:
        idx = np.linspace(0, path.shape[0] - 1, n).astype(int)
        path = path[idx]
    elif path.shape[0] < n:
        # repeat last
        pad = n - path.shape[0]
        path = np.vstack([path, np.tile(path[-1], (pad, 1))])
    return np.asarray(path, dtype=np.float64)


def make_lemniscate(n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = 0.4
    denom = 1.0 + np.sin(t) ** 2
    x = 0.5 + a * np.cos(t) / denom
    y = 0.5 + a * np.sin(t) * np.cos(t) / denom
    return np.column_stack([x, y])


CONTOURS = {
    "circle": make_circle,
    "square": make_square,
    "lemniscate": make_lemniscate,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H3: TOPP baselines on standard contours")
    ap.add_argument("--contour", choices=["circle", "square", "lemniscate", "all"], default="all")
    ap.add_argument("--points", type=int, default=100)
    ap.add_argument("--v-max", type=float, default=1.0)
    ap.add_argument("--a-max", type=float, default=1.0)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if args.points < 2:
        print("error: --points must be >= 2", file=sys.stderr)
        return 2

    contours = ["circle", "square", "lemniscate"] if args.contour == "all" else [args.contour]

    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    results = []
    paths = {}
    sols = {}
    for c in contours:
        path = CONTOURS[c](args.points)
        paths[c] = path
        sol = solve_topp(path, v_max=args.v_max, a_max=args.a_max)
        sols[c] = sol
        results.append({
            "contour": c,
            "n_points": args.points,
            "total_time": float(sol["total_time"]) if sol["feasible"] else float("nan"),
            "feasible": bool(sol["feasible"]),
        })
        print(f"contour={c} total_time={results[-1]['total_time']:.4f} feasible={results[-1]['feasible']}")

    csv_path = os.path.join(data_dir, "h3_topp_baselines.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["contour", "n_points", "total_time", "feasible"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            n = len(contours)
            fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
            for idx, c in enumerate(contours):
                ax = axes[0, idx]
                path = paths[c]
                sol = sols[c]
                b = sol["b"]
                speed = np.sqrt(np.maximum(b, 0.0))
                sc = ax.scatter(path[:, 0], path[:, 1], c=speed, cmap="viridis", s=12)
                ax.plot(path[:, 0], path[:, 1], "k-", alpha=0.3, linewidth=0.5)
                ax.set_title(f"{c} (T={sol['total_time']:.3f})")
                ax.set_aspect("equal")
                fig.colorbar(sc, ax=ax, label="speed")
            fig.tight_layout()
            fig_path = os.path.join(fig_dir, "h3_topp_baselines.png")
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