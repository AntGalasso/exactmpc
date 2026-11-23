"""Benchmark instance generation for QP solvers (Modulo C scaling).

Generates convex QP instances at levels L1..L4, optionally in parallel, and
saves them as .npz files.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import multiprocessing
import numpy as np

LEVELS = {
    "L1": {"n": 4, "kappa": 6},
    "L2": {"n": 10, "kappa": 20},
    "L3": {"n": 50, "kappa": 100},
    "L4": {"n": 100, "kappa": 5000},
}


def _validate_positive(name, value):
    if value is None or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def generate_instance(n: int, kappa: int, *, seed: int = 0, cond_target: float = 10.0) -> dict:
    n = int(n)
    kappa = int(kappa)
    if n <= 0:
        raise ValueError("n must be > 0")
    if kappa <= 0:
        raise ValueError("kappa must be > 0")
    rng = np.random.default_rng(int(seed))

    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n)
    w = np.linalg.eigvalsh(P)
    if w.size > 0 and w[-1] / max(w[0], 1e-300) > cond_target:
        ridge = w[-1] / cond_target - w[0]
        if ridge > 0:
            P = P + ridge * np.eye(n)
    P = 0.5 * (P + P.T)

    q = rng.standard_normal(n).astype(np.float64)
    G = rng.standard_normal((kappa, n)).astype(np.float64)
    u_feasible = rng.standard_normal(n).astype(np.float64)
    slack = np.abs(rng.standard_normal(kappa)) + 1.0
    h = (G @ u_feasible + slack).astype(np.float64)

    return {
        "P": np.asarray(P, dtype=np.float64),
        "q": np.asarray(q, dtype=np.float64),
        "G": np.asarray(G, dtype=np.float64),
        "h": np.asarray(h, dtype=np.float64),
        "u_feasible": np.asarray(u_feasible, dtype=np.float64),
    }


def _gen_one(args):
    idx, n, kappa, seed, cond_target = args
    inst = generate_instance(n, kappa, seed=seed + idx * 100003, cond_target=cond_target)
    return idx, inst


def generate_level(level: str, n_instances: int = 10, n_states_per_instance: int = 0, *,
                  seed: int = 0, outdir: str = "results", n_jobs: int = 1,
                  cond_target: float = 10.0) -> str:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level}; expected one of {list(LEVELS)}")
    _validate_positive("n_instances", n_instances)
    if n_states_per_instance < 0:
        raise ValueError("n_states_per_instance must be >= 0")
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be >= 1")

    cfg = LEVELS[level]
    n = cfg["n"]
    kappa = cfg["kappa"]

    outdir = str(outdir)
    data_dir = os.path.join(outdir, "data")
    os.makedirs(data_dir, exist_ok=True)

    tasks = [(i, n, kappa, int(seed), float(cond_target)) for i in range(n_instances)]

    if n_jobs <= 1:
        results = [_gen_one(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            results = pool.map(_gen_one, tasks)

    results.sort(key=lambda x: x[0])
    instances = [r[1] for r in results]

    P_arr = np.stack([inst["P"] for inst in instances], axis=0)
    q_arr = np.stack([inst["q"] for inst in instances], axis=0)
    G_arr = np.stack([inst["G"] for inst in instances], axis=0)
    h_arr = np.stack([inst["h"] for inst in instances], axis=0)
    u_arr = np.stack([inst["u_feasible"] for inst in instances], axis=0)

    save_kwargs = {
        "P": P_arr,
        "q": q_arr,
        "G": G_arr,
        "h": h_arr,
        "u_feasible": u_arr,
        "level": np.array(level),
        "seed": np.array(int(seed)),
        "n_instances": np.array(int(n_instances)),
    }

    if n_states_per_instance > 0:
        from .sobol_walk import sample_polytope
        states = np.empty((n_instances, n_states_per_instance, n), dtype=np.float64)
        for i, inst in enumerate(instances):
            try:
                pts = sample_polytope(inst["G"], inst["h"], n_states_per_instance, seed=int(seed) + i)
            except Exception:
                pts = np.full((n_states_per_instance, n), np.nan, dtype=np.float64)
            states[i] = pts
        save_kwargs["states"] = states

    path = os.path.join(data_dir, f"bench_{level}.npz")
    np.savez(path, **save_kwargs)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate QP benchmark instances")
    ap.add_argument("--level", choices=list(LEVELS), default="L1")
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--n-states", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args(argv)

    path = generate_level(args.level, n_instances=args.instances,
                          n_states_per_instance=args.n_states, seed=args.seed,
                          outdir=args.outdir, n_jobs=args.n_jobs)
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
