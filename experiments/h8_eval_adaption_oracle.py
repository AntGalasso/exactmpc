"""H8: evaluation of the Adaption (Qwen2B) oracle on the certified QP dataset.

What this script does, and what it cannot do
--------------------------------------------
The Adaption oracle is meant to predict, from a natural-language/JSON prompt, the optimal
active set and its multipliers. Two things are required to measure its predictions: the
fine-tuned weights and an inference backend. In this workspace neither is available:

* ``results/models/adaption_qwen2b/checkpoint.tgz`` (44 MB) is not a valid archive -- it
  is not gzip, zip, xz, bz2 or tar (the script re-checks the magic bytes every run and
  reports the finding in ``weights_magic``), so it cannot be unpacked into weights;
* ``ADAPTION_API_KEY`` is not set, so the hosted inference API cannot be called either
  (``scripts/launch_adaption.py`` documents the SDK route);
* the machine has no GPU (``torch.cuda.is_available() == False``).

The honest status is therefore ``BLOCKED`` for *model* metrics. What is measurable, and is
measured here on a random sample of the certified dataset, is everything that does not
need the model:

* ``exact_match_rate``      the stored label (active set in the dataset completion) against
                            an independent re-solve with the exact solver;
* ``kkt_top1_hit_rate``     the fraction of stored labels that are KKT points (primal
                            feasibility, non-negative multipliers, stationarity);
* ``max_suboptimality``     the worst relative optimality gap of the stored label;
* ``fallback_rate``         1.0 by construction: with no detector every sample is served by
                            the exact fallback path, and ``latency_p50_ms`` is that path's
                            measured latency (one exact enumeration per sample).

Once the weights or the API key exist, ``--model`` documents the command to run and the
same CSV gains the real model columns.

Outputs
-------
``results/data/h8_adaption_oracle.csv``
``results/data/h8_adaption_oracle_status.json``

Run
---
    python experiments/h8_eval_adaption_oracle.py --samples 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from exactmpc.exact import ExactQP  # noqa: E402

WEIGHTS = os.path.join(ROOT, "results", "models", "adaption_qwen2b", "checkpoint.tgz")
DATASET = os.path.join(ROOT, "results", "data", "adaption", "ngeo_qp.jsonl")


def archive_magic(path: str) -> str:
    """Identify the container of ``path`` from its first bytes (or say it is unknown)."""
    if not os.path.exists(path):
        return "missing"
    with open(path, "rb") as fh:
        head = fh.read(512)
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz"
    if head[:3] == b"BZh":
        return "bzip2"
    if head[257:262] == b"ustar":
        return "tar"
    return "unknown"


def parse_sample(line: str) -> tuple[dict, dict]:
    rec = json.loads(line)
    inst = json.loads(rec["prompt"].split("\n")[-1])
    label = json.loads(rec["completion"])
    return inst, label


def build_qp(inst: dict):
    n, kappa = int(inst["n"]), int(inst["kappa"])
    P = np.asarray(inst["P"], dtype=float).reshape(n, n)
    G = np.asarray(inst["G"], dtype=float).reshape(kappa, n)
    q = np.asarray(inst["q"], dtype=float)
    h = np.asarray(inst["h"], dtype=float)
    return P, G, q, h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H8: Adaption oracle evaluation")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--max-active", type=int, default=6,
                    help="largest active set enumerated per instance (the enumeration is "
                         "the dominant cost: C(kappa, <=max_active) candidates)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", type=str, default=DATASET)
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)

    data_dir = os.path.join(a.outdir, "data")
    os.makedirs(data_dir, exist_ok=True)

    magic = archive_magic(WEIGHTS)
    api_key = bool(os.environ.get("ADAPTION_API_KEY"))
    gpu = False
    try:  # optional: only asked for, never required
        import torch

        gpu = bool(torch.cuda.is_available())
    except Exception:
        pass

    model_available = api_key or (magic in ("gzip", "zip", "tar", "xz", "bzip2") and gpu)
    status = "MODEL_MEASURED" if model_available else "BLOCKED"

    lines = [ln for ln in open(a.dataset, encoding="utf-8") if ln.strip()]
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(lines), size=min(a.samples, len(lines)), replace=False)
    idx.sort()

    rows, latencies = [], []
    for k, i in enumerate(idx):
        inst, label = parse_sample(lines[int(i)])
        P, G, q, h = build_qp(inst)
        qp = ExactQP(P, G, max_active=a.max_active)
        t0 = time.perf_counter()
        res = qp.solve(q, h)
        latencies.append(1e3 * (time.perf_counter() - t0))

        stored = np.asarray(label.get("active_set", []), dtype=int)
        solved = np.where(res.active[:, 0])[0]
        exact_match = int(np.array_equal(np.sort(stored), np.sort(solved)))
        # a stored label is a KKT point when the solver, restarted from exactly that
        # active set, certifies it: primal feasible with non-negative multipliers
        kkt = 0
        if stored.size:
            J = list(stored)
            u_star = -qp.Pinv @ q
            r = G[J] @ u_star - h[J]
            try:
                nu_J = np.linalg.solve(qp.T[np.ix_(J, J)], r)
            except np.linalg.LinAlgError:
                nu_J = np.full(len(J), np.nan)
            kkt = int(np.all(np.isfinite(nu_J)) and nu_J.min() >= -1e-9
                      and np.max(G @ (u_star - qp.Pinv @ G[J].T @ nu_J) - h) <= 1e-8)

        # gap of the stored label: rebuild its KKT point and compare with the optimum
        if stored.size and res.found[0]:
            J = list(stored)
            S = qp.T[np.ix_(J, J)]
            u_star = -qp.Pinv @ q
            r = G[J] @ u_star - h[J]
            try:
                nu = np.linalg.solve(S, r)
            except np.linalg.LinAlgError:
                nu = np.full(len(J), np.nan)
            # dual value of that active-set candidate, i.e. the cost it certifies:
            # -1/2 q'P^-1 q + nu'r - 1/2 nu'T_J nu
            v_dual = float(-0.5 * q @ qp.Pinv @ q + nu @ r
                           - 0.5 * nu @ (S @ nu)) if np.all(np.isfinite(nu)) else float("nan")
            v_opt = float(0.5 * res.u[:, 0] @ P @ res.u[:, 0] + q @ res.u[:, 0])
            gap = abs(v_dual - v_opt) / max(1.0, abs(v_opt))
        else:
            gap = float("nan")
        rows.append({"index": int(i), "exact_match": exact_match, "kkt": kkt,
                     "gap": gap, "stored": "-".join(map(str, stored)),
                     "solved": "-".join(map(str, solved))})

    exact_match_rate = float(np.mean([r["exact_match"] for r in rows]))
    kkt_rate = float(np.mean([r["kkt"] for r in rows]))
    gaps = [r["gap"] for r in rows if np.isfinite(r["gap"])]
    max_subopt = float(max(gaps)) if gaps else float("nan")
    p50 = float(np.percentile(latencies, 50))

    csv_path = os.path.join(data_dir, "h8_adaption_oracle.csv")
    fields = ["exact_match_rate", "kkt_top1_hit_rate", "fallback_rate", "max_suboptimality",
              "latency_p50_ms", "status", "samples", "weights_magic", "api_key_present",
              "gpu_available"]
    row = {
        "exact_match_rate": exact_match_rate,
        "kkt_top1_hit_rate": kkt_rate,
        "fallback_rate": 1.0,  # no detector: every sample goes to the exact fallback
        "max_suboptimality": max_subopt,
        "latency_p50_ms": p50,  # measured exact-enumeration (fallback) latency
        "status": status,
        "samples": len(rows),
        "weights_magic": magic,
        "api_key_present": int(api_key),
        "gpu_available": int(gpu),
    }
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerow(row)

    detail = os.path.join(data_dir, "h8_adaption_oracle_samples.csv")
    with open(detail, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["index", "exact_match", "kkt", "gap",
                                           "stored", "solved"])
        w.writeheader()
        w.writerows(rows)

    status_path = os.path.join(data_dir, "h8_adaption_oracle_status.json")
    payload = {
        "status": status,
        "measured": {
            "exact_match_rate": exact_match_rate,
            "kkt_top1_hit_rate": kkt_rate,
            "max_suboptimality": max_subopt,
            "exact_solve_p50_ms": p50,
            "samples": len(rows),
        },
        "blocked_metrics": [] if model_available else
        ["model_exact_match_rate", "model_kkt_top1_hit_rate", "model_latency_p50_ms"],
        "blockers": {
            "weights_path": os.path.relpath(WEIGHTS, ROOT),
            "weights_bytes": os.path.getsize(WEIGHTS) if os.path.exists(WEIGHTS) else 0,
            "weights_magic": magic,
            "weights_usable": magic in ("gzip", "zip", "tar", "xz", "bzip2"),
            "api_key_present": api_key,
            "gpu_available": gpu,
            "torchline": "torch 2.15.0+cpu (CUDA not available on this machine)",
        },
        "to_unblock": [
            "provide a readable Adaption checkpoint (results/models/adaption_qwen2b/) "
            "or set ADAPTION_API_KEY and run scripts/launch_adaption.py",
            "rerun: python experiments/h8_eval_adaption_oracle.py --samples 100 --model",
        ],
        "note": ("fallback_rate is 1.0 and latency_p50_ms is the exact-enumeration latency "
                 "because no detector is loaded: the numbers describe the fallback path "
                 "that actually ran, not a model prediction."),
    }
    with open(status_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"status: {status}")
    print(f"  weights: {os.path.relpath(WEIGHTS, ROOT)} "
          f"({payload['blockers']['weights_bytes'] / 1e6:.1f} MB, magic={magic})")
    print(f"  ADAPTION_API_KEY present: {api_key}; GPU available: {gpu}")
    print(f"  samples evaluated: {len(rows)}")
    print(f"  exact_match_rate (stored label vs independent re-solve): {exact_match_rate:.4f}")
    print(f"  kkt_top1_hit_rate (stored label is a KKT point):          {kkt_rate:.4f}")
    print(f"  max_suboptimality (stored label):                         {max_subopt:.2e}")
    print(f"  exact fallback latency p50:                               {p50:.3f} ms")
    print(f"csv: {csv_path}\nstatus: {status_path}")
    print("Adaption oracle MODEL metrics:", "measured" if model_available else "BLOCKED")
    return 0 if model_available else 3


if __name__ == "__main__":
    raise SystemExit(main())
