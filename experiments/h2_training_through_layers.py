"""H2: Training through the exact layer (OptNet-style, torch-free).

Trains a linear map q = W theta through the differentiable QP layer
OptNetLayer by gradient descent on the quadratic cost of the solution.

Run:  PYTHONPATH=src python experiments/h2_training_through_layers.py --samples 32 --epochs 5
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

from exactmpc.baselines import OptNetLayer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H2: training through QP layer")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    n = 4
    d = 5
    kappa = 6
    B = args.samples

    # SPD P
    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n) * 1.0
    P = 0.5 * (P + P.T)
    # G
    G = rng.standard_normal((kappa, n))
    # h fixed feasible: choose h large enough
    h = np.ones(kappa) * 5.0
    # theta samples
    theta = rng.standard_normal((d, B))
    # W init small
    rng2 = np.random.default_rng(args.seed + 1)
    W = rng2.standard_normal((n, d)) * 0.01

    layer = OptNetLayer(P, G)

    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "h2_training.csv")

    rows = []
    for epoch in range(args.epochs):
        q = W @ theta  # (n, B)
        u, res = layer.forward(q, h)
        # loss mean over samples: 0.5 u'P u + q'u
        pu = np.einsum("ib,ij,jb->b", u, P, u)
        qu = np.sum(q * u, axis=0)
        loss = float(np.mean(0.5 * pu + qu))
        # grad_u = P @ u + q per sample
        grad_u = P @ u + q  # (n, B)
        grad_q, _ = layer.backward(grad_u, q, h)
        grad_q = grad_q + u
        grad_W = grad_q @ theta.T / B
        W = W - args.lr * grad_W
        rows.append((epoch, loss))
        if epoch == 0:
            print(f"initial loss: {loss:.6f}")
    print(f"final loss: {rows[-1][1]:.6f}")

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "loss"])
        for epoch, loss in rows:
            w.writerow([epoch, loss])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY