"""H2: training through the exact QP layer -- four gradient arms.

Task
----
A learnable linear map ``q = W theta`` sits in front of the condensed MPC QP

    u*(q) = argmin 1/2 u' P u + q' u   s.t.  G u <= h(theta),      q = W theta,

and ``W`` is fitted by gradient descent so that ``u*(W theta)`` reproduces the target
``u_ref = u*(Qth theta)`` produced by the exact solver. Because ``W = Qth`` is by
construction a perfect fit, how close the training loss gets to zero measures the quality
of the gradient that is back-propagated *through* the argmin.

Arms
----
* ``exact``        implicit (OptNet) gradient: the KKT system of the active set is solved.
* ``linearised``   unconstrained gradient d u / d q = -P^{-1}, ignoring the active set: the
                   standard "learn the input, forget the constraints" shortcut. It is a
                   descent direction for the wrong function wherever a limit binds.
* ``detached``     d u / d q = 0, so ``W`` never moves (control arm).
* ``finite_diff``  central differences over all entries of ``W`` (one re-solve per entry);
                   the reference direction of the gradient check and too slow to train.

Outputs
-------
``results/data/h2_training.csv``         one row per (arm, epoch)
``results/data/h2_summary.csv``          one row per arm
``results/data/h2_gradient_check.csv``   implicit vs central-difference dL/dW
``results/figures/h2_training.{png,pdf}``

Run
---
    python experiments/h2_training_through_layers.py --epochs 150 --samples 256
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import paper_style  # noqa: E402

from exactmpc.baselines import OptNetLayer  # noqa: E402
from exactmpc.models import double_integrator  # noqa: E402
from exactmpc.mpc import CondensedMPC, Limits  # noqa: E402

ARMS = ("exact", "linearised", "detached", "finite_diff")


class Problem:
    """Condensed MPC QP family plus a set of (theta, u_ref) samples."""

    def __init__(self, f: int, samples: int, seed: int, spread: float,
                 u_max: float = 0.6, z_hi: float = 0.3):
        plant = double_integrator()
        self.mpc = CondensedMPC(
            plant, f, w4=1.0, w3=1e-2,
            limits=Limits(u_max=u_max, u_steps=(0,), z_hi=z_hi, z_steps=(f,)),
        )
        rng = np.random.default_rng(seed)
        nx = plant.nx
        self.x = rng.standard_normal((nx, samples)) * spread
        self.r = rng.standard_normal((f, samples)) * spread
        self.theta = self.mpc.theta(self.x, self.r)          # (theta_dim, B)
        self.q_ref, self.h = self.mpc.qh(self.theta)
        self.layer = OptNetLayer(self.mpc.P, self.mpc.G)
        u_ref, res = self.layer.forward(self.q_ref, self.h)
        self.u_ref = np.nan_to_num(u_ref)
        self.valid = np.all(np.isfinite(u_ref), axis=0)
        self.n = self.mpc.n
        self.theta_dim = self.theta.shape[0]
        self.n_active_mean = float(res.active.sum(axis=0).mean())
        self.active_fraction = float(np.mean(res.active.any(axis=0)))

    # -- forward / loss ---------------------------------------------------------------
    def solve(self, W: np.ndarray):
        q = W @ self.theta
        u, res = self.layer.forward(q, self.h)
        u = np.nan_to_num(u)
        diff = (u - self.u_ref) * self.valid[None, :]
        loss = 0.5 * float(np.mean(np.sum(diff ** 2, axis=0)))
        return q, u, diff, loss

    def loss_of(self, W: np.ndarray) -> float:
        return self.solve(W)[3]

    # -- one gradient of the loss w.r.t. W, for a given arm ---------------------------
    def grad_W(self, W: np.ndarray, arm: str, eps: float = 1e-6) -> np.ndarray:
        q, _u, diff, _ = self.solve(W)
        if arm == "detached":
            return np.zeros_like(W)
        if arm == "finite_diff":
            G = np.zeros_like(W)
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    Wp, Wm = W.copy(), W.copy()
                    Wp[i, j] += eps
                    Wm[i, j] -= eps
                    G[i, j] = (self.loss_of(Wp) - self.loss_of(Wm)) / (2.0 * eps)
            return G
        if arm == "linearised":
            # unconstrained implicit gradient: d u / d q = -P^{-1}, no active set
            grad_q = -np.linalg.solve(self.mpc.P, diff)
        else:  # exact, OptNet-style KKT backward
            grad_q, _ = self.layer.backward(diff, q, self.h)
        grad_q = np.nan_to_num(grad_q)
        # dL/dW = (1/B) sum_b grad_q[:, b] theta[:, b]'
        return grad_q @ self.theta.T / self.theta.shape[1]

    # -- initialisation: the true map plus noise, so the loss can actually drop --------
    def init_W(self, noise: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed + 17)
        scale = noise * np.linalg.norm(self.mpc.Qth) / np.sqrt(self.mpc.Qth.size)
        return self.mpc.Qth + rng.standard_normal(self.mpc.Qth.shape) * scale


def train_arm(prob: Problem, arm: str, *, W0: np.ndarray, epochs: int, lr: float,
              log_every: int) -> tuple[np.ndarray, list[dict]]:
    W = W0.copy()
    hist: list[dict] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        G = prob.grad_W(W, arm)
        step = time.perf_counter() - t0
        W = W - lr * G
        loss = prob.loss_of(W)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            hist.append({"arm": arm, "epoch": epoch, "loss": loss,
                         "grad_norm": float(np.linalg.norm(G)), "step_s": step})
            print(f"  {arm:12s} epoch {epoch:4d}  loss {loss:.6e}  "
                  f"|grad| {np.linalg.norm(G):.3e}")
    return W, hist


def gradient_check(prob: Problem, W: np.ndarray, entries: int, seed: int) -> list[dict]:
    """Implicit gradient of a few entries against central differences."""
    exact = prob.grad_W(W, "exact")
    fd = prob.grad_W(W, "finite_diff")
    rng = np.random.default_rng(seed)
    idx = rng.choice(W.size, size=min(entries, W.size), replace=False)
    rows = []
    for flat in idx:
        i, j = np.unravel_index(int(flat), W.shape)
        a, b = float(exact[i, j]), float(fd[i, j])
        rows.append({"row": int(i), "col": int(j), "analytic": a, "finite_diff": b,
                     "rel_error": abs(a - b) / max(1e-12, abs(b))})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H2: training through the exact layer")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--u-max", type=float, default=0.6,
                    help="input limit; tight values keep the limits active")
    ap.add_argument("--z-hi", type=float, default=0.3, help="terminal output bound")
    ap.add_argument("--f", type=int, default=6, help="MPC horizon")
    ap.add_argument("--spread", type=float, default=0.3)
    ap.add_argument("--init-noise", type=float, default=0.25)
    ap.add_argument("--fd-epochs", type=int, default=40,
                    help="epochs of the finite-difference arm (one solve per entry)")
    ap.add_argument("--check-entries", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)

    if a.samples <= 0 or a.epochs <= 0:
        print("error: --samples and --epochs must be positive", file=sys.stderr)
        return 2

    prob = Problem(a.f, a.samples, a.seed, a.spread, a.u_max, a.z_hi)
    print(f"H2: n={prob.n} kappa={prob.mpc.G.shape[0]} theta_dim={prob.theta_dim} "
          f"samples={a.samples} certified={int(prob.valid.sum())}")
    print(f"    mean active constraints per sample: {prob.n_active_mean:.2f}; "
          f"samples with at least one active limit: {100 * prob.active_fraction:.1f}%")

    W0 = prob.init_W(a.init_noise, a.seed)
    loss0 = prob.loss_of(W0)
    print(f"    initial loss (shared by all arms): {loss0:.6e}")

    gcheck = gradient_check(prob, W0, a.check_entries, a.seed)
    rel = [r["rel_error"] for r in gcheck if np.isfinite(r["rel_error"])]
    print(f"    gradient check on {len(gcheck)} entries: max rel. error "
          f"{max(rel) if rel else float('nan'):.2e}")

    # direction accuracy of every arm against the reference (central-difference) gradient
    g_ref = prob.grad_W(W0, "finite_diff")
    cos: dict[str, float] = {}
    for arm in ARMS:
        g = prob.grad_W(W0, arm)
        denom = np.linalg.norm(g) * np.linalg.norm(g_ref)
        cos[arm] = float(g.ravel() @ g_ref.ravel() / denom) if denom > 0 else 0.0
        scratch = np.zeros_like(g_ref)
        if arm != "detached":
            scratch = np.abs(g - g_ref) / np.maximum(np.abs(g_ref), 1e-12)
        print(f"    arm {arm:12s} cos(g, g_fd) = {cos[arm]: .4f}  "
              f"median rel. err of dL/dW = {float(np.median(scratch)):.2e}")

    hist: list[dict] = []
    summary: list[dict] = []
    for arm in ARMS:
        epochs = a.fd_epochs if arm == "finite_diff" else a.epochs
        lr = a.lr
        print(f"  -- arm {arm} ({epochs} epochs, lr={lr:g})")
        t0 = time.perf_counter()
        W, h = train_arm(prob, arm, W0=W0, epochs=epochs, lr=lr, log_every=a.log_every)
        elapsed = time.perf_counter() - t0
        hist.extend(h)
        final = prob.loss_of(W)
        reach = next((r["epoch"] for r in h if r["loss"] <= 1e-3), -1)
        summary.append({
            "arm": arm, "epochs": epochs, "lr": lr,
            "loss_initial": loss0, "loss_final": final,
            "epochs_to_loss_1e-3": reach,
            "grad_cosine_vs_fd": cos[arm],
            "loss_reduction_pct": (100.0 * (loss0 - final) / loss0 if loss0 > 0
                                   else float("nan")),
            "rel_dist_to_true_W": float(np.linalg.norm(W - prob.mpc.Qth)
                                        / np.linalg.norm(prob.mpc.Qth)),
            "train_time_s": elapsed,
        })
        print(f"  {arm:12s} final loss {final:.6e}  "
              f"reduction {summary[-1]['loss_reduction_pct']:.2f}%  {elapsed:.1f}s")

    data_dir = os.path.join(a.outdir, "data")
    fig_dir = os.path.join(a.outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    path = os.path.join(data_dir, "h2_training.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "epoch", "loss", "grad_norm", "step_s"])
        w.writeheader()
        w.writerows(hist)

    spath = os.path.join(data_dir, "h2_summary.csv")
    with open(spath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    cpath = os.path.join(data_dir, "h2_gradient_check.csv")
    with open(cpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["row", "col", "analytic", "finite_diff", "rel_error"])
        w.writeheader()
        w.writerows(gcheck)

    # ---- figure --------------------------------------------------------------------
    fig, axes = paper_style.figure(figsize=(9.2, 3.6), nrows=1, ncols=2)
    ax = axes[0]
    for i, arm in enumerate(ARMS):
        pts = [(r["epoch"], r["loss"]) for r in hist if r["arm"] == arm and r["loss"] > 0]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=paper_style.PALETTE[i], marker=paper_style.MARKERS[i],
                markevery=max(1, len(xs) // 8), label=arm)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"training loss $\frac{1}{2}\|u-u_{\mathrm{ref}}\|^2$")
    ax.set_title("loss through the exact layer")
    ax.legend(loc="best")

    ax = axes[1]
    analytic = [r["analytic"] for r in gcheck]
    fd = [r["finite_diff"] for r in gcheck]
    lo = min(min(analytic), min(fd))
    hi = max(max(analytic), max(fd))
    ax.plot([lo, hi], [lo, hi], color=paper_style.BLACK, ls="--", lw=0.8, label="identity")
    ax.scatter(fd, analytic, color=paper_style.BLUE, marker="o", label="implicit vs central FD")
    ax.set_xscale("symlog", linthresh=1e-8)
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set_xlabel(r"$\partial L/\partial W$ (central difference)")
    ax.set_ylabel(r"$\partial L/\partial W$ (implicit)")
    ax.set_title("gradient check")
    ax.legend(loc="best")
    paper_style.save(fig, os.path.join(fig_dir, "h2_training"))

    print(f"csv:     {path}\nsummary: {spath}\ncheck:   {cpath}")
    exact_row = next(r for r in summary if r["arm"] == "exact")
    ok = exact_row["loss_reduction_pct"] > 90.0 and max(rel or [np.inf]) <= 1e-3
    print("H2 threshold met (exact arm cuts the loss by >90%, FD agrees to 1e-3):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
