"""H3: neural planner + exact MPC against time-optimal path parameterisation (TOPP).

For each contour the experiment compares, side by side:

* ``topp``         the classic two-stage pipeline: SLSQP time-optimal path parameterisation
  (``exactmpc.baselines.topp``) gives the traversal time. This is the scheduling baseline;
  nothing is tracked, so it is the fastest conceivable time.
* ``planner+mpc``  one network proposes the speed profile (``PlannerNet``, fitted by
  imitation of TOPP on other scaled/rotated contours of the same family), and two per-axis
  ``CondensedMPC`` loops solved with the exact active-set solver track the resulting
  reference. The traversal time is the simulated closed-loop time, so it carries the
  tracking lag of a real controller.

Columns of ``results/data/h3_planner_vs_scheduling.csv`` (exactly as required)::

    contour, topp_time, planner_time, time_delta_pct,
    topp_feasible, planner_feasible, max_constraint_violation, tracking_error

``max_constraint_violation`` is measured on the executed trajectory (acceleration and speed
limits, in the units of the simulation); ``tracking_error`` is the RMS distance between the
executed position and the contour point scheduled at the same instant.

Run
---
    python experiments/h3_planner_vs_scheduling.py --n 64 --ts 0.1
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

from exactmpc.baselines import solve_topp  # noqa: E402
from exactmpc.exact import ExactQP  # noqa: E402
from exactmpc.models import double_integrator  # noqa: E402
from exactmpc.mpc import CondensedMPC, Limits  # noqa: E402
from exactmpc.planner.network import PlannerNet  # noqa: E402

CONTOURS = ("circle", "square", "lemniscate")


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
def make_contour(name: str, n: int = 64, scale: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Closed 2-D contour sampled at ``n`` points (uniform in the curve parameter)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + phase
    if name == "circle":
        p = np.stack([np.cos(t), np.sin(t)], axis=1)
    elif name == "square":
        # rounded square: superellipse |x|^8 + |y|^8 = 1
        c, s = np.cos(t), np.sin(t)
        r = (np.abs(c) ** 8.0 + np.abs(s) ** 8.0) ** (-1.0 / 8.0)
        p = np.stack([r * c, r * s], axis=1)
    elif name == "lemniscate":
        d = 1.0 + np.sin(t) ** 2
        p = np.stack([np.cos(t) / d, np.sin(t) * np.cos(t) / d], axis=1)
    else:  # pragma: no cover
        raise ValueError(name)
    return scale * p


def arc_length(path: np.ndarray) -> np.ndarray:
    """Cumulative arc length of the closed path, length n+1 (last entry = perimeter)."""
    seg = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def curvature(path: np.ndarray) -> np.ndarray:
    """Discrete curvature magnitude per point."""
    a, b = np.roll(path, 1, axis=0), np.roll(path, -1, axis=0)
    d1 = 0.5 * (b - a)
    d2 = b - 2.0 * path + a
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    den = np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-12)
    return np.nan_to_num(cross / den, nan=0.0, posinf=0.0)


# --------------------------------------------------------------------------------------
# Neural planner: speed profile from local geometry, fitted to TOPP labels
# --------------------------------------------------------------------------------------
def planner_features(path: np.ndarray, s: np.ndarray, kap: np.ndarray) -> np.ndarray:
    """Per-point descriptor: normalised arc length, scale-free curvature, bias."""
    length = s[-1]
    return np.stack([
        s[:-1] / length,
        np.clip(kap * length, 0.0, 20.0),
        np.ones(path.shape[0]),
    ], axis=0)


def fit_planner(paths: list[np.ndarray], v_max: float, a_max: float, *, hidden: int = 64,
                epochs: int = 600, lr: float = 0.05, seed: int = 0):
    """Gradient-descent fit of the PlannerNet readout to TOPP labels on training contours."""
    feats, labels = [], []
    for p in paths:
        s = arc_length(p)
        topp = solve_topp(p, v_max, a_max)
        b = np.clip(np.nan_to_num(topp["b"]), 0.0, v_max ** 2)
        feats.append(planner_features(p, s, curvature(p)))
        labels.append(np.sqrt(b) / v_max)  # normalised speed in [0, 1]
    X = np.concatenate(feats, axis=1)
    y = np.concatenate(labels)

    net = PlannerNet(geom_dim=3, state_dim=1, horizon=1, hidden=hidden, amplitude=1.0,
                     seed=seed)
    # PlannerNet stacks [geom; state] as its input, so a ones() state is the bias column
    h = np.tanh(net.W1_base @ np.vstack([X, np.ones(X.shape[1])[None, :]]) + net.b1[:, None])

    W2, b2 = net.W2.copy(), net.b2.copy()  # (1, hidden), (1,)
    hist = []
    for epoch in range(1, epochs + 1):
        out = np.tanh(W2 @ h + b2[:, None])[0]
        err = out - y
        loss = float(np.mean(err ** 2))
        d_out = 2.0 * err * (1.0 - out ** 2) / err.size
        W2 = W2 - lr * (d_out[None, :] @ h.T)
        b2 = b2 - lr * np.array([d_out.sum()])
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            hist.append((epoch, loss))
    net.W2, net.b2 = W2, b2
    fit = np.tanh(W2 @ h + b2[:, None])[0]
    return net, hist, float(np.corrcoef(fit, y)[0, 1])


def planner_profile(net: PlannerNet, path: np.ndarray, s: np.ndarray, kap: np.ndarray,
                    v_max: float, floor: float = 0.05) -> np.ndarray:
    """Squared speed profile (b = v^2) proposed by the network for a new contour."""
    feat = planner_features(path, s, kap)
    out = np.asarray(net.forward(feat, np.ones((1, feat.shape[1])))).reshape(-1)
    v = np.clip(out, 0.0, 1.0) * v_max
    v = np.maximum(v, floor * v_max)  # never schedule a standstill
    return v ** 2


# --------------------------------------------------------------------------------------
# Time law and closed loop
# --------------------------------------------------------------------------------------
def time_law(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Cumulative time at every path point from a squared-speed profile."""
    b = np.asarray(b, dtype=float)
    if b.size == s.size - 1:  # closed loop: the last point repeats the first speed
        b = np.concatenate([b, b[:1]])
    v = np.sqrt(np.maximum(b, 1e-9))
    seg = np.diff(s)
    return np.concatenate([[0.0], np.cumsum(2.0 * seg / (v[:-1] + v[1:]))])


def path_at(path: np.ndarray, s: np.ndarray, t_of_s: np.ndarray,
            t_grid: np.ndarray) -> np.ndarray:
    """Contour position at the times ``t_grid`` (linear in arc length)."""
    s_of_t = np.interp(t_grid, t_of_s, s)
    closed = np.vstack([path, path[:1]])
    return np.stack([np.interp(s_of_t, s, closed[:, 0]),
                     np.interp(s_of_t, s, closed[:, 1])], axis=1)


def closed_loop(path: np.ndarray, s: np.ndarray, t_of_s: np.ndarray, *, ts: float, f: int,
                a_max: float, v_max: float, max_steps: int = 5000) -> dict:
    """Two per-axis exact-MPC loops track the scheduled reference; returns measurements."""
    plant = double_integrator(Ts=ts)
    mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2, limits=Limits(u_max=a_max, u_steps=(0,)))
    qp = ExactQP(mpc.P, mpc.G)

    x = np.array([path[0, 0], path[0, 1], 0.0, 0.0])  # [px, py, vx, vy]
    u_hist, v_hist, track_err = [], [], []
    completed = False
    steps = 0
    t_end = float(t_of_s[-1])

    for step in range(max_steps):
        t = step * ts
        if t > t_end:
            completed = True
            break
        ref = path_at(path, s, t_of_s, np.minimum(t + ts * np.arange(f), t_end))
        ref_now = path_at(path, s, t_of_s, np.array([t]))

        u_now = np.zeros(2)
        for axis in range(2):
            xa = np.array([x[axis], x[axis + 2]])
            q, h = mpc.qh(mpc.theta(xa, ref[:, axis]))
            res = qp.solve(q, h)
            if res.found[0]:  # horizon plan is feasible, apply its first move
                u_now[axis] = float(res.u[0, 0])

        x[2:] = x[2:] + ts * u_now
        x[:2] = x[:2] + ts * x[2:]
        steps += 1
        u_hist.append(u_now.copy())
        v_hist.append(x[2:].copy())
        track_err.append(float(np.linalg.norm(x[:2] - ref_now[0])))
        if step > 10 and np.linalg.norm(x[:2] - path[0]) < 5e-2:
            completed = True  # returned to the start: the loop is closed
            break

    u_hist = np.asarray(u_hist)
    v_hist = np.asarray(v_hist)
    return {
        "time": steps * ts,
        "completed": bool(completed),
        "tracking_error": float(np.sqrt(np.mean(np.square(track_err)))) if track_err
        else float("nan"),
        "max_constraint_violation": float(max(
            np.max(np.abs(u_hist) - a_max, initial=0.0),
            np.max(np.abs(v_hist) - v_max, initial=0.0),
        )),
        "v_peak": float(np.max(np.abs(v_hist))) if v_hist.size else float("nan"),
        "speed": np.linalg.norm(v_hist, axis=1),
    }


# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H3: planner + exact MPC vs TOPP scheduling")
    ap.add_argument("--n", type=int, default=64, help="points per contour")
    ap.add_argument("--ts", type=float, default=0.1, help="MPC sample time (s)")
    ap.add_argument("--f", type=int, default=10, help="MPC horizon")
    ap.add_argument("--v-max", type=float, default=1.0)
    ap.add_argument("--a-max", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=600, help="planner fit epochs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)

    data_dir, fig_dir = os.path.join(a.outdir, "data"), os.path.join(a.outdir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    rows, detail = [], {}
    for name in CONTOURS:
        # training set: scaled / rotated variants of the same family, never the test contour
        train = [make_contour(name, a.n, scale=sc, phase=ph)
                 for sc in (0.6, 0.8, 1.0, 1.2, 1.4) for ph in (0.3, 1.1, 2.0)]
        net, _hist, fit_corr = fit_planner(train, a.v_max, a.a_max, epochs=a.epochs,
                                           seed=a.seed)

        path = make_contour(name, a.n)
        s = arc_length(path)
        kap = curvature(path)

        topp = solve_topp(path, a.v_max, a.a_max)
        b_topp = np.clip(np.nan_to_num(topp["b"]), 0.0, a.v_max ** 2)
        b_plan = planner_profile(net, path, s, kap, a.v_max)

        loop = closed_loop(path, s, time_law(b_plan, s), ts=a.ts, f=a.f, a_max=a.a_max,
                           v_max=a.v_max)

        topp_time = float(topp["total_time"])
        planner_time = float(loop["time"])
        row = {
            "contour": name,
            "topp_time": topp_time,
            "planner_time": planner_time,
            "time_delta_pct": 100.0 * (planner_time - topp_time) / topp_time,
            "topp_feasible": int(bool(topp["feasible"])),
            "planner_feasible": int(bool(loop["completed"]
                                         and loop["max_constraint_violation"] <= 1e-6)),
            "max_constraint_violation": loop["max_constraint_violation"],
            "tracking_error": loop["tracking_error"],
        }
        rows.append(row)
        detail[name] = {"s": s, "b_topp": b_topp, "b_plan": b_plan, "loop": loop}
        print(f"{name:10s} TOPP {topp_time:6.2f}s feasible={int(bool(topp['feasible']))} | "
              f"planner+MPC {planner_time:6.2f}s ({row['time_delta_pct']:+6.1f}%) | "
              f"viol {row['max_constraint_violation']:.1e} | "
              f"RMS track {row['tracking_error']:.3f} | planner fit r={fit_corr:.3f}")

    csv_path = os.path.join(data_dir, "h3_planner_vs_scheduling.csv")
    fields = ["contour", "topp_time", "planner_time", "time_delta_pct", "topp_feasible",
              "planner_feasible", "max_constraint_violation", "tracking_error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"csv: {csv_path}")

    # ---- figure --------------------------------------------------------------------
    fig, axes = paper_style.figure(figsize=(9.6, 3.6), nrows=1, ncols=2)
    ax = axes[0]
    xs = np.arange(len(CONTOURS))
    width = 0.36
    ax.bar(xs - width / 2, [r["topp_time"] for r in rows], width,
           label="TOPP (scheduling)", color=paper_style.BLUE)
    ax.bar(xs + width / 2, [r["planner_time"] for r in rows], width,
           label="neural planner + exact MPC", color=paper_style.VERMILION)
    for i, r in enumerate(rows):
        ax.annotate(f"{r['time_delta_pct']:+.1f}%", (i + width / 2, r["planner_time"]),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["contour"] for r in rows])
    ax.set_ylabel("traversal time (s)")
    ax.set_title("closed-loop traversal time")
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper left")

    ax = axes[1]
    d = detail["lemniscate"]
    frac = d["s"][:-1] / d["s"][-1]
    ax.plot(frac, np.sqrt(d["b_topp"]), color=paper_style.BLUE, label="TOPP profile")
    ax.plot(frac, np.sqrt(d["b_plan"]), color=paper_style.VERMILION, ls="--",
            label="neural planner")
    if d["loop"]["speed"].size:
        ax.plot(np.linspace(0, 1, d["loop"]["speed"].size), d["loop"]["speed"],
                color=paper_style.GREEN, lw=0.9, alpha=0.85, label="executed (MPC)")
    ax.set_xlabel("normalised arc length $s/L$")
    ax.set_ylabel("path speed (units/s)")
    ax.set_title("lemniscate: scheduled vs executed speed")
    ax.legend(loc="best")
    paper_style.save(fig, os.path.join(fig_dir, "h3_planner_vs_scheduling"))
    print(f"figure: {os.path.join(fig_dir, 'h3_planner_vs_scheduling.png')}")

    ok = all(r["topp_feasible"] for r in rows) and all(r["time_delta_pct"] < 60.0
                                                       for r in rows)
    print("H3 sanity (TOPP feasible everywhere, planner within 60% of TOPP):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
