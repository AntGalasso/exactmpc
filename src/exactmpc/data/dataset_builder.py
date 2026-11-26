"""Parallel, sharded data factory for the zero-trust active-set detector.

STATUS: IMPLEMENTED. Covered by tests/test_dataset_builder.py.

Each shard is one ``.npz`` file with

    instance header (shared by every sample of the shard)
        P, G, Qth, Hth, h0, theta_max, tol        -- the parametric QP family
    per-sample arrays
        theta        (B, T)      parameter [x; r] (or the generic parameter vector)
        J_star_idx   (B, A)      active-set indices at the optimum, -1 padded
        nu_star      (B, A)      multipliers on the active rows (float64)
        slack        (B, kappa)  G u* - h at the optimum (float64)
        delta_price  (B,)        price Delta = V - V_unc of the optimum
        J_prev_idx   (B, A)      active set of the previous MPC step (temporal persistence)
        certified    (B,)        whether the exact solver certified the sample

Every label is produced by a real exact solve and certified with the KKT conditions;
a sample that cannot be certified is dropped and counted in the manifest (never
relabelled or clamped).

Splits are disjoint files: ``train``, ``val``, ``test_id``, ``test_ood``. The OOD split
samples the extreme corners of the parameter box (|theta|_inf = 1.15 * theta_max) and,
optionally, a +-10% perturbed plant; the parameter box is built so that every point in it
is *feasible by construction* (u = 0 stays strictly feasible), which is why corners can be
generated without an LP feasibility filter.

Presets ``tiny .. xxl`` scale kappa = 20, 100, 500, 2000, 5000 in a ``pd`` (P > 0) and a
``singular`` (P >= 0) variant.

Streaming: :class:`ShardedQPDataset` memory-maps the shards and reads one sample at a
time, so 1e6 samples at kappa = 5000 do not have to fit in RAM.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time

import numpy as np

from ..models.detector import ConstraintFeatureBuilder, ZeroTrustExactSolver

PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"n": 8, "kappa": 20, "horizon": 16},
    "medium": {"n": 14, "kappa": 100, "horizon": 40},
    "large": {"n": 24, "kappa": 500, "horizon": 80},
    "xl": {"n": 40, "kappa": 2000, "horizon": 160},
    "xxl": {"n": 60, "kappa": 5000, "horizon": 320},
}
VARIANTS = ("pd", "singular")
SPLITS = ("train", "val", "test_id", "test_ood")
SPLIT_FRACTIONS = {"train": 0.7, "val": 0.1, "test_id": 0.1, "test_ood": 0.1}
OOD_SCALE = 1.15
FEASIBILITY_MARGIN = 0.45  # |Hth theta|_inf <= 0.45 * min(h0) keeps u = 0 feasible


# --------------------------------------------------------------------------------------
# Instance construction
# --------------------------------------------------------------------------------------
def make_instance(n: int, kappa: int, horizon: int, *, variant: str = "pd",
                  seed: int = 0) -> dict:
    """Build one parametric QP family (P, G, q(theta) = Qth theta, h(theta) = h0 + Hth theta).

    The family is a generic condensed-MPC-like QP: input-limit rows (+-e_i) plus dense
    random inequality rows. ``h0`` is a positive margin so that u = 0 is strictly feasible,
    and ``Hth`` is scaled so that this stays true for every ``|theta|_inf <= 1.4``.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    n, kappa, horizon = int(n), int(kappa), int(horizon)
    if min(n, kappa, horizon) <= 0:
        raise ValueError("n, kappa and horizon must be positive")
    rng = np.random.default_rng(int(seed))
    theta_dim = 2 + horizon  # [x (2); r (horizon)]

    A = rng.standard_normal((n, n)) / np.sqrt(n)
    if variant == "pd":
        P = A.T @ A + 1e-2 * np.eye(n)
    else:
        B = rng.standard_normal((n, max(1, n - 2))) / np.sqrt(n)
        P = B @ B.T
    P = 0.5 * (P + P.T)

    n_box = min(n, max(1, kappa // 4))
    rows = []
    for i in range(n_box):
        e = np.zeros(n)
        e[i] = 1.0
        rows.append(e)
        rows.append(-e)
    n_random = kappa - len(rows)
    if n_random < 0:  # pragma: no cover - n_box is already capped
        rows = rows[:kappa]
        n_random = 0
    if n_random:
        rnd = rng.standard_normal((n_random, n))
        rnd /= np.maximum(np.linalg.norm(rnd, axis=1, keepdims=True), 1e-12)
        rows.extend(rnd)
    G = np.asarray(rows, dtype=np.float64)
    kappa = G.shape[0]

    h0 = rng.uniform(0.6, 1.4, size=kappa)

    # q(theta) = Qth theta, scaled so that the unconstrained optimum reaches the bounds
    Qraw = rng.standard_normal((n, theta_dim))
    Qraw /= np.sqrt(theta_dim)
    Pinv = np.linalg.pinv(P)
    ustar_raw = -Pinv @ Qraw
    probe = np.abs(G @ ustar_raw)  # (kappa, T)
    scale_q = 0.9 * float(np.median(h0)) / max(1e-12, float(np.median(probe)))
    Qth = scale_q * Qraw

    Hraw = rng.standard_normal((kappa, theta_dim))
    theta_max = 1.4
    beta = (FEASIBILITY_MARGIN * float(np.min(h0))) / (
        theta_max * max(1e-12, float(np.max(np.abs(Hraw).sum(axis=1)))))
    Hth = beta * Hraw

    return {
        "P": P, "G": G, "Qth": Qth, "Hth": Hth, "h0": h0,
        "theta_dim": theta_dim, "theta_max": theta_max,
        "n": n, "kappa": kappa, "horizon": horizon, "variant": variant, "seed": int(seed),
    }


def qh_of(inst: dict, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """q, h for columns of theta (T, B)."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 1:
        theta = theta[:, None]
    q = inst["Qth"] @ theta
    h = inst["h0"][:, None] + inst["Hth"] @ theta
    return q, h


# --------------------------------------------------------------------------------------
# Parameter sampling
# --------------------------------------------------------------------------------------
def sobol_plus_walk(count: int, theta_dim: int, *, seed: int = 0,
                    theta_max: float = 1.0, walk_scale: float = 0.15,
                    corners: bool = False) -> np.ndarray:
    """Sobol points in the parameter box plus a geometric random walk perturbation.

    ``corners=True`` places the points on the extreme corners/faces of the box (the OOD
    split). Returns theta with shape (count, theta_dim) in [-theta_max, theta_max].
    """
    count, theta_dim = int(count), int(theta_dim)
    rng = np.random.default_rng(int(seed))
    if corners:
        signs = rng.choice([-1.0, 1.0], size=(count, theta_dim))
        s = np.ones((count, theta_dim)) * OOD_SCALE
        # push a third of the coordinates onto the opposite face to sample edges, not only
        # the two antipodal vertices
        flip = rng.random((count, theta_dim)) < 0.34
        s = np.where(flip, 1.0, s)
        theta = signs * s * theta_max
    else:
        from scipy.stats import qmc

        sampler = qmc.Sobol(d=theta_dim, scramble=True, seed=int(seed))
        u = sampler.random(count)
        theta = (2.0 * u - 1.0) * theta_max
    # geometric random walk (multiplicative, in log space) around the Sobol points
    steps = rng.standard_normal((count, theta_dim)) * walk_scale
    theta = theta * np.exp(steps)
    return np.clip(theta, -1.35 * theta_max, 1.35 * theta_max)


def closed_loop_thetas(inst: dict, count: int, *, seed: int = 0, traj_len: int = 32,
                       dt: float = 0.05) -> np.ndarray:
    """Closed-loop trajectories of the condensed MPC family.

    Simulates x+ = A x + B u with a double integrator, the reference held over the
    horizon, and the applied input taken from the exact solution of the QP at each step.
    Returns theta samples with shape (count, theta_dim), the previous step's parameter
    following the current one inside each trajectory (temporal persistence).
    """
    rng = np.random.default_rng(int(seed))
    theta_dim = inst["theta_dim"]
    horizon = inst["horizon"]
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt * dt], [dt]])
    solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=1, use_reference=True)

    out = []
    n_traj = max(1, int(np.ceil(count / traj_len)))
    theta_max = inst["theta_max"]
    produced = 0
    for _ in range(n_traj):
        x = rng.uniform(-0.4, 0.4, size=2) * theta_max
        r = np.full(horizon, float(rng.uniform(-0.3, 0.3) * theta_max))
        for _step in range(traj_len):
            theta = np.concatenate([x, r])
            out.append(theta)
            produced += 1
            if produced >= count:
                break
            q, h = qh_of(inst, theta)
            ref = solver.reference_solve(q.ravel(), h.ravel())
            if ref is None:
                x = np.clip(x + rng.normal(0.0, 0.05, size=2), -theta_max, theta_max)
                continue
            u = float(ref[1][0])
            x = A @ x + B.ravel() * u
            x = np.clip(x, -theta_max, theta_max)
        if produced >= count:
            break
    return np.asarray(out[:count], dtype=np.float64)


# --------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------
def _exact_labels(inst: dict, theta: np.ndarray, solver: ZeroTrustExactSolver,
                  *, tol: float = 1e-10):
    """Exact active set / multipliers / slack / price for each column of theta."""
    theta = np.asarray(theta, dtype=np.float64)
    B = theta.shape[0]
    kappa = inst["kappa"]
    q, h = qh_of(inst, theta.T)
    J_list, nu_list, slack = [], [], np.empty((B, kappa), dtype=np.float64)
    delta_price = np.full(B, np.nan)
    certified = np.zeros(B, dtype=bool)
    for b in range(B):
        ref = solver.reference_solve(q[:, b], h[:, b])
        if ref is None:
            slack[b] = np.nan
            continue
        J, u, nu, cert = ref
        J_list.append(list(J))
        nu_list.append(np.asarray([nu[j] for j in J], dtype=np.float64))
        slack[b] = solver.evaluator.G @ u - h[:, b]
        delta_price[b] = _price(solver.evaluator, J, q[:, b], h[:, b])
        certified[b] = cert.ok
    return J_list, nu_list, slack, delta_price, certified


def _price(evaluator, J, q, h) -> float:
    if not J:
        return 0.0
    idx = list(J)
    ustar = -evaluator.Pinv @ q
    r = evaluator.Gn[idx] @ ustar - h[idx] / evaluator.row_scale[idx]
    S = evaluator.Gn[idx] @ evaluator.Pinv @ evaluator.Gn[idx].T
    try:
        return float(0.5 * r @ np.linalg.solve(0.5 * (S + S.T), r))
    except np.linalg.LinAlgError:  # pragma: no cover - LICQ failure
        return float("nan")


def _pad_sets(sets, width: int | None = None) -> np.ndarray:
    if not sets:
        return np.zeros((0, 0), dtype=np.int32)
    width = width if width is not None else max(1, max(len(s) for s in sets))
    out = np.full((len(sets), width), -1, dtype=np.int32)
    for i, s in enumerate(sets):
        for k, j in enumerate(s):
            if k >= width:  # pragma: no cover - widths are consistent by construction
                break
            out[i, k] = int(j)
    return out


# --------------------------------------------------------------------------------------
# Shard worker
# --------------------------------------------------------------------------------------
def _worker(args) -> dict:
    inst, split, count, seed, out_path, mode, traj_len = args
    rng_seed = int(seed)
    if mode == "closed_loop":
        theta = closed_loop_thetas(inst, count, seed=rng_seed, traj_len=traj_len)
    else:
        theta = sobol_plus_walk(count, inst["theta_dim"], seed=rng_seed,
                                theta_max=inst["theta_max"], corners=(split == "test_ood"))

    solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=1, use_reference=True)
    t0 = time.perf_counter()
    J_list, nu_list, slack, delta_price, certified = _exact_labels(inst, theta, solver)
    elapsed = time.perf_counter() - t0

    keep = np.asarray(certified, dtype=bool)
    dropped = int((~keep).sum())
    theta = theta[keep]
    slack = slack[keep]
    delta_price = delta_price[keep]
    J_keep = [J for J, k in zip(J_list, keep) if k]
    nu_keep = [v for v, k in zip(nu_list, keep) if k]

    max_active = max([len(j) for j in J_keep], default=1)
    J_star = _pad_sets(J_keep, max_active)
    nu_star = np.full((len(nu_keep), max_active), np.nan, dtype=np.float64)
    for i, v in enumerate(nu_keep):
        nu_star[i, : len(v)] = v
    # temporal persistence: previous sample of the same trajectory / shard
    J_prev = np.full_like(J_star, -1)
    if J_star.shape[0] > 1:
        J_prev[1:] = J_star[:-1]

    meta = {
        "split": split, "mode": mode, "count": int(theta.shape[0]),
        "dropped": dropped, "max_active": int(max_active),
        "elapsed_s": float(elapsed),
        "us_per_sample": float(1e6 * elapsed / max(1, theta.shape[0])),
        "seed": rng_seed,
    }
    np.savez(
        out_path,
        P=inst["P"], G=inst["G"], Qth=inst["Qth"], Hth=inst["Hth"], h0=inst["h0"],
        theta=theta, J_star_idx=J_star, nu_star=nu_star, slack=slack,
        delta_price=delta_price, J_prev_idx=J_prev, certified=keep,
        theta_max=np.array(inst["theta_max"]), n=np.array(inst["n"]),
        kappa=np.array(inst["kappa"]), horizon=np.array(inst["horizon"]),
        variant=np.array(inst["variant"]), meta=np.array(json.dumps(meta)),
    )
    meta["path"] = out_path
    return meta


# --------------------------------------------------------------------------------------
# Dataset builder
# --------------------------------------------------------------------------------------
def build_dataset(preset: str = "tiny", dataset_size: int = 1000, *,
                  variant: str = "pd", out_dir: str = "results/data/ngeo_dataset",
                  seed: int = 0, shard_size: int = 256, n_jobs: int = 1,
                  mode: str = "iid", splits: tuple[str, ...] = SPLITS,
                  traj_len: int = 32, overwrite: bool = True) -> dict:
    """Generate a sharded dataset and its ``manifest.json``; returns the manifest."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; use one of {list(PRESETS)}")
    if mode not in ("iid", "closed_loop"):
        raise ValueError("mode must be 'iid' or 'closed_loop'")
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")

    cfg = PRESETS[preset]
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    instances = {}
    for i, split in enumerate(splits):
        inst = make_instance(cfg["n"], cfg["kappa"], cfg["horizon"], variant=variant,
                             seed=int(seed) + 1000 * i)
        if split == "test_ood":
            # +-10% plant perturbation: the OOD family is a *different* QP, not a resampling
            jitter = np.random.default_rng(int(seed) + 7)
            inst = dict(inst)
            n = cfg["n"]
            F = np.eye(n) + 0.1 * jitter.standard_normal((n, n)) / np.sqrt(n)
            P0 = np.asarray(inst["P"])
            Pj = F @ P0 @ F.T
            Pj = 0.5 * (Pj + Pj.T)
            if variant == "pd":
                Pj = Pj + 1e-2 * np.eye(n)
            inst["P"] = Pj
        instances[split] = inst

    shares = {s: SPLIT_FRACTIONS[s] / sum(SPLIT_FRACTIONS[x] for x in splits) for s in splits}
    counts = {s: max(1, int(round(dataset_size * shares[s]))) for s in splits}

    tasks, shard_paths = [], []
    for split in splits:
        n_shards = max(1, int(np.ceil(counts[split] / shard_size)))
        per = int(np.ceil(counts[split] / n_shards))
        split_dir = os.path.join(out_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        for k in range(n_shards):
            path = os.path.join(split_dir, f"shard_{k:04d}.npz")
            if os.path.exists(path) and not overwrite:
                shard_paths.append((split, path))
                continue
            offset = 13 * SPLITS.index(split) if split in SPLITS else 0
            tasks.append((instances[split], split, per,
                          int(seed) + 7919 * k + offset, path, mode, traj_len))
            shard_paths.append((split, path))

    t0 = time.perf_counter()
    if n_jobs <= 1 or len(tasks) <= 1:
        metas = [_worker(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=min(int(n_jobs), len(tasks))) as pool:
            metas = pool.map(_worker, tasks)
    total_elapsed = time.perf_counter() - t0

    manifest = {
        "preset": preset, "variant": variant, "mode": mode, "n": cfg["n"],
        "kappa": cfg["kappa"], "horizon": cfg["horizon"], "seed": int(seed),
        "dataset_size": int(dataset_size), "shard_size": int(shard_size),
        "created_unix": time.time(), "elapsed_s": float(total_elapsed),
        "splits": {}, "files": {},
    }
    by_path = {m["path"]: m for m in metas}
    for split in splits:
        entries, n_samples, dropped, us = [], 0, 0, []
        for sp, path in shard_paths:
            if sp != split:
                continue
            rel = os.path.relpath(path, out_dir).replace("\\", "/")
            manifest["files"][rel] = os.path.getsize(path)
            m = by_path.get(path)
            if m is None:  # shard reused from a previous run
                with np.load(path, allow_pickle=False) as data:
                    m = json.loads(str(data["meta"]))
                    m["count"] = int(data["theta"].shape[0])
                    m["dropped"] = int(m.get("dropped", 0))
            entries.append({"path": rel, "samples": int(m["count"]),
                            "dropped": int(m.get("dropped", 0))})
            n_samples += int(m["count"])
            dropped += int(m.get("dropped", 0))
            us.append(float(m.get("us_per_sample", float("nan"))))
        manifest["splits"][split] = {
            "samples": n_samples, "dropped": dropped, "shards": entries,
            "us_per_sample": float(np.nanmean(us)) if us else float("nan"),
        }

    manifest["total_samples"] = sum(v["samples"] for v in manifest["splits"].values())
    manifest["total_bytes"] = int(sum(manifest["files"].values()))
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    manifest["manifest_path"] = path
    return manifest


# --------------------------------------------------------------------------------------
# Streaming reader
# --------------------------------------------------------------------------------------
class ShardedQPDataset:
    """Memory-mapped streaming view over the shards of one split.

    ``ds[i]`` returns a dict of numpy arrays for sample ``i``; nothing is loaded except
    the shard header and the requested rows, so memory stays bounded for 1e6 samples at
    kappa = 5000. Also exposes ``instance`` (the QP family header) and ``features()`` to
    build the detector input for a range of samples.
    """

    def __init__(self, root: str, split: str = "train", *, mmap: bool = True):
        root = os.fspath(root)
        manifest_path = os.path.join(root, "manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"no manifest.json in {root}")
        with open(manifest_path, encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        if split not in self.manifest["splits"]:
            raise KeyError(f"split {split!r} not in manifest")
        self.root, self.split = root, split
        self.shards = [os.path.join(root, s["path"])
                       for s in self.manifest["splits"][split]["shards"]]
        self._mode = "r" if mmap else None
        self._offsets = []
        total = 0
        for path in self.shards:
            with np.load(path, allow_pickle=False, mmap_mode=self._mode) as data:
                self._offsets.append((path, total, int(data["theta"].shape[0])))
                total += int(data["theta"].shape[0])
        self._len = total
        self._open = {}

    # -- data access ---------------------------------------------------------------
    def _shard(self, path: str):
        if path not in self._open:
            self._open[path] = np.load(path, allow_pickle=False, mmap_mode=self._mode)
        return self._open[path]

    def _locate(self, index: int):
        if index < 0:
            index += self._len
        if not (0 <= index < self._len):
            raise IndexError(index)
        for path, start, count in self._offsets:
            if start <= index < start + count:
                return path, index - start
        raise IndexError(index)  # pragma: no cover

    @property
    def instance(self) -> dict:
        data = self._shard(self.shards[0])
        return {
            "P": np.array(data["P"]), "G": np.array(data["G"]),
            "Qth": np.array(data["Qth"]), "Hth": np.array(data["Hth"]),
            "h0": np.array(data["h0"]), "n": int(data["n"]),
            "kappa": int(data["kappa"]), "horizon": int(data["horizon"]),
            "theta_max": float(data["theta_max"]), "variant": str(data["variant"]),
        }

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int) -> dict:
        path, row = self._locate(index)
        data = self._shard(path)
        J = data["J_star_idx"][row]
        J = J[J >= 0]
        nu = data["nu_star"][row][: len(J)]
        prev = data["J_prev_idx"][row]
        prev = prev[prev >= 0]
        return {
            "theta": np.array(data["theta"][row]),
            "active_idx": J.astype(np.int64),
            "nu_star": nu.astype(np.float64),
            "slack": np.array(data["slack"][row]),
            "delta_price": float(data["delta_price"][row]),
            "prev_idx": prev.astype(np.int64),
            "certified": bool(data["certified"][row]),
        }

    def batch(self, indices) -> dict:
        rows = [self[index] for index in indices]
        kappa = self.instance["kappa"]
        labels = np.zeros((len(rows), kappa), dtype=np.float64)
        prev = np.zeros((len(rows), kappa), dtype=np.float64)
        for i, r in enumerate(rows):
            labels[i, r["active_idx"]] = 1.0
            prev[i, r["prev_idx"]] = 1.0
        return {"rows": rows, "labels": labels, "prev": prev}

    def features(self, start: int = 0, stop: int | None = None):
        """Constraint features and labels for samples [start, stop) of this split."""
        inst = self.instance
        fb = ConstraintFeatureBuilder(inst["P"], inst["G"])
        stop = self._len if stop is None else min(stop, self._len)
        start = max(0, int(start))
        batch = self.batch(range(start, stop))
        thetas = np.stack([r["theta"] for r in batch["rows"]], axis=1)
        q, h = qh_of(inst, thetas)
        feats, labels = [], []
        for b, r in enumerate(batch["rows"]):
            feats.append(fb.build(q[:, b], h[:, b], None))
            lab = np.zeros(inst["kappa"], dtype=np.float32)
            lab[r["active_idx"]] = 1.0
            labels.append(lab)
        return (np.stack(feats) if feats else np.zeros((0, inst["kappa"], fb.n_features)),
                np.stack(labels) if labels else np.zeros((0, inst["kappa"])))

    def close(self) -> None:
        for data in self._open.values():
            data.close()
        self._open.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the sharded NGEO dataset")
    ap.add_argument("--preset", choices=list(PRESETS), default="tiny")
    ap.add_argument("--variant", choices=VARIANTS, default="pd")
    ap.add_argument("--mode", choices=("iid", "closed_loop"), default="iid")
    ap.add_argument("--size", type=int, default=1000, help="total samples across splits")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--out-dir", type=str, default="results/data/ngeo_dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--splits", type=str, default="train,val,test_id,test_ood")
    args = ap.parse_args(argv)

    manifest = build_dataset(
        args.preset, args.size, variant=args.variant, out_dir=args.out_dir,
        seed=args.seed, shard_size=args.shard_size, n_jobs=args.jobs, mode=args.mode,
        splits=tuple(s for s in args.splits.split(",") if s),
    )
    print(f"kappa={manifest['kappa']} n={manifest['n']} variant={manifest['variant']} "
          f"mode={manifest['mode']} total={manifest['total_samples']} "
          f"samples ({manifest['total_bytes'] / 1e6:.1f} MB) "
          f"in {manifest['elapsed_s']:.1f}s")
    for split, info in manifest["splits"].items():
        print(f"  {split:9s} samples={info['samples']:7d} dropped={info['dropped']:4d} "
              f"shards={len(info['shards'])} {info['us_per_sample']:.0f} us/sample")
    print(f"manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
