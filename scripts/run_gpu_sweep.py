"""Local / cloud GPU sweep for the custom PyTorch detector (no HTTP, no credits).

Runs the real training loop of ``scripts/train_cluster.py`` (torchrun, DDP, AMP) over
the scaling grid arch x parameter scale x kappa, on whatever machine you launch it
from: a workstation with one GPU, or a rented multi-GPU box. Every dataset is built
locally with ``dataset_builder.build_dataset`` and every number written to
``<out-root>/<run_id>/summary.csv`` comes from a measured run.

    # see the exact commands without spending compute
    python scripts/run_gpu_sweep.py --archs resnet,transformer,ssm \\
        --param-scales 100K,1M --kappas 20,100 --dataset-sizes 10000 --dry-run

    # real sweep on 4 GPUs
    python scripts/run_gpu_sweep.py --gpus 4 --param-scales 100K,1M,10M \\
        --kappas 20,100,500 --dataset-sizes 10000,100000 --epochs 20

    # aggregate the measured runs with the H8 scaling-law analysis
    python experiments/h8_scaling_laws.py --runs results/runs/gpu_sweep --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from exactmpc.data.dataset_builder import PRESETS, build_dataset  # noqa: E402

ARCHS = ("resnet", "transformer", "ssm")
PARAM_SCALES = ("100K", "1M", "10M", "50M")
DEFAULT_KAPPAS = (20, 100, 500)


def _preset_for_kappa(kappa: int) -> str:
    """Closest dataset preset for a constraint count."""
    return sorted(PRESETS.items(), key=lambda kv: abs(kv[1]["kappa"] - int(kappa)))[0][0]


def _split_csv(value: str, cast=str) -> list:
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def build_plan(*, archs, param_scales, kappas, dataset_sizes) -> list[dict]:
    """Cross product of the sweep axes, one entry per training run."""
    plan = []
    for kappa in kappas:
        preset = _preset_for_kappa(kappa)
        for size in dataset_sizes:
            for arch in archs:
                for scale in param_scales:
                    run_id = f"{preset}-k{kappa}-{arch}-{scale}-n{size}"
                    plan.append({"run_id": run_id, "preset": preset, "arch": arch,
                                 "param_scale": scale, "kappa": int(kappa),
                                 "dataset_size": int(size)})
    return plan


def ensure_dataset(run: dict, *, data_root: str, seed: int, n_jobs: int,
                   shard_size: int) -> str:
    """Build the sharded dataset for this kappa if it is not there yet; return its dir."""
    data_dir = os.path.join(data_root, f"{run['preset']}_k{kappa_of(run)}")
    manifest = os.path.join(data_dir, "manifest.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as fh:
            man = json.load(fh)
        if int(man.get("total_samples", 0)) >= run["dataset_size"]:
            return data_dir
    build_dataset(run["preset"], run["dataset_size"], out_dir=data_dir, seed=seed,
                  shard_size=shard_size, n_jobs=n_jobs, overwrite=True)
    return data_dir


def kappa_of(run: dict) -> int:
    return int(run["kappa"])


def run_command(run: dict, *, data_dir: str, out_dir: str, gpus: int, epochs: int,
                batch_size: int, extra: list[str] | None = None) -> list[str]:
    """The exact torchrun command for one run (also used by --dry-run)."""
    return [
        sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={gpus}",
        os.path.join(HERE, "train_cluster.py"),
        "--data-dir", data_dir,
        "--arch", run["arch"],
        "--param-scale", run["param_scale"],
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--amp", "bf16",
        "--mine-hard-negatives",
        "--run-id", run["run_id"],
        "--out-dir", out_dir,
        *(extra or []),
    ]


def _read_summary(run_dir: str) -> dict:
    path = os.path.join(run_dir, "summary.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.DictReader(fh))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the NGEO detector scaling sweep on GPUs")
    ap.add_argument("--archs", default=",".join(ARCHS))
    ap.add_argument("--param-scales", default="100K,1M")
    ap.add_argument("--kappas", default=",".join(str(k) for k in DEFAULT_KAPPAS))
    ap.add_argument("--dataset-sizes", default="10000")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data-root", default=os.path.join("results", "data", "gpu_sweep"))
    ap.add_argument("--out-root", default=os.path.join("results", "runs", "gpu_sweep"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1, help="dataset builder workers")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--eval-samples", type=int, default=128)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--no-build-data", action="store_true",
                    help="fail instead of generating a missing dataset")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if args.gpus <= 0:
        print("error: --gpus must be positive", file=sys.stderr)
        return 2
    plan = build_plan(archs=_split_csv(args.archs),
                      param_scales=_split_csv(args.param_scales),
                      kappas=_split_csv(args.kappas, int),
                      dataset_sizes=_split_csv(args.dataset_sizes, int))
    if not plan:
        print("error: empty sweep plan", file=sys.stderr)
        return 2

    extra = ["--eval-samples", str(args.eval_samples), "--topk", str(args.topk),
             "--seed", str(args.seed)]
    if args.limit_train:
        extra += ["--limit-train", str(args.limit_train)]
    if args.limit_val:
        extra += ["--limit-val", str(args.limit_val)]

    print(f"{len(plan)} run(s): {args.archs} x {args.param_scales} x kappa "
          f"{args.kappas} x n {args.dataset_sizes}, {args.gpus} GPU(s) per run")

    if args.dry_run:
        for run in plan:
            data_dir = os.path.join(args.data_root, f"{run['preset']}_k{run['kappa']}")
            out_dir = os.path.join(args.out_root, run["run_id"])
            cmd = run_command(run, data_dir=data_dir, out_dir=out_dir, gpus=args.gpus,
                              epochs=args.epochs, batch_size=args.batch_size, extra=extra)
            print(f"  [{run['run_id']}]")
            print("    " + " ".join(cmd))
        print("dry run OK: plan printed, no dataset built, no GPU used")
        return 0

    os.makedirs(args.out_root, exist_ok=True)
    results, failures = [], 0
    sweep_csv = os.path.join(args.out_root, "sweep_summary.csv")
    for i, run in enumerate(plan, 1):
        out_dir = os.path.join(args.out_root, run["run_id"])
        print(f"[{i}/{len(plan)}] {run['run_id']}")
        if args.no_build_data:
            data_dir = os.path.join(args.data_root, f"{run['preset']}_k{run['kappa']}")
            if not os.path.exists(os.path.join(data_dir, "manifest.json")):
                print(f"  ! missing dataset {data_dir}", file=sys.stderr)
                failures += 1
                continue
        else:
            t_data = time.perf_counter()
            data_dir = ensure_dataset(run, data_root=args.data_root, seed=args.seed,
                                      n_jobs=args.n_jobs, shard_size=args.shard_size)
            print(f"  data: {data_dir} ({time.perf_counter() - t_data:.1f}s)")

        cmd = run_command(run, data_dir=data_dir, out_dir=out_dir, gpus=args.gpus,
                          epochs=args.epochs, batch_size=args.batch_size, extra=extra)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd)
        elapsed = time.perf_counter() - t0
        summary = _read_summary(out_dir)
        row = {**run, "elapsed_s": round(elapsed, 3), "returncode": proc.returncode,
               **summary}
        results.append(row)
        if proc.returncode != 0:
            failures += 1
            print(f"  ! training failed with exit code {proc.returncode}", file=sys.stderr)
        else:
            print(f"  ok in {elapsed:.1f}s: val_f1={summary.get('val_f1')} "
                  f"zt_topk={summary.get('zt_topk_hit_rate')} "
                  f"zt_fallback={summary.get('zt_fallback_rate')} "
                  f"zt_subopt={summary.get('zt_max_suboptimality')}")
        with open(sweep_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print(f"aggregate: {sweep_csv}")
    print(f"next: python experiments/h8_scaling_laws.py --runs {args.out_root}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"plan": plan, "results": results}, fh, indent=2)
    print(f"{len(results) - failures}/{len(plan)} run(s) completed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
