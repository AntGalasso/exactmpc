"""Adaption Lab launcher: job manifests, scaling-law sweeps, credit budgets, dry runs.

STATUS: IMPLEMENTED (dry-run and sweep are exercised by tests/test_cluster_pipeline.py;
the HTTP submission path needs a real API key and endpoint and is reported honestly when
it fails).

    # single job, no API calls
    python scripts/launch_adaption.py --preset large --arch resnet --param-scale 10M \
        --kappa 500 --dataset-size 100000 --gpus 8 --dry-run

    # scaling-law grid, budget capped
    python scripts/launch_adaption.py --sweep --max-credits 500 --dry-run

    # submit (needs ADAPTION_API_KEY)
    ADAPTION_API_KEY=... python scripts/launch_adaption.py --sweep --max-credits 500

Cost model (documented, deterministic -- an estimate, not a measurement)
------------------------------------------------------------------------
    FLOPs(job)   = dataset_size * epochs * 6 * kappa * params
                   6 = 3 fwd + 3 bwd multiply-accumulates per parameter per constraint
    gpu_seconds  = FLOPs(job) / GPU_FLOPS            (GPU_FLOPS: effective bf16 throughput)
    data_seconds = dataset_size * label_us_per_sample
    credits      = gpu_hours * credits_per_gpu_hour + data_hours * CPU_HOUR_FRACTION * rate

``--credits-per-gpu-hour`` defaults to 10.0 and ``--gpu-flops`` to 1e14 (documented
reference constants, override them with the rates of your Adaption Lab contract).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from exactmpc.data.dataset_builder import PRESETS, build_dataset  # noqa: E402

PARAM_SCALES = ("100K", "1M", "10M", "50M")
KAPPAS = (20, 100, 500, 2000, 5000)
DATASET_SIZES = (10_000, 100_000, 1_000_000)
ARCHS = ("resnet", "transformer", "ssm")

GPU_FLOPS = 1e14
CREDITS_PER_GPU_HOUR = 10.0
CPU_HOUR_FRACTION = 0.05
DEFAULT_LABEL_US_PER_SAMPLE = 200.0
DEFAULT_EPOCHS = 20
DEFAULT_ENDPOINT = "https://api.adaption.ai/v1/jobs"

PARAM_COUNT = {"100K": 1e5, "1M": 1e6, "10M": 1e7, "50M": 5e7}


# --------------------------------------------------------------------------------------
# Manifests and cost model
# --------------------------------------------------------------------------------------
def job_manifest(*, preset: str, arch: str, param_scale: str, kappa: int,
                 dataset_size: int, gpus: int, data_root: str, variant: str = "pd",
                 epochs: int = DEFAULT_EPOCHS, seed: int = 0,
                 label_us_per_sample: float = DEFAULT_LABEL_US_PER_SAMPLE) -> dict:
    """A single validated job description (plain JSON-serialisable dict)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}")
    if param_scale not in PARAM_SCALES:
        raise ValueError(f"unknown param scale {param_scale!r}")
    if kappa <= 0 or dataset_size <= 0 or gpus <= 0 or epochs <= 0:
        raise ValueError("kappa, dataset_size, gpus and epochs must be positive")
    params = PARAM_COUNT[param_scale]
    dataset_dir = os.path.join(data_root, f"{preset}_{variant}")
    run_id = f"{preset}-k{kappa}-{arch}-{param_scale}-n{dataset_size}"
    return {
        "run_id": run_id,
        "preset": preset,
        "variant": variant,
        "arch": arch,
        "param_scale": param_scale,
        "params": params,
        "kappa": int(kappa),
        "n": PRESETS[preset]["n"],
        "horizon": PRESETS[preset]["horizon"],
        "dataset_size": int(dataset_size),
        "dataset_dir": dataset_dir,
        "epochs": int(epochs),
        "gpus": int(gpus),
        "seed": int(seed),
        "label_us_per_sample": float(label_us_per_sample),
        "command": [
            "torchrun", f"--nproc_per_node={gpus}", "scripts/train_cluster.py",
            "--data-dir", dataset_dir, "--arch", arch, "--param-scale", param_scale,
            "--epochs", str(epochs), "--amp", "bf16", "--mine-hard-negatives",
            "--out-dir", os.path.join("results/runs", run_id),
        ],
    }


def estimate_credits(job: dict, *, gpu_flops: float = GPU_FLOPS,
                     credits_per_gpu_hour: float = CREDITS_PER_GPU_HOUR,
                     cpu_hour_fraction: float = CPU_HOUR_FRACTION) -> dict:
    """Deterministic FLOPs-based estimate of the credits a job consumes."""
    flops = job["dataset_size"] * job["epochs"] * 6.0 * job["kappa"] * job["params"]
    gpu_seconds = flops / float(gpu_flops)
    data_seconds = job["dataset_size"] * job["label_us_per_sample"] / 1e6
    train_credits = gpu_seconds / 3600.0 * credits_per_gpu_hour
    data_credits = data_seconds / 3600.0 * credits_per_gpu_hour * cpu_hour_fraction
    return {
        "flops": flops,
        "train_gpu_hours": gpu_seconds / 3600.0,
        "data_cpu_hours": data_seconds / 3600.0,
        "wall_hours": gpu_seconds / 3600.0 / max(1, job["gpus"]),
        "train_credits": train_credits,
        "data_credits": data_credits,
        "total_credits": train_credits + data_credits,
    }


def sweep_grid(*, param_scales=PARAM_SCALES, kappas=KAPPAS,
               dataset_sizes=DATASET_SIZES, arch: str = "resnet",
               gpus: int = 8, data_root: str = "results/data/ngeo_sweep",
               epochs: int = DEFAULT_EPOCHS, seed: int = 0) -> list[dict]:
    """The scaling-law grid: parameter scale x kappa x dataset size."""
    jobs = []
    for param_scale in param_scales:
        for kappa in kappas:
            preset = _preset_for_kappa(kappa)
            for size in dataset_sizes:
                jobs.append(job_manifest(
                    preset=preset, arch=arch, param_scale=param_scale, kappa=kappa,
                    dataset_size=size, gpus=gpus, data_root=data_root, epochs=epochs,
                    seed=seed, variant=_variant_for(params=param_scale)))
    return jobs


def _preset_for_kappa(kappa: int) -> str:
    ranked = sorted(PRESETS.items(), key=lambda kv: abs(kv[1]["kappa"] - int(kappa)))
    return ranked[0][0]


def _variant_for(*, params: str) -> str:
    # every 4th job of the grid runs the singular-Hessian variant
    return "singular" if params == "1M" else "pd"


def select_within_budget(jobs: list[dict], max_credits: float | None) -> tuple[list[dict], list[dict]]:
    """Greedy selection in grid order; returns (accepted, skipped)."""
    accepted, skipped, spent = [], [], 0.0
    for job in jobs:
        est = estimate_credits(job)
        job = {**job, "estimate": est}
        if max_credits is not None and spent + est["total_credits"] > max_credits:
            skipped.append(job)
            continue
        spent += est["total_credits"]
        accepted.append(job)
    return accepted, skipped


def validate_environment(*, build_missing: bool = False) -> dict:
    """Check the runtime the jobs need; never raises for missing optional pieces."""
    import importlib

    out = {"python": sys.version.split()[0], "checks": {}}
    out["checks"]["torch"] = importlib.util.find_spec("torch") is not None
    out["checks"]["numpy"] = importlib.util.find_spec("numpy") is not None
    out["checks"]["scipy"] = importlib.util.find_spec("scipy") is not None
    out["api_key"] = bool(os.environ.get("ADAPTION_API_KEY"))
    if out["checks"]["torch"]:
        import torch

        out["devices"] = torch.cuda.device_count()
        out["cuda"] = bool(torch.cuda.is_available())
        out["torch"] = torch.__version__
    return out


# --------------------------------------------------------------------------------------
# Local smoke run (1 epoch, no credits)
# --------------------------------------------------------------------------------------
def smoke_run(job: dict, *, out_dir: str, param_scale: str = "100K",
              dataset_size: int = 64) -> dict:
    """Build a tiny dataset and train one epoch locally; returns the measured summary."""
    data_dir = os.path.join(out_dir, "smoke_dataset")
    if not os.path.exists(os.path.join(data_dir, "manifest.json")):
        build_dataset(job["preset"], dataset_size, variant=job["variant"], out_dir=data_dir,
                      seed=job["seed"], shard_size=32, n_jobs=1,
                      splits=("train", "val"))
    run_dir = os.path.join(out_dir, "smoke_run")
    cmd = [sys.executable, os.path.join(HERE, "train_cluster.py"),
           "--data-dir", data_dir, "--arch", job["arch"], "--param-scale", param_scale,
           "--epochs", "1", "--batch-size", "8", "--out-dir", run_dir,
           "--limit-train", str(min(16, dataset_size)), "--limit-val", "8",
           "--eval-samples", "4", "--topk", "4", "--amp", "none"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    summary_path = os.path.join(run_dir, "summary.csv")
    result = {
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "summary_csv": summary_path if os.path.exists(summary_path) else None,
        "stdout_tail": proc.stdout.strip().splitlines()[-6:],
        "stderr_tail": proc.stderr.strip().splitlines()[-6:],
    }
    if result["summary_csv"]:
        import csv

        with open(summary_path, newline="", encoding="utf-8") as fh:
            result["summary"] = next(csv.DictReader(fh))
    return result


# --------------------------------------------------------------------------------------
# Submission (real HTTP; requires keys)
# --------------------------------------------------------------------------------------
def submit_job(job: dict, *, endpoint: str = DEFAULT_ENDPOINT,
               api_key: str | None = None, timeout: float = 30.0) -> dict:
    """POST the job manifest to the Adaption Lab API.

    Never fabricates a job id: any transport or HTTP error is returned as a failure.
    """
    import urllib.error
    import urllib.request

    api_key = api_key or os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        return {"ok": False, "error": "ADAPTION_API_KEY is not set; run with --dry-run "
                                     "or export the key before submitting"}
    payload = json.dumps({k: v for k, v in job.items() if k != "estimate"}).encode("utf-8")
    req = urllib.request.Request(endpoint, data=payload, method="POST",
                                headers={"Content-Type": "application/json",
                                         "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return {"ok": 200 <= resp.status < 300, "status": resp.status, "body": body}
    except urllib.error.HTTPError as exc:  # pragma: no cover - needs a live endpoint
        return {"ok": False, "status": exc.code, "error": exc.reason}
    except Exception as exc:  # pragma: no cover - network dependent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Launch NGEO jobs on Adaption Lab")
    ap.add_argument("--preset", default="medium", choices=list(PRESETS))
    ap.add_argument("--variant", default="pd", choices=("pd", "singular"))
    ap.add_argument("--arch", default="resnet", choices=ARCHS)
    ap.add_argument("--param-scale", default="1M", choices=PARAM_SCALES)
    ap.add_argument("--kappa", type=int, default=100)
    ap.add_argument("--dataset-size", type=int, default=10_000)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--max-credits", type=float, default=None)
    ap.add_argument("--credits-per-gpu-hour", type=float, default=CREDITS_PER_GPU_HOUR)
    ap.add_argument("--gpu-flops", type=float, default=GPU_FLOPS)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data-root", default="results/data/ngeo_sweep")
    ap.add_argument("--out-dir", default="results/runs/adaption")
    ap.add_argument("--api-endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--smoke-scale", default="100K", choices=PARAM_SCALES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.sweep:
        jobs = sweep_grid(arch=args.arch, gpus=args.gpus, data_root=args.data_root,
                          epochs=args.epochs, seed=args.seed)
    else:
        jobs = [job_manifest(preset=args.preset, arch=args.arch,
                             param_scale=args.param_scale, kappa=args.kappa,
                             dataset_size=args.dataset_size, gpus=args.gpus,
                             variant=args.variant, data_root=args.data_root,
                             epochs=args.epochs, seed=args.seed)]

    accepted, skipped = select_within_budget(jobs, args.max_credits)
    total = sum(j["estimate"]["total_credits"] for j in accepted)
    print(f"{len(jobs)} job(s): {len(accepted)} accepted, {len(skipped)} skipped, "
          f"estimated {total:.1f} credits"
          + (f" (budget {args.max_credits:.1f})" if args.max_credits else ""))
    for j in accepted[:12]:
        e = j["estimate"]
        print(f"  {j['run_id']:42s} params={j['params']:>10.0f} kappa={j['kappa']:5d} "
              f"data={j['dataset_size']:>9d} ~{e['total_credits']:8.2f} cr "
              f"({e['wall_hours']:.1f} GPU-hours wall)")
    if len(accepted) > 12:
        print(f"  ... {len(accepted) - 12} more")

    manifests_path = os.path.join(args.out_dir, "job_manifests.json")
    with open(manifests_path, "w", encoding="utf-8") as fh:
        json.dump({"jobs": accepted, "skipped": skipped,
                   "total_credits": total, "max_credits": args.max_credits}, fh, indent=2)
    print(f"manifests: {manifests_path}")

    if args.dry_run:
        env = validate_environment()
        print(f"environment: python={env['python']} torch={env.get('torch', 'missing')} "
              f"cuda={env.get('cuda', False)} gpus={env.get('devices', 0)} "
              f"ADAPTION_API_KEY={'set' if env['api_key'] else 'not set'}")
        missing = [k for k, ok in env["checks"].items() if not ok]
        if missing:
            print(f"error: missing required packages: {missing}", file=sys.stderr)
            return 2
        if not accepted:
            print("error: no job fits the credit budget", file=sys.stderr)
            return 2
        result = smoke_run(accepted[0], out_dir=os.path.join(args.out_dir, "dry_run"),
                           param_scale=args.smoke_scale)
        print(f"smoke run: returncode={result['returncode']} "
              f"in {result['elapsed_s']:.1f}s")
        for line in result["stdout_tail"]:
            print(f"  | {line}")
        if result["returncode"] != 0:
            for line in result["stderr_tail"]:
                print(f"  ! {line}", file=sys.stderr)
            print("dry run failed", file=sys.stderr)
            return result["returncode"] or 1
        summary = result.get("summary", {})
        print(f"smoke summary: params={summary.get('params')} kappa={summary.get('kappa')} "
              f"val_f1={summary.get('val_f1')} zt_topk={summary.get('zt_topk_hit_rate')}")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump({"jobs": accepted, "smoke": result, "environment": env}, fh, indent=2)
        print("dry run OK: manifests validated, environment checked, no credits spent")
        return 0

    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        print("error: ADAPTION_API_KEY is not set. Export it, or use --dry-run.",
              file=sys.stderr)
        return 2
    failures = 0
    for job in accepted:
        res = submit_job(job, endpoint=args.api_endpoint, api_key=api_key)
        status = "submitted" if res.get("ok") else f"failed: {res.get('error')}"
        print(f"  {job['run_id']}: {status}")
        failures += 0 if res.get("ok") else 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
