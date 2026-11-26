"""Adaption Lab launcher: certified JSONL export, real AutoScientist runs, credits.

Two distinct workloads, deliberately not mixed
----------------------------------------------
1. **AutoScientist** (this file, via the official ``adaption`` SDK, v0.19.0): our
   certified QP samples are exported as JSONL and uploaded as a raw instruction
   dataset with ``client.datasets.upload_file(..., processing_mode="raw",
   column_mapping={"prompt": "prompt", "completion": "completion"})``; once the
   dataset finishes processing, one run per model is started with
   ``client.autoscientist.create(dataset_id=..., model=..., data_format="instruction")``
   and polled with ``client.autoscientist.get`` / ``wait_for_completion``.
   Default model: ``Qwen/Qwen3.5-2B``; ``--model-grid`` launches the scaling grid
   ``Qwen/Qwen3.5-2B``, ``Qwen/Qwen3.5-4B``, ``Qwen/Qwen3.5-9B``.
   No URL is hand-written here: every call is the SDK method, so paths and payloads
   come from the installed client.
2. **Custom PyTorch detector sweep** (``scripts/run_gpu_sweep.py``): real torchrun
   training of ResNet / Transformer / SSM through ``scripts/train_cluster.py`` on any
   local or cloud GPU box. No HTTP.

Commands
--------
    # 1) export >= 1024 certified samples with the exact active sets J*
    python scripts/launch_adaption.py --export-jsonl --min-rows 1024

    # 2) local manifest / credit plan, no API calls
    python scripts/launch_adaption.py --sweep --max-credits 500 --dry-run

    # 3) real AutoScientist run (needs ADAPTION_API_KEY)
    python scripts/launch_adaption.py --jsonl results/data/adaption/ngeo_qp.jsonl

    # 4) real scaling grid 2B / 4B / 9B
    python scripts/launch_adaption.py --model-grid --wait

Cost model (documented, deterministic -- an estimate, not a measurement)
------------------------------------------------------------------------
    FLOPs(job)   = dataset_size * epochs * 6 * kappa * params
    gpu_seconds  = FLOPs(job) / GPU_FLOPS
    data_seconds = dataset_size * label_us_per_sample
    credits      = gpu_hours * credits_per_gpu_hour + data_hours * CPU_HOUR_FRACTION * rate

``--credits-per-gpu-hour`` defaults to 10.0 and ``--gpu-flops`` to 1e14 (documented
constants: override them with the rates of your Adaption Lab contract).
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

from exactmpc.data.dataset_builder import PRESETS, ShardedQPDataset, build_dataset  # noqa: E402

PARAM_SCALES = ("100K", "1M", "10M", "50M")
KAPPAS = (20, 100, 500, 2000, 5000)
DATASET_SIZES = (10_000, 100_000, 1_000_000)
ARCHS = ("resnet", "transformer", "ssm")

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
ADAPTION_MODELS = ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
MIN_JSONL_ROWS = 1024
DEFAULT_JSONL = os.path.join("results", "data", "adaption", "ngeo_qp.jsonl")

GPU_FLOPS = 1e14
CREDITS_PER_GPU_HOUR = 10.0
CPU_HOUR_FRACTION = 0.05
DEFAULT_LABEL_US_PER_SAMPLE = 200.0
DEFAULT_EPOCHS = 20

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
    return sorted(PRESETS.items(), key=lambda kv: abs(kv[1]["kappa"] - int(kappa)))[0][0]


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
    out["checks"]["adaption"] = importlib.util.find_spec("adaption") is not None
    out["api_key"] = bool(os.environ.get("ADAPTION_API_KEY"))
    if out["checks"]["torch"]:
        import torch

        out["devices"] = torch.cuda.device_count()
        out["cuda"] = bool(torch.cuda.is_available())
        out["torch"] = torch.__version__
    if out["checks"]["adaption"]:
        import adaption

        out["adaption"] = getattr(adaption, "__version__", "?")
    return out


# --------------------------------------------------------------------------------------
# Certified JSONL export (prompt / completion with the exact active set)
# --------------------------------------------------------------------------------------
def _completion(row: dict) -> dict:
    J = [int(i) for i in row["active_idx"]]
    return {
        "active_set": J,
        "multipliers": [float(v) for v in row["nu_star"][: len(J)]],
        "certified": True,
    }


def _prompt(inst: dict, theta, q, h) -> str:
    payload = {
        "n": int(inst["n"]),
        "kappa": int(inst["kappa"]),
        "P": [float(v) for v in np.asarray(inst["P"]).ravel()],
        "q": [float(v) for v in np.asarray(q).ravel()],
        "G": [float(v) for v in np.asarray(inst["G"]).ravel()],
        "h": [float(v) for v in np.asarray(h).ravel()],
    }
    return (
        "Convex QP: minimise 0.5 u^T P u + q^T u subject to G u <= h, with P = P^T >= 0 "
        "(possibly singular). P is row-major n x n, G is row-major kappa x n. "
        "Return the exact optimal active set: the indices of the constraints that hold "
        "with equality at the optimum, with their nonnegative multipliers.\n"
        + json.dumps(payload, separators=(",", ":"))
    )


def export_certified_jsonl(*, out_path: str = DEFAULT_JSONL, preset: str = "tiny",
                           rows: int = MIN_JSONL_ROWS, variant: str = "pd",
                           data_dir: str | None = None, seed: int = 0,
                           n_jobs: int = 1, shard_size: int = 256,
                           overwrite: bool = False) -> dict:
    """Write certified QP samples as JSONL ``{"prompt": ..., "completion": ...}``.

    Rows come from ``dataset_builder.build_dataset`` (exact labels produced by the
    zero-trust reference solve); only samples whose KKT certificate passed are
    exported. At least ``MIN_JSONL_ROWS`` rows are always produced.
    """
    rows = max(int(rows), MIN_JSONL_ROWS)
    data_dir = data_dir or os.path.join("results", "data", "adaption_export",
                                        f"{preset}_{variant}")
    os.makedirs(os.path.dirname(os.fspath(out_path)) or ".", exist_ok=True)

    need_build = overwrite
    if not need_build:
        manifest_path = os.path.join(data_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            need_build = True
        else:
            with open(manifest_path, encoding="utf-8") as fh:
                man = json.load(fh)
            have = int(man["splits"].get("train", {}).get("samples", 0))
            need_build = have < rows
    if need_build:
        build_dataset(preset, rows, variant=variant, out_dir=data_dir, seed=seed,
                      shard_size=shard_size, n_jobs=n_jobs, splits=("train",),
                      overwrite=True)

    written = skipped = 0
    with ShardedQPDataset(data_dir, "train") as ds:
        inst = ds.instance
        Qth, Hth, h0 = inst["Qth"], inst["Hth"], inst["h0"]
        with open(out_path, "w", encoding="utf-8") as fh:
            for i in range(len(ds)):
                if written >= rows:
                    break
                row = ds[i]
                if not row["certified"]:
                    skipped += 1
                    continue
                theta = row["theta"]
                q = Qth @ theta
                h = h0 + Hth @ theta
                fh.write(json.dumps({"prompt": _prompt(inst, theta, q, h),
                                     "completion": json.dumps(_completion(row))},
                                    ensure_ascii=False) + "\n")
                written += 1
    if written < rows:
        raise RuntimeError(
            f"only {written} certified samples available in {data_dir} "
            f"({skipped} uncertified); rebuild with a larger --min-rows")
    info = {"path": os.fspath(out_path), "rows": written, "skipped": skipped,
            "preset": preset, "variant": variant, "data_dir": data_dir,
            "bytes": os.path.getsize(out_path)}
    return info


# --------------------------------------------------------------------------------------
# Adaption SDK: upload the dataset, launch AutoScientist, poll
# --------------------------------------------------------------------------------------
def _client(api_key: str):
    """Build the official SDK client; raises a clear error if it is unavailable."""
    try:
        from adaption import Adaption
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "the official 'adaption' SDK is not installed; install adaption==0.19.0") from exc
    return Adaption(api_key=api_key)


def upload_dataset(client, path: str, *, name: str | None = None,
                   timeout: float = 3600.0) -> dict:
    """Upload a JSONL as a raw instruction dataset and wait for processing."""
    name = name or os.path.splitext(os.path.basename(path))[0]
    created = client.datasets.upload_file(
        path, name=name, processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"})
    dataset_id = created.dataset_id
    status = client.datasets.wait_for_completion(dataset_id, timeout=timeout)
    return {"dataset_id": dataset_id, "status": status.status,
            "row_count": getattr(status, "row_count", None),
            "error": getattr(getattr(status, "error_data", None), "message", None)}


def launch_autoscientist(client, dataset_id: str, *, model: str = DEFAULT_MODEL,
                         name: str | None = None, max_iterations: float | None = None,
                         target_win_rate: float | None = None,
                         wait: bool = False, timeout: float = 14400.0) -> dict:
    """Start one real AutoScientist run on an uploaded dataset."""
    kwargs = {}
    if max_iterations is not None:
        kwargs["max_iterations"] = max_iterations
    if target_win_rate is not None:
        kwargs["target_win_rate"] = target_win_rate
    if name:
        kwargs["idempotency_key"] = name
    run = client.autoscientist.create(
        dataset_id=dataset_id, model=model, data_format="instruction",
        column_mapping={"prompt": "prompt", "completion": "completion"}, **kwargs)
    out = {"experiment_id": run.id, "status": run.status, "model": run.model,
           "dataset_id": dataset_id}
    if wait:
        final = client.autoscientist.wait_for_completion(run.id, timeout=timeout)
        out.update(status=final.status, best_win_rate=getattr(final, "best_win_rate", None),
                   download_available=getattr(final, "download_available", None),
                   error=getattr(final, "error", None))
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
# Submission (real SDK; requires a key)
# --------------------------------------------------------------------------------------
def submit_job(job: dict, *, api_key: str | None = None, jsonl_path: str | None = None,
               model: str = DEFAULT_MODEL, wait: bool = False,
               timeout: float = 14400.0) -> dict:
    """Upload the certified dataset and launch one AutoScientist run.

    Never fabricates ids: any missing key, missing SDK or transport error is returned
    as a failure with the exception type and message.
    """
    api_key = api_key or os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        return {"ok": False, "error": "ADAPTION_API_KEY is not set; run with --dry-run "
                                     "or export the key before submitting"}
    path = jsonl_path or DEFAULT_JSONL
    try:
        if not os.path.exists(path):
            export_certified_jsonl(out_path=path, preset="tiny",
                                   variant=job.get("variant", "pd"))
        client = _client(api_key)
        try:
            uploaded = upload_dataset(client, path, name=job["run_id"])
            if uploaded["status"] not in ("succeeded", "awaiting_input"):
                return {"ok": False, "error": f"dataset {uploaded['dataset_id']} ended in "
                                             f"status {uploaded['status']!r}: "
                                             f"{uploaded.get('error')}",
                        "dataset_id": uploaded["dataset_id"]}
            run = launch_autoscientist(client, uploaded["dataset_id"], model=model,
                                       name=job["run_id"], wait=wait, timeout=timeout)
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        return {"ok": True, "dataset_id": uploaded["dataset_id"], **run}
    except Exception as exc:  # pragma: no cover - network/credentials dependent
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
    ap.add_argument("--smoke-scale", default="100K", choices=PARAM_SCALES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    # Adaption SDK workflow
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-grid", action="store_true",
                    help=f"run the scaling grid {ADAPTION_MODELS}")
    ap.add_argument("--jsonl", default=DEFAULT_JSONL)
    ap.add_argument("--export-preset", default="tiny", choices=list(PRESETS),
                    help="preset used for the JSONL export (default tiny: compact prompts)")
    ap.add_argument("--min-rows", type=int, default=MIN_JSONL_ROWS)
    ap.add_argument("--export-jsonl", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--check-sdk", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    models = list(ADAPTION_MODELS) if args.model_grid else [args.model]

    if args.export_jsonl:
        info = export_certified_jsonl(out_path=args.jsonl, preset=args.export_preset,
                                      rows=args.min_rows, variant=args.variant,
                                      seed=args.seed)
        print(f"exported {info['rows']} certified samples ({info['bytes'] / 1e6:.2f} MB) "
              f"-> {info['path']}")
        print(f"  skipped {info['skipped']} uncertified rows")
        return 0

    if args.check_sdk:
        env = validate_environment()
        print(f"adaption SDK: {'installed ' + env.get('adaption', '') if env['checks']['adaption'] else 'missing'}")
        print(f"ADAPTION_API_KEY: {'set' if env['api_key'] else 'not set'}")
        if not env["api_key"]:
            print("error: set ADAPTION_API_KEY to query the SDK", file=sys.stderr)
            return 2
        try:
            client = _client(os.environ["ADAPTION_API_KEY"])
            try:
                resp = client.autoscientist.list_models()
                data = getattr(resp, "data", resp)
                print("models:", json.dumps([getattr(m, "id", str(m)) for m in data]))
            finally:
                client.close()
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0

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
                   "total_credits": total, "max_credits": args.max_credits,
                   "models": models, "jsonl": args.jsonl}, fh, indent=2)
    print(f"manifests: {manifests_path}")

    if args.dry_run:
        env = validate_environment()
        print(f"environment: python={env['python']} torch={env.get('torch', 'missing')} "
              f"cuda={env.get('cuda', False)} gpus={env.get('devices', 0)} "
              f"adaption={env.get('adaption', 'missing')} "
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
                json.dump({"jobs": accepted, "smoke": result, "environment": env,
                           "models": models}, fh, indent=2)
        print("dry run OK: manifests validated, environment checked, no credits spent")
        return 0

    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        print("error: ADAPTION_API_KEY is not set. Export it, or use --dry-run.",
              file=sys.stderr)
        return 2

    # Single real submission path: one certified dataset + one AutoScientist run per model.
    path = args.jsonl
    if not os.path.exists(path):
        info = export_certified_jsonl(out_path=path, preset=args.export_preset,
                                      rows=args.min_rows, variant=args.variant,
                                      seed=args.seed)
        print(f"exported {info['rows']} certified samples -> {info['path']}")
    receipts, failures = [], 0
    for job in accepted:
        for model in models:
            res = submit_job(job, api_key=api_key, jsonl_path=path, model=model,
                             wait=args.wait)
            status = "submitted" if res.get("ok") else f"failed: {res.get('error')}"
            print(f"  {job['run_id']} [{model}]: {status}")
            receipts.append({"job": job["run_id"], "model": model, **res})
            failures += 0 if res.get("ok") else 1
    receipt_path = os.path.join(args.out_dir, "adaption_receipts.json")
    with open(receipt_path, "w", encoding="utf-8") as fh:
        json.dump(receipts, fh, indent=2)
    print(f"receipts: {receipt_path}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
