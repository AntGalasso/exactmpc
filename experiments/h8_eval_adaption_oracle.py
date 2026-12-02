"""H8: real evaluation of the Adaption (Qwen3.5-2B + LoRA) oracle on held-out QPs.

Pipeline (every step is measured, nothing is assumed)
-----------------------------------------------------
1. **Instances** -- held-out QPs are generated from the *same* condensed-QP family the
   fine-tune saw, but with a parameter seed disjoint from the training export
   (``--seed 999`` vs the export's 0): same ``(P, G)``, unseen ``q(theta), h(theta)``.
   ``--family new`` builds a fresh ``(P, G)`` instead (harder, out-of-family).
2. **Prompt** -- built with ``scripts.launch_adaption._prompt``, the exact formatter used
   to export the training JSONL, rendered through the tokenizer's chat template (the
   hosted run feeds an "instruction" dataset, i.e. the same template).
3. **Generation** -- the LoRA adapter (``peft.PeftModel``) on top of the base model
   (``Qwen/Qwen3.5-2B``), ``do_sample=False``, ``max_new_tokens=128``.
4. **Parse** -- the JSON object ``{"active_set": [...]}`` is extracted from the reply.
5. **Certification** -- ``J_pred`` goes through ``ZeroTrustExactSolver``'s float64 KKT
   evaluator; if the certificate fails the answer used is the exact reference solve
   (the fallback). ``suboptimality`` is measured against that reference optimum.

Outputs
-------
``results/data/h8_adaption_oracle_samples.csv``  one row per sample
``results/data/h8_adaption_oracle.csv``          aggregate row
``results/data/h8_adaption_oracle_status.json``  environment / provenance

Run
---
    python experiments/h8_eval_adaption_oracle.py --samples 30 --seed 999 --progress-every 5

If the adapter or its runtime is missing the script falls back to the dataset-side
statistics (label reproducibility / KKT certification of the stored labels) and reports
``BLOCKED`` -- never a fabricated model metric.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from exactmpc.data.dataset_builder import (  # noqa: E402
    ShardedQPDataset, make_instance, sobol_plus_walk)
from exactmpc.exact import ExactQP  # noqa: E402
from exactmpc.models.detector import ZeroTrustExactSolver  # noqa: E402
from launch_adaption import _prompt  # noqa: E402

MODELS = os.path.join(ROOT, "results", "models", "adaption_qwen2b")
ADAPTER_DEFAULT = os.path.join(MODELS, "extracted")
WEIGHTS = os.path.join(MODELS, "checkpoint.tgz")
BASE_LOCAL = os.path.join(ROOT, "results", "models", "base_qwen35_2b")
DATASET = os.path.join(ROOT, "results", "data", "adaption", "ngeo_qp.jsonl")
DATA_DIR_DEFAULT = os.path.join(ROOT, "results", "data", "adaption_export", "tiny_pd")

SAMPLE_FIELDS = ["sample_idx", "parse_ok", "exact_match", "kkt_top1_certified",
                 "used_fallback", "oracle_latency_ms", "cert_latency_ms",
                 "fallback_latency_ms", "total_latency_ms", "suboptimality",
                 "primal_viol", "stationarity", "n_pred", "n_true", "reply_chars",
                 "reason"]


# --------------------------------------------------------------------------------------
# Adapter / base-model resolution
# --------------------------------------------------------------------------------------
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


def find_adapter_dir(root: str) -> str | None:
    """The directory that holds both ``adapter_config.json`` and the weights."""
    if not os.path.isdir(root):
        return None
    stack = [root]
    while stack:
        cur = stack.pop()
        if (os.path.exists(os.path.join(cur, "adapter_config.json"))
                and os.path.exists(os.path.join(cur, "adapter_model.safetensors"))):
            return cur
        stack.extend(os.path.join(cur, d) for d in sorted(os.listdir(cur))
                     if os.path.isdir(os.path.join(cur, d)))
    return None


def read_adapter_config(adapter_dir: str) -> dict:
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def resolve_base_model(cfg: dict, override: str | None) -> tuple[str, str]:
    """Return (model id or local dir, note). The adapter records ``togethercomputer/...``;
    that repo id is not publicly resolvable, the same weights live under ``Qwen/...``."""
    name = override or cfg.get("base_model_name_or_path") or "Qwen/Qwen3.5-2B"
    note = "from adapter_config.json"
    if override:
        note = "from --base-model"
    elif name.startswith("togethercomputer/"):
        name = "Qwen/" + name.split("/", 1)[1]
        note = "adapter_config.json points at togethercomputer/* (401 publicly); using Qwen/*"
    if os.path.isdir(BASE_LOCAL) and os.path.exists(
            os.path.join(BASE_LOCAL, "model.safetensors.index.json")):
        return BASE_LOCAL, note + "; local snapshot in results/models/base_qwen35_2b"
    return name, note


# --------------------------------------------------------------------------------------
# Held-out instances in the exact training prompt format
# --------------------------------------------------------------------------------------
def build_instances(inst: dict, count: int, seed: int, family: str) -> tuple[dict, list[dict]]:
    """``count`` held-out QPs with the same family (P, G) and a disjoint parameter seed."""
    # the dataset header stores the horizon, not the parameter dimension
    inst.setdefault("theta_dim", 2 + int(inst["horizon"]))
    if family == "new":
        inst = make_instance(inst["n"], inst["kappa"], inst["horizon"],
                             variant=inst.get("variant", "pd"), seed=seed)
        theta_seed = seed + 1
    else:
        theta_seed = seed
    theta = sobol_plus_walk(count, inst["theta_dim"], seed=theta_seed,
                            theta_max=inst["theta_max"])
    out = []
    for t in theta:
        q = inst["Qth"] @ t
        h = inst["h0"] + inst["Hth"] @ t
        out.append({"theta": t, "q": q, "h": h, "prompt": _prompt(inst, t, q, h)})
    return inst, out


# --------------------------------------------------------------------------------------
# Model loading and generation
# --------------------------------------------------------------------------------------
def pick_device(torch, device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return device


def resolve_dtype(torch, device: str, dtype_name: str):
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "bfloat16":
        return torch.bfloat16
    # auto: bf16 on GPU; on CPU bf16 keeps a 2B model inside this machine's 8 GB RAM
    return torch.bfloat16 if device == "cuda" else torch.bfloat16


def load_model(adapter_dir: str, base_id: str, device: str, dtype_name: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dev = pick_device(torch, device)
    dtype = resolve_dtype(torch, dev, dtype_name)
    tok_src = (adapter_dir if os.path.exists(os.path.join(adapter_dir, "tokenizer.json"))
               else base_id)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"dtype": dtype, "low_cpu_mem_usage": True, "trust_remote_code": True}
    if dev == "cuda":
        kwargs["device_map"] = "auto"
    loaded_as = "AutoModelForImageTextToText"
    try:  # Qwen3.5-2B is a condition-generation (image-text) architecture
        base = AutoModelForImageTextToText.from_pretrained(base_id, **kwargs)
    except Exception as exc:  # noqa: BLE001 - fall back to the causal LM mapping
        print(f"  [load] {loaded_as} failed ({type(exc).__name__}: {exc}); "
              f"trying AutoModelForCausalLM", flush=True)
        loaded_as = "AutoModelForCausalLM"
        base = AutoModelForCausalLM.from_pretrained(base_id, **kwargs)

    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    if dev == "cpu":
        model = model.to("cpu")
    model.eval()
    return tokenizer, model, dev, str(dtype).replace("torch.", ""), loaded_as


def render(tokenizer, prompt: str) -> str:
    """The training export is an instruction dataset, so the chat template is applied."""
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)
    except Exception:  # noqa: BLE001 - template-less tokenizer: use the raw prompt
        return prompt


def generate(model, tokenizer, text: str, dev: str, max_new_tokens: int) -> str:
    import torch

    enc = tokenizer(text, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**enc, do_sample=False, max_new_tokens=int(max_new_tokens),
                             pad_token_id=tokenizer.pad_token_id)
    new = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True)


_OBJ = re.compile(r'\{[^{}]*"active_set"[^{}]*\}', re.S)
_BARE = re.compile(r"active[\s_]*set\D{0,60}\[([^\[\]]*)\]", re.I)


def parse_active_set(reply: str) -> tuple[list[int] | None, str]:
    """Extract ``active_set`` from the reply; the last well-formed object wins."""
    for blob in reversed(_OBJ.findall(reply)):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        J = obj.get("active_set")
        if isinstance(J, list) and all(isinstance(x, (int, float)) for x in J):
            return sorted({int(x) for x in J}), "json"
    m = _BARE.search(reply)
    if m and m.group(1).strip():
        try:
            vals = [int(float(v)) for v in m.group(1).replace(" ", "").split(",") if v]
        except ValueError:
            return None, "unparsable-list"
        return sorted(set(vals)), "bare-list"
    return None, "no-active-set"


# --------------------------------------------------------------------------------------
# Certification
# --------------------------------------------------------------------------------------
def evaluate_candidate(solver: ZeroTrustExactSolver, J: list[int], q, h, max_active: int):
    """float64 KKT certificate of ``J`` via the zero-trust evaluator."""
    t0 = time.perf_counter()
    J = sorted({int(j) for j in J})
    if any(j < 0 or j >= solver.kappa for j in J):
        return None, None, "index-out-of-range", 1e3 * (time.perf_counter() - t0)
    if max_active and len(J) > max_active:
        return None, None, "over-cap", 1e3 * (time.perf_counter() - t0)
    try:
        u, nu, cert = solver.evaluator.evaluate(J, q, h)
    except Exception as exc:  # noqa: BLE001 - a bad candidate must never crash the run
        return None, None, f"eval-error:{type(exc).__name__}", \
            1e3 * (time.perf_counter() - t0)
    reason = "certified" if cert.ok else "cert-rejected"
    return (u, nu, cert), cert, reason, 1e3 * (time.perf_counter() - t0)


def value(P, q, u) -> float:
    return float(0.5 * u @ P @ u + q @ u)


# --------------------------------------------------------------------------------------
# Legacy path: no adapter / no runtime -> dataset-side statistics only
# --------------------------------------------------------------------------------------
def dataset_side_report(a: argparse.Namespace, why: str) -> int:
    data_dir = os.path.join(a.outdir, "data")
    os.makedirs(data_dir, exist_ok=True)
    lines = [ln for ln in open(a.dataset, encoding="utf-8") if ln.strip()]
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(len(lines), size=min(a.samples, len(lines)), replace=False))

    rows, latencies = [], []
    for i in idx:
        rec = json.loads(lines[int(i)])
        inst = json.loads(rec["prompt"].split("\n")[-1])
        label = json.loads(rec["completion"])
        n, kappa = int(inst["n"]), int(inst["kappa"])
        P = np.asarray(inst["P"], dtype=float).reshape(n, n)
        G = np.asarray(inst["G"], dtype=float).reshape(kappa, n)
        q = np.asarray(inst["q"], dtype=float)
        h = np.asarray(inst["h"], dtype=float)
        solver = ZeroTrustExactSolver(P, G, topk=1)
        t0 = time.perf_counter()
        ref = solver.reference_solve(q, h)
        latencies.append(1e3 * (time.perf_counter() - t0))
        stored = sorted({int(j) for j in label.get("active_set", [])})
        if ref is None:
            rows.append({"exact_match": 0, "kkt": 0, "gap": float("nan")})
            continue
        J, _u, _nu, cert = ref
        rows.append({"exact_match": int(stored == sorted(J)), "kkt": int(cert.ok),
                     "gap": abs(cert.gap)})

    row = {"exact_match_rate": float(np.mean([r["exact_match"] for r in rows])),
           "kkt_top1_hit_rate": float(np.mean([r["kkt"] for r in rows])),
           "fallback_rate": 1.0,
           "max_suboptimality": float(np.nanmax([r["gap"] for r in rows])),
           "latency_p50_ms": float(np.percentile(latencies, 50)),
           "status": "BLOCKED", "samples": len(rows), "blocker": why}
    write_aggregate(os.path.join(data_dir, "h8_adaption_oracle.csv"), row)
    with open(os.path.join(data_dir, "h8_adaption_oracle_samples.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["index", "exact_match", "kkt", "gap"])
        w.writeheader()
        for k, i in enumerate(idx):
            w.writerow({"index": int(i), **rows[k]})
    print(f"status: BLOCKED ({why})")
    print("  the model cannot be run; CSV holds dataset-side statistics only")
    return 3


def write_aggregate(path: str, row: dict) -> None:
    fields = ["status", "samples", "parse_success_rate", "exact_match_rate",
              "kkt_top1_hit_rate", "fallback_rate", "max_suboptimality",
              "latency_p50_ms", "oracle_latency_p50_ms", "cert_latency_p50_ms",
              "exact_solve_p50_ms", "oracle_ms_per_sample", "adapter", "base_model",
              "device", "dtype", "loaded_as", "seed", "family", "max_new_tokens",
              "weights_magic", "blocker"]
    ordered = {k: row.get(k, "") for k in fields}
    ordered.update({k: v for k, v in row.items() if k not in ordered})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ordered))
        w.writeheader()
        w.writerow(ordered)


# --------------------------------------------------------------------------------------
# Real run
# --------------------------------------------------------------------------------------
def summarise(rows: list[dict], a: argparse.Namespace, adapter_dir: str, base_id: str,
              dev: str, dtype_name: str, loaded_as: str, magic: str) -> dict:
    """Aggregate row; also written after every sample so a truncated run stays usable."""
    def arr(key):
        return np.asarray([r[key] for r in rows], dtype=float)

    subopts = arr("suboptimality")
    subopts = subopts[np.isfinite(subopts)]
    return {
        "status": "MODEL_MEASURED",
        "samples": len(rows),
        "parse_success_rate": float(arr("parse_ok").mean()),
        "exact_match_rate": float(arr("exact_match").mean()),
        "kkt_top1_hit_rate": float(arr("kkt_top1_certified").mean()),
        "fallback_rate": float(arr("used_fallback").mean()),
        "max_suboptimality": float(np.max(subopts)) if subopts.size else float("nan"),
        "latency_p50_ms": float(np.percentile(arr("total_latency_ms"), 50)),
        "oracle_latency_p50_ms": float(np.percentile(arr("oracle_latency_ms"), 50)),
        "cert_latency_p50_ms": float(np.percentile(arr("cert_latency_ms"), 50)),
        "exact_solve_p50_ms": float(np.percentile(
            [r["fallback_latency_ms"] / max(1, r["used_fallback"]) for r in rows], 50)),
        "oracle_ms_per_sample": float(arr("oracle_latency_ms").mean()),
        "adapter": os.path.relpath(adapter_dir, ROOT).replace("\\", "/"),
        "base_model": (os.path.relpath(base_id, ROOT).replace("\\", "/")
                       if base_id and os.path.abspath(base_id).startswith(ROOT)
                       else base_id),
        "device": dev,
        "dtype": dtype_name,
        "loaded_as": loaded_as,
        "seed": a.seed,
        "family": a.family,
        "max_new_tokens": a.max_new_tokens,
        "weights_magic": magic,
        "blocker": "",
    }


def finalize_from_csv(a: argparse.Namespace) -> int:
    """Rebuild the aggregate row + status JSON from an existing samples CSV.

    Used when a long run is stopped at a sample boundary: every row already measured is
    kept, and the summary describes exactly those rows.
    """
    data_out = os.path.join(a.outdir, "data")
    sample_path = os.path.join(data_out, "h8_adaption_oracle_samples.csv")
    agg_path = os.path.join(data_out, "h8_adaption_oracle.csv")
    with open(sample_path, newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    if not raw:
        print(f"no samples in {sample_path}", file=sys.stderr)
        return 2
    rows = []
    for r in raw:
        rows.append({
            "sample_idx": int(r["sample_idx"]),
            "parse_ok": int(r["parse_ok"]),
            "exact_match": int(r["exact_match"]),
            "kkt_top1_certified": int(r["kkt_top1_certified"]),
            "used_fallback": int(r["used_fallback"]),
            "oracle_latency_ms": float(r["oracle_latency_ms"]),
            "cert_latency_ms": float(r["cert_latency_ms"]),
            "fallback_latency_ms": float(r["fallback_latency_ms"]),
            "total_latency_ms": float(r["total_latency_ms"]),
            "suboptimality": float(r["suboptimality"]),
        })
    meta = {}
    if os.path.exists(agg_path):
        with open(agg_path, newline="", encoding="utf-8") as fh:
            got = next(csv.DictReader(fh), {})
        meta = {k: got.get(k, "") for k in ("adapter", "base_model", "device", "dtype",
                                             "loaded_as", "weights_magic")}
    agg = summarise(rows, a, meta.get("adapter", ""), meta.get("base_model", ""),
                    meta.get("device", "")
                    or a.device, meta.get("dtype", "")
                    or a.dtype, meta.get("loaded_as", ""), meta.get("weights_magic", ""))
    write_aggregate(agg_path, agg)
    status_path = os.path.join(data_out, "h8_adaption_oracle_status.json")
    payload = json.load(open(status_path, encoding="utf-8")) if os.path.exists(status_path) else {}
    payload.setdefault("environment", {}).update({"device": agg["device"],
                                                 "dtype": agg["dtype"],
                                                 "loaded_as": agg["loaded_as"]})
    payload["status"] = "MODEL_MEASURED"
    payload["protocol"] = dict(payload.get("protocol", {}), samples=len(rows), seed=a.seed,
                               family=a.family, max_new_tokens=a.max_new_tokens,
                               truncated=True,
                               note="stopped at a sample boundary; every completed sample is "
                                    "in the CSV and the aggregate describes exactly those")
    payload["metrics"] = {k: agg[k] for k in ("parse_success_rate", "exact_match_rate",
                                              "kkt_top1_hit_rate", "fallback_rate",
                                              "max_suboptimality", "latency_p50_ms",
                                              "oracle_latency_p50_ms", "cert_latency_p50_ms",
                                              "oracle_ms_per_sample")}
    with open(status_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"finalized {len(rows)} samples -> {os.path.relpath(agg_path, ROOT)}")
    for k in ("parse_success_rate", "exact_match_rate", "kkt_top1_hit_rate",
              "fallback_rate", "max_suboptimality", "oracle_latency_p50_ms"):
        print(f"  {k:22s} {agg[k]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H8: Adaption oracle evaluation (real adapter)")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=999,
                    help="parameter seed for the held-out QPs (training export used 0)")
    ap.add_argument("--family", choices=("train", "new"), default="train",
                    help="train: same (P, G) as the fine-tune, unseen theta; "
                         "new: freshly generated (P, G)")
    ap.add_argument("--adapter-dir", type=str, default=ADAPTER_DEFAULT)
    ap.add_argument("--base-model", type=str, default=None,
                    help="base model id/dir; default: adapter_config.json, local snapshot "
                         "or Qwen/Qwen3.5-2B")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-active", type=int, default=0,
                    help="reject predictions larger than this set size (0 disables the cap)")
    ap.add_argument("--data-dir", type=str, default=DATA_DIR_DEFAULT,
                    help="dataset family used for the held-out parameters")
    ap.add_argument("--dataset", type=str, default=DATASET, help="training JSONL (legacy path)")
    ap.add_argument("--progress-every", type=int, default=5)
    ap.add_argument("--finalize-only", action="store_true",
                    help="rebuild aggregate + status from an existing samples CSV")
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    a = ap.parse_args(argv)
    if a.finalize_only:
        return finalize_from_csv(a)

    data_out = os.path.join(a.outdir, "data")
    os.makedirs(data_out, exist_ok=True)
    magic = archive_magic(WEIGHTS)

    adapter_dir = find_adapter_dir(a.adapter_dir)
    if adapter_dir is None:
        return dataset_side_report(a, f"no adapter_config.json + adapter_model.safetensors "
                                      f"under {os.path.relpath(a.adapter_dir, ROOT)}")
    cfg = read_adapter_config(adapter_dir)
    base_id, base_note = resolve_base_model(cfg, a.base_model)

    try:
        import torch
        from peft import PeftModel  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return dataset_side_report(a, f"inference stack missing: {type(exc).__name__}: {exc}")

    print(f"adapter: {os.path.relpath(adapter_dir, ROOT)} "
          f"(r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}, "
          f"targets={len(cfg.get('target_modules', []))})", flush=True)
    print(f"base:    {base_id}  [{base_note}]", flush=True)

    with ShardedQPDataset(a.data_dir, "train") as ds:
        family_inst = ds.instance
    inst, items = build_instances(family_inst, a.samples, a.seed, a.family)
    print(f"held-out QPs: {len(items)} (family={a.family}, seed={a.seed}, "
          f"n={inst['n']}, kappa={inst['kappa']})", flush=True)

    t_load = time.perf_counter()
    tokenizer, model, dev, dtype_name, loaded_as = load_model(
        adapter_dir, base_id, a.device, a.dtype)
    print(f"model loaded in {time.perf_counter() - t_load:.1f}s "
          f"(device={dev}, dtype={dtype_name}, {loaded_as})", flush=True)

    sample_path = os.path.join(data_out, "h8_adaption_oracle_samples.csv")
    replies_path = os.path.join(data_out, "h8_adaption_oracle_replies.jsonl")
    agg_path = os.path.join(data_out, "h8_adaption_oracle.csv")
    rows: list[dict] = []
    open(replies_path, "w", encoding="utf-8").close()
    t_start = time.perf_counter()
    with open(sample_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SAMPLE_FIELDS)
        w.writeheader()
        for k, item in enumerate(items):
            q, h = item["q"], item["h"]
            solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=1)
            t0 = time.perf_counter()
            reply = generate(model, tokenizer, render(tokenizer, item["prompt"]), dev,
                             a.max_new_tokens)
            oracle_ms = 1e3 * (time.perf_counter() - t0)

            J_pred, how = parse_active_set(reply)
            parse_ok = int(J_pred is not None)
            J_pred = J_pred or []

            (cand, cert, reason, cert_ms) = evaluate_candidate(
                solver, J_pred, q, h, a.max_active) if parse_ok else (None, None, how, 0.0)
            kkt_ok = int(cand is not None and cert is not None and cert.ok)

            t1 = time.perf_counter()
            ref = solver.reference_solve(q, h)
            ref_ms = 1e3 * (time.perf_counter() - t1)
            used_fallback = int(not kkt_ok)
            fallback_ms = ref_ms if used_fallback else 0.0

            state = None
            if cand is not None and cert is not None and cert.ok:
                state = {"u": cand[0], "J": J_pred}
            elif ref is not None:
                state = {"u": ref[1], "J": list(ref[0])}

            subopt = float("nan")
            if state is not None and ref is not None:
                v_ref = value(inst["P"], q, ref[1])
                subopt = (value(inst["P"], q, state["u"]) - v_ref) / max(1.0, abs(v_ref))

            row = {
                "sample_idx": k,
                "parse_ok": parse_ok,
                "exact_match": int(J_pred == sorted(ref[0])) if (kkt_ok and ref) else 0,
                "kkt_top1_certified": kkt_ok,
                "used_fallback": used_fallback,
                "oracle_latency_ms": round(oracle_ms, 3),
                "cert_latency_ms": round(cert_ms, 4),
                "fallback_latency_ms": round(fallback_ms, 4),
                "total_latency_ms": round(oracle_ms + cert_ms + fallback_ms, 3),
                "suboptimality": subopt,
                "primal_viol": (cert.primal if cert is not None else float("nan")),
                "stationarity": (cert.stationarity if cert is not None else float("nan")),
                "n_pred": len(J_pred),
                "n_true": len(ref[0]) if ref is not None else -1,
                "reply_chars": len(reply),
                "reason": reason,
            }
            rows.append(row)
            w.writerow(row)
            fh.flush()
            with open(replies_path, "a", encoding="utf-8") as rf:
                rf.write(json.dumps({"sample_idx": k, "prompt": item["prompt"],
                                     "pred": J_pred, "reason": reason,
                                     "reply": reply}, ensure_ascii=False) + "\n")
            write_aggregate(agg_path, summarise(rows, a, adapter_dir, base_id, dev,
                                                dtype_name, loaded_as, magic))
            if (k + 1) % a.progress_every == 0 or k + 1 == len(items):
                done = 1e3 * (time.perf_counter() - t_start)
                print(f"  [{k + 1:3d}/{len(items)}] oracle {np.mean([r['oracle_latency_ms'] for r in rows]):.0f} ms "
                      f"avg | parse {np.mean([r['parse_ok'] for r in rows]):.2f} "
                      f"| exact {np.mean([r['exact_match'] for r in rows]):.2f} "
                      f"| kkt {np.mean([r['kkt_top1_certified'] for r in rows]):.2f} "
                      f"| fallback {np.mean([r['used_fallback'] for r in rows]):.2f} "
                      f"| elapsed {done / 1000:.1f}s", flush=True)

    agg = summarise(rows, a, adapter_dir, base_id, dev, dtype_name, loaded_as, magic)
    write_aggregate(agg_path, agg)

    payload = {
        "status": "MODEL_MEASURED",
        "environment": {"torch": torch.__version__, "cuda": bool(torch.cuda.is_available()),
                        "device": dev, "dtype": dtype_name, "loaded_as": loaded_as},
        "adapter": {"dir": os.path.relpath(adapter_dir, ROOT).replace("\\", "/"),
                    "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"),
                    "base_model_name_or_path": cfg.get("base_model_name_or_path"),
                    "resolved_base": base_id, "note": base_note},
        "protocol": {"samples": len(rows), "seed": a.seed, "family": a.family,
                     "max_new_tokens": a.max_new_tokens, "do_sample": False,
                     "max_active_cap": a.max_active,
                     "held_out": "same (P, G) family as the training export, theta from a "
                                 "disjoint Sobol seed; no training theta is reused",
                     "exact_match": "certified prediction vs exact reference active set",
                     "suboptimality": "relative objective gap of the used answer vs the "
                                      "exact reference optimum",
                     "fallback": "exact reference solve when the KKT certificate fails"},
        "metrics": {k: agg[k] for k in ("parse_success_rate", "exact_match_rate",
                                        "kkt_top1_hit_rate", "fallback_rate",
                                        "max_suboptimality", "latency_p50_ms",
                                        "oracle_latency_p50_ms", "cert_latency_p50_ms",
                                        "oracle_ms_per_sample")},
        "blocked_metrics": [],
        "artifacts": {"checkpoint_tgz_magic": magic,
                      "checkpoint_tgz_note": "the tgz could not be opened; the usable "
                                             "weights are the extracted LoRA adapter"},
    }
    status_path = os.path.join(data_out, "h8_adaption_oracle_status.json")
    with open(status_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\nH8-Adaption oracle (real adapter)")
    print(f"  parse_success_rate    {agg['parse_success_rate']:.4f}")
    print(f"  exact_match_rate      {agg['exact_match_rate']:.4f}")
    print(f"  kkt_top1_hit_rate     {agg['kkt_top1_hit_rate']:.4f}")
    print(f"  fallback_rate         {agg['fallback_rate']:.4f}")
    print(f"  max_suboptimality     {agg['max_suboptimality']:.3e}")
    print(f"  oracle_latency_p50_ms {agg['oracle_latency_p50_ms']:.1f} "
          f"({agg['oracle_ms_per_sample']:.1f} ms/sample mean)")
    print(f"csv:    {os.path.relpath(agg_path, ROOT)}")
    print(f"samples:{os.path.relpath(sample_path, ROOT)}\nstatus: {status_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
