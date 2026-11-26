"""Distributed training of the zero-trust active-set detector.

STATUS: IMPLEMENTED. Covered by tests/test_cluster_pipeline.py (single-process smoke run,
loss/weights, checkpoint round trip) and used by experiments/h8_scaling_laws.py.

    torchrun --nproc_per_node=8 scripts/train_cluster.py \
        --data-dir results/data/ngeo_xxl_pd --arch resnet --param-scale 10M \
        --epochs 40 --batch-size 64 --amp bf16 --mine-hard-negatives

Guarantees
----------
* Mixed precision (bf16/fp16) is used **only** for the network forward/backward. Nothing
  that produces a label or a certificate goes through AMP: labels come from the exact
  sharded dataset (float64) and the zero-trust evaluation at the end of training runs the
  KKT certification in float64.
* Checkpoints are written every epoch and ``--resume`` restores model/optimizer/scheduler/
  epoch, so preemption on the cluster does not lose the run.
* metrics.jsonl (one JSON object per epoch) and summary.csv (one row per run) are the only
  logging surfaces; no fabricated values are ever written.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from exactmpc.data.dataset_builder import ShardedQPDataset
from exactmpc.models.detector import (
    ConstraintFeatureBuilder,
    ZeroTrustExactSolver,
    build_detector,
    count_parameters,
)

DEFAULT_DATA_DIR = "results/data/ngeo_dataset"


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------
def asymmetric_focal_loss(logits, targets, weights=None, *, gamma_pos: float = 0.0,
                          gamma_neg: float = 4.0, pos_weight: float | None = None,
                          eps: float = 1e-8):
    """Asymmetric focal BCE for sparse active sets (only ~n/kappa of the labels are 1).

    ``gamma_neg`` down-weights the overwhelming number of easy negatives, ``pos_weight``
    scales the positive term, ``weights`` (boundary margin weighting) re-weights individual
    constraints.
    """
    p = torch.sigmoid(logits)
    logp = F.logsigmoid(logits)
    log1mp = F.logsigmoid(-logits)
    pos_term = -torch.clamp(1.0 - p, min=0.0) ** gamma_pos * logp
    neg_term = -torch.clamp(p, min=0.0) ** gamma_neg * log1mp
    if pos_weight is not None:
        pos_term = pos_term * pos_weight
    loss = targets * pos_term + (1.0 - targets) * neg_term
    if weights is not None:
        loss = loss * weights
        denom = weights.sum().clamp(min=eps)
    else:
        denom = torch.as_tensor(float(loss.numel()), device=loss.device).clamp(min=eps)
    return loss.sum() / denom


def boundary_weights(slack, nu, *, tau: float = 1e-3, beta: float = 1.0,
                     gamma: float = 1.0, nu_small: float = 1e-3):
    """Boundary margin weighting: up-weight constraints with slack ~ 0 or a tiny nu.

    Exactly the constraints whose active/inactive status is numerically delicate (they sit
    on the boundary of the active set) get a larger loss weight.
    """
    crit = torch.exp(-slack.abs() / max(tau, 1e-12))
    small = ((nu > 0.0) & (nu < nu_small)).to(slack.dtype)
    return 1.0 + beta * crit + gamma * small


def dynamic_pos_weight(labels, target_pos_rate: float | None = None):
    """pos_weight = (#neg / #pos), optionally clipped toward ``target_pos_rate``."""
    pos = labels.sum().clamp(min=1.0)
    neg = labels.numel() - pos
    return (neg / pos).clamp(min=1.0, max=1e6)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
class FeatureDataset(torch.utils.data.Dataset):
    """Streams a sharded split and builds the detector features per sample."""

    def __init__(self, root: str, split: str = "train", limit: int | None = None):
        self.root, self.split = os.fspath(root), split
        self.ds = ShardedQPDataset(self.root, split)
        inst = self.ds.instance
        self.inst = inst
        self.fb = ConstraintFeatureBuilder(inst["P"], inst["G"])
        self.kappa = int(inst["kappa"])
        self.n = len(self.ds) if limit is None else min(int(limit), len(self.ds))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int):
        row = self.ds[index]
        theta = row["theta"]
        q = self.inst["Qth"] @ theta
        h = self.inst["h0"] + self.inst["Hth"] @ theta
        feat = self.fb.build(q, h, None).astype(np.float32)
        label = np.zeros(self.kappa, dtype=np.float32)
        label[row["active_idx"]] = 1.0
        nu = np.zeros(self.kappa, dtype=np.float64)
        nu[row["active_idx"]] = row["nu_star"]
        return (torch.from_numpy(feat), torch.from_numpy(label),
                torch.from_numpy(row["slack"]), torch.from_numpy(nu))

    def close(self):
        self.ds.close()


# --------------------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------------------
def cosine_warmup(step: int, total: int, warmup: int, min_ratio: float = 0.02) -> float:
    if step < warmup:
        return max(1e-8, (step + 1) / max(1, warmup))
    prog = (step - warmup) / max(1, total - warmup)
    prog = min(1.0, max(0.0, prog))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _amp_dtype(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[name]


def ddp_setup():
    """Initialize the process group if launched by torchrun; else single process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return rank, world, local


def _is_main(rank: int) -> bool:
    return rank == 0


def evaluate(model, loader, device, *, max_batches: int | None = None) -> dict:
    model.eval()
    tot_loss, tp, fp, fn, tn, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for i, (feat, label, slack, nu) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            feat, label = feat.to(device), label.to(device)
            logits = model(feat).float()
            w = boundary_weights(slack.to(device), nu.to(device))
            tot_loss += float(asymmetric_focal_loss(logits, label, w, gamma_neg=4.0))
            pred = (torch.sigmoid(logits) > 0.5).float()
            tp += float((pred * label).sum())
            fp += float((pred * (1 - label)).sum())
            fn += float(((1 - pred) * label).sum())
            tn += float(((1 - pred) * (1 - label)).sum())
            n += 1
    eps = 1e-12
    precision = tp / max(eps, tp + fp)
    recall = tp / max(eps, tp + fn)
    f1 = 2 * precision * recall / max(eps, precision + recall)
    return {"val_loss": tot_loss / max(1, n), "val_precision": precision,
            "val_recall": recall, "val_f1": f1,
            "val_accuracy": (tp + tn) / max(eps, tp + tn + fp + fn)}


def save_checkpoint(path: str, model, opt, sched, epoch: int, step: int, best: float, args):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    core = model.module if isinstance(model, DDP) else model
    torch.save({
        "model": core.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "epoch": epoch, "step": step, "best_f1": best,
        "args": vars(args),
    }, path)


def load_checkpoint(path: str, model, opt=None, sched=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    core = model.module if isinstance(model, DDP) else model
    core.load_state_dict(ckpt["model"])
    if opt is not None and ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])
    if sched is not None and ckpt.get("scheduler"):
        sched.load_state_dict(ckpt["scheduler"])
    return int(ckpt.get("epoch", 0)), int(ckpt.get("step", 0)), float(ckpt.get("best_f1", 0.0))


# --------------------------------------------------------------------------------------
# Hard-negative mining (DAgger style)
# --------------------------------------------------------------------------------------
def mine_hard_negatives(model, data_dir: str, split: str, *, limit: int, topk: int,
                        device, max_uncertain: int = 12):
    """Collect fallback states as (features, active-set labels) for re-training."""
    ds = ShardedQPDataset(data_dir, split)
    inst = ds.instance
    fb = ConstraintFeatureBuilder(inst["P"], inst["G"])
    solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=topk,
                                  max_uncertain=max_uncertain, use_reference=True)
    core = model.module if isinstance(model, DDP) else model
    feats, labels = [], []
    try:
        for i in range(min(limit, len(ds))):
            row = ds[i]
            theta = row["theta"]
            q = inst["Qth"] @ theta
            h = inst["h0"] + inst["Hth"] @ theta
            solver.solve(q, h, model=core)
        for hn in solver.hard_negatives:
            lab = np.zeros(inst["kappa"], dtype=np.float32)
            lab[hn["active_set"]] = 1.0
            feats.append(torch.from_numpy(hn["features"].astype(np.float32)))
            labels.append(torch.from_numpy(lab))
    finally:
        ds.close()
    if not feats:
        return None, None
    return torch.stack(feats), torch.stack(labels)


# --------------------------------------------------------------------------------------
# Zero-trust evaluation at the end of training (real measurements only)
# --------------------------------------------------------------------------------------
def evaluate_zero_trust(model, data_dir: str, split: str, *, topk: int, limit: int) -> dict:
    ds = ShardedQPDataset(data_dir, split)
    inst = ds.instance
    fb = ConstraintFeatureBuilder(inst["P"], inst["G"])
    solver = ZeroTrustExactSolver(inst["P"], inst["G"], topk=topk, use_reference=True)
    core = model.module if isinstance(model, DDP) else model
    try:
        for i in range(min(limit, len(ds))):
            row = ds[i]
            theta = row["theta"]
            q = inst["Qth"] @ theta
            h = inst["h0"] + inst["Hth"] @ theta
            solver.solve(q, h, model=core)
    finally:
        ds.close()
    return solver.summary()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the zero-trust active-set detector")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--arch", choices=("resnet", "transformer", "ssm"), default="resnet")
    ap.add_argument("--param-scale", default="100K")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="none")
    ap.add_argument("--gamma-neg", type=float, default=2.0)
    ap.add_argument("--gamma-pos", type=float, default=0.0)
    ap.add_argument("--pos-weight-mode", choices=("none", "dynamic"), default="none",
                    help="dynamic = #neg/#pos (re-centres the calibrated probability on the "
                         "0.5 decision threshold, which hurts a log-likelihood beam search)")
    ap.add_argument("--boundary-tau", type=float, default=1e-3)
    ap.add_argument("--boundary-beta", type=float, default=1.0)
    ap.add_argument("--boundary-gamma", type=float, default=1.0)
    ap.add_argument("--mine-hard-negatives", action="store_true")
    ap.add_argument("--mine-every", type=int, default=2)
    ap.add_argument("--mine-count", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--out-dir", default="results/runs/train")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--eval-samples", type=int, default=128, help="samples for the zero-trust eval")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--run-id", default=None)
    return ap


def train(args) -> dict:
    rank, world, local = ddp_setup()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = _amp_dtype(args.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"

    train_ds = FeatureDataset(args.data_dir, "train", args.limit_train)
    val_ds = FeatureDataset(args.data_dir, "val", args.limit_val)
    kappa = train_ds.kappa
    n_dim = int(train_ds.inst["n"])
    horizon = int(train_ds.inst["horizon"])

    sampler = None
    if world > 1:
        sampler = torch.utils.data.DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                                     shuffle=True, drop_last=False)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        drop_last=False, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                             num_workers=0)

    model = build_detector(args.arch, args.param_scale, kappa=kappa,
                           block_size=args.block_size).to(device)
    n_params = count_parameters(model)
    if world > 1:
        model = DDP(model, device_ids=[local] if device.type == "cuda" else None)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader) // (1 if world == 1 else world))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = int(args.warmup_frac * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_warmup(s, total_steps, warmup))

    out_dir = args.out_dir
    if _is_main(rank):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "hyperparameters.json"), "w", encoding="utf-8") as fh:
            json.dump({**vars(args), "n_params": n_params, "kappa": kappa, "n": n_dim,
                       "horizon": horizon, "world_size": world, "device": str(device),
                       "amp_active": use_amp}, fh, indent=2)

    start_epoch, global_step, best_f1 = 0, 0, 0.0
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    if args.resume and os.path.exists(ckpt_path):
        start_epoch, global_step, best_f1 = load_checkpoint(ckpt_path, model, opt, sched)
        if _is_main(rank):
            print(f"[resume] epoch={start_epoch} step={global_step} best_f1={best_f1:.4f}")

    hn_feats = hn_labels = None
    history = []
    t_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        ep_loss, nb = 0.0, 0
        t0 = time.perf_counter()
        for feat, label, slack, nu in train_loader:
            if hn_feats is not None:
                feat = torch.cat([feat, hn_feats], dim=0)
                label = torch.cat([label, hn_labels], dim=0)
                slack = torch.cat([slack, torch.zeros_like(hn_feats[:, :, 0])], dim=0)
                nu = torch.cat([nu, torch.ones_like(hn_feats[:, :, 0])], dim=0)
            feat, label = feat.to(device), label.to(device)
            slack_d, nu_d = slack.to(device), nu.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                enabled=use_amp):
                logits = model(feat)
            # loss and weights are computed in float32 from the network output
            logits = logits.float()
            weights = boundary_weights(slack_d, nu_d, tau=args.boundary_tau,
                                      beta=args.boundary_beta, gamma=args.boundary_gamma)
            pos_w = dynamic_pos_weight(label) if args.pos_weight_mode == "dynamic" else None
            loss = asymmetric_focal_loss(logits, label, weights, gamma_pos=args.gamma_pos,
                                         gamma_neg=args.gamma_neg, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            global_step += 1
            ep_loss += float(loss.detach())
            nb += 1

        train_loss = ep_loss / max(1, nb)
        core = model.module if isinstance(model, DDP) else model
        val = evaluate(core, val_loader, device)
        rec = {"epoch": epoch + 1, "train_loss": train_loss, "global_step": global_step,
               "lr": float(opt.param_groups[0]["lr"]),
               "epoch_time_s": time.perf_counter() - t0, **val,
               "amp": args.amp, "params": n_params, "kappa": kappa, "n": n_dim}
        history.append(rec)

        if _is_main(rank):
            with open(os.path.join(out_dir, "metrics.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"epoch {epoch + 1}/{args.epochs} loss={train_loss:.4f} "
                  f"val_f1={val['val_f1']:.4f} lr={rec['lr']:.2e} "
                  f"({rec['epoch_time_s']:.1f}s)")
        best_f1 = max(best_f1, val["val_f1"])
        if _is_main(rank):
            save_checkpoint(ckpt_path, model, opt, sched, epoch + 1, global_step, best_f1, args)

        if args.mine_hard_negatives and (epoch + 1) % max(1, args.mine_every) == 0:
            f, lab = mine_hard_negatives(core, args.data_dir, "train", limit=args.mine_count,
                                         topk=args.topk, device=device)
            if f is not None:
                hn_feats, hn_labels = (f, lab) if hn_feats is None else (
                    torch.cat([hn_feats, f]), torch.cat([hn_labels, lab]))
                if _is_main(rank):
                    print(f"  mined {f.shape[0]} hard negatives (buffer {hn_feats.shape[0]})")

    train_time = time.perf_counter() - t_start
    core = model.module if isinstance(model, DDP) else model
    zt = evaluate_zero_trust(core, args.data_dir, "val", topk=args.topk,
                             limit=args.eval_samples) if _is_main(rank) else {}

    summary = {
        "run_id": args.run_id or os.path.basename(os.path.normpath(out_dir)),
        "arch": args.arch, "param_scale": args.param_scale, "params": n_params,
        "kappa": kappa, "n": n_dim, "horizon": horizon,
        "preset": os.path.basename(os.path.normpath(args.data_dir)),
        "data_dir": args.data_dir, "epochs": args.epochs, "batch_size": args.batch_size,
        "amp": args.amp, "world_size": world, "seed": args.seed,
        "train_time_s": train_time,
        "final_train_loss": history[-1]["train_loss"] if history else float("nan"),
        "final_val_loss": history[-1]["val_loss"] if history else float("nan"),
        "val_f1": history[-1]["val_f1"] if history else float("nan"),
        "best_val_f1": best_f1,
        **{f"zt_{k}": v for k, v in zt.items()},
    }

    if _is_main(rank):
        with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        print(json.dumps({k: v for k, v in summary.items()
                          if k in ("params", "kappa", "val_f1", "zt_top1_hit_rate",
                                   "zt_topk_hit_rate", "zt_fallback_rate",
                                   "zt_max_suboptimality", "zt_latency_ms_p50")}, indent=2))
    train_ds.close()
    val_ds.close()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return summary


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not os.path.exists(os.path.join(args.data_dir, "manifest.json")):
        print(f"error: no dataset manifest in {args.data_dir}. "
              f"Build one with: python -m exactmpc.data.dataset_builder --preset tiny",
              file=sys.stderr)
        return 2
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
