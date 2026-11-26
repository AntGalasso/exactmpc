"""Tests for the distributed training pipeline and the Adaption Lab launcher.

STATUS: IMPLEMENTED. Single-process smoke training, resume, loss/weighting, job
manifests, credit budget and dry run.
"""

import csv
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from exactmpc.data.dataset_builder import build_dataset  # noqa: E402


def _load_script(name: str):
    path = os.path.join(ROOT, "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _load_script("train_cluster")
la = _load_script("launch_adaption")


# ------------------------------------------------------------------------------ loss
def test_boundary_weights_emphasise_critical_constraints():
    slack = torch.tensor([[0.0, 1e-6, 5.0]])
    nu = torch.tensor([[1e-3, 0.0, 0.0]])
    w = tc.boundary_weights(slack, nu, tau=1e-3)
    assert w.shape == slack.shape
    assert float(w[0, 0]) >= 2.0 * float(w[0, 2]), "slack ~ 0 must be up-weighted"
    assert float(w[0, 2]) == 1.0
    # a tiny but positive multiplier is also critical (active/inactive is delicate)
    w2 = tc.boundary_weights(slack, torch.tensor([[5e-4, 0.0, 0.0]]), tau=1e-3)
    assert float(w2[0, 0]) > float(w[0, 0])


def test_asymmetric_focal_loss_is_finite_and_prefers_correct_logits():
    labels = torch.zeros(4, 20)
    labels[:, :3] = 1.0
    good = torch.where(labels > 0.5, 4.0, -4.0)
    bad = -good
    loss_good = tc.asymmetric_focal_loss(good, labels, gamma_neg=4.0)
    loss_bad = tc.asymmetric_focal_loss(bad, labels, gamma_neg=4.0)
    assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)
    assert float(loss_good) < float(loss_bad)
    pw = tc.dynamic_pos_weight(labels)
    assert float(pw) == pytest.approx(17 / 3, rel=1e-5)


# ---------------------------------------------------------------------------- training
@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ngeo_data")
    build_dataset("tiny", 64, out_dir=str(root), seed=0, shard_size=32, n_jobs=1,
                  splits=("train", "val"))
    return str(root)


def _args(data_dir, out_dir, **overrides):
    argv = ["--data-dir", data_dir, "--out-dir", out_dir, "--epochs", "1",
            "--batch-size", "8", "--arch", "resnet", "--param-scale", "100K",
            "--limit-train", "16", "--limit-val", "8", "--eval-samples", "4",
            "--topk", "4", "--amp", "none", "--seed", "0"]
    for key, value in overrides.items():
        flag = f"--{key.replace('_', '-')}"
        argv += [flag] if value is True else [flag, str(value)]
    return tc.build_arg_parser().parse_args(argv)


def test_single_process_training_writes_metrics_and_summary(tiny_dataset, tmp_path):
    out = str(tmp_path / "run")
    summary = tc.train(_args(tiny_dataset, out, epochs=2))
    assert os.path.exists(os.path.join(out, "metrics.jsonl"))
    assert os.path.exists(os.path.join(out, "summary.csv"))
    assert os.path.exists(os.path.join(out, "checkpoint.pt"))
    assert os.path.exists(os.path.join(out, "hyperparameters.json"))

    with open(os.path.join(out, "metrics.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) == 2
    assert all(np.isfinite(r["train_loss"]) for r in rows)
    assert all(0.0 <= r["val_f1"] <= 1.0 for r in rows)

    with open(os.path.join(out, "summary.csv"), newline="", encoding="utf-8") as fh:
        final = next(csv.DictReader(fh))
    assert int(float(final["params"])) == summary["params"]
    assert int(float(final["kappa"])) == 20
    assert float(final["zt_max_suboptimality"]) <= 1e-10
    assert float(final["train_time_s"]) > 0.0
    assert 0.0 <= float(final["zt_topk_hit_rate"]) <= 1.0
    assert 0.0 <= float(final["zt_fallback_rate"]) <= 1.0


def test_resume_continues_from_checkpoint(tiny_dataset, tmp_path):
    out = str(tmp_path / "run")
    tc.train(_args(tiny_dataset, out, epochs=1))
    summary = tc.train(_args(tiny_dataset, out, epochs=2, resume=True))
    ckpt = torch.load(os.path.join(out, "checkpoint.pt"), weights_only=False)
    assert int(ckpt["epoch"]) == 2
    with open(os.path.join(out, "metrics.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert [r["epoch"] for r in rows] == [1, 2]
    assert np.isfinite(summary["final_val_loss"])


def test_hard_negative_mining_adds_labels(tiny_dataset):
    ds = tc.FeatureDataset(tiny_dataset, "train", limit=8)
    model = tc.build_detector("resnet", "100K", kappa=ds.kappa)
    feats, labels = tc.mine_hard_negatives(model, tiny_dataset, "train", limit=4, topk=1,
                                           device=torch.device("cpu"))
    ds.close()
    assert feats is not None and labels is not None
    assert feats.shape[1] == ds.kappa
    assert feats.shape[2] == 10
    assert set(np.unique(labels.numpy())) <= {0.0, 1.0}


# ---------------------------------------------------------------------------- launcher
def test_job_manifest_and_credit_estimate():
    job = la.job_manifest(preset="large", arch="resnet", param_scale="10M", kappa=500,
                          dataset_size=100_000, gpus=8, data_root="results/data/x")
    for key in ("run_id", "arch", "param_scale", "kappa", "dataset_size", "command",
                "dataset_dir", "epochs", "gpus"):
        assert key in job
    est = la.estimate_credits(job)
    assert est["total_credits"] > 0
    assert est["train_gpu_hours"] > 0
    assert est["wall_hours"] == pytest.approx(est["train_gpu_hours"] / 8, rel=1e-9)


def test_sweep_grid_shape_and_budget_selection():
    grid = la.sweep_grid(param_scales=("100K", "1M"), kappas=(20, 500),
                         dataset_sizes=(1000, 10_000), gpus=2)
    assert len(grid) == 2 * 2 * 2
    accepted, skipped = la.select_within_budget(grid, max_credits=1.0)
    spent = sum(j["estimate"]["total_credits"] for j in accepted)
    assert spent <= 1.0
    assert len(accepted) + len(skipped) == len(grid)


def test_submit_without_api_key_fails_cleanly(monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    job = la.job_manifest(preset="tiny", arch="resnet", param_scale="100K", kappa=20,
                          dataset_size=100, gpus=1, data_root="results/data/x")
    res = la.submit_job(job, api_key=None)
    assert res["ok"] is False
    assert "ADAPTION_API_KEY" in res["error"]


def test_dry_run_validates_manifests_and_trains_one_epoch(tmp_path):
    out = str(tmp_path / "adaption")
    rc = la.main(["--preset", "tiny", "--arch", "resnet", "--param-scale", "100K",
                  "--kappa", "20", "--dataset-size", "64", "--gpus", "2",
                  "--max-credits", "10", "--dry-run", "--out-dir", out,
                  "--json-out", os.path.join(out, "dry_run.json")])
    assert rc == 0
    with open(os.path.join(out, "job_manifests.json"), encoding="utf-8") as fh:
        manifests = json.load(fh)
    assert manifests["jobs"]
    assert manifests["total_credits"] <= 10
    with open(os.path.join(out, "dry_run.json"), encoding="utf-8") as fh:
        report = json.load(fh)
    assert report["smoke"]["returncode"] == 0
    assert report["smoke"]["summary_csv"] is not None
    assert os.path.exists(report["smoke"]["summary_csv"])


def test_jsonl_export_rows_are_prompt_completion_with_exact_indices():
    inst = {"n": 2, "kappa": 2, "P": np.eye(2), "G": np.eye(2)}
    row = {"active_idx": np.array([1]), "nu_star": np.array([0.25])}
    prompt = la._prompt(inst, np.zeros(3), np.array([1.0, 2.0]), np.array([1.0, 1.0]))
    completion = json.loads(json.dumps(la._completion(row)))
    assert prompt.startswith("Convex QP")
    payload = json.loads(prompt.split("\n", 1)[1])
    assert payload["kappa"] == 2 and len(payload["G"]) == 4
    assert completion["active_set"] == [1]
    assert completion["multipliers"] == [0.25] and completion["certified"] is True
    assert la.MIN_JSONL_ROWS >= 1024
    assert la.DEFAULT_MODEL == "Qwen/Qwen3.5-2B"
    assert la.ADAPTION_MODELS == ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")


def test_gpu_sweep_plan_and_torchrun_command():
    gs = _load_script("run_gpu_sweep")
    plan = gs.build_plan(archs=["resnet", "ssm"], param_scales=["100K"],
                         kappas=[20], dataset_sizes=[1000])
    assert len(plan) == 2
    assert plan[0]["run_id"] == "tiny-k20-resnet-100K-n1000"
    cmd = gs.run_command(plan[0], data_dir="data", out_dir="runs/x", gpus=2,
                         epochs=3, batch_size=8)
    assert cmd[1:3] == ["-m", "torch.distributed.run"]
    assert "--nproc_per_node=2" in cmd
    assert cmd[cmd.index("--arch") + 1] == "resnet"
    assert cmd[cmd.index("--epochs") + 1] == "3"
    assert cmd[cmd.index("--out-dir") + 1] == "runs/x"
    assert gs.main(["--dry-run", "--archs", "resnet", "--kappas", "20",
                    "--param-scales", "100K", "--dataset-sizes", "1000"]) == 0


def test_dry_run_rejects_empty_budget(tmp_path):
    rc = la.main(["--preset", "tiny", "--param-scale", "100K", "--kappa", "20",
                  "--dataset-size", "1000", "--max-credits", "1e-12", "--dry-run",
                  "--out-dir", str(tmp_path)])
    assert rc == 2
