"""Tests for the parallel sharded data factory.

STATUS: IMPLEMENTED. Presets, feasibility-by-construction, certified labels, disjoint
splits, OOD corners, closed-loop persistence, streaming reader and manifest.
"""

import json
import os

import numpy as np
import pytest

from exactmpc.data.dataset_builder import (
    PRESETS,
    SPLITS,
    ShardedQPDataset,
    build_dataset,
    closed_loop_thetas,
    make_instance,
    qh_of,
    sobol_plus_walk,
)


def test_presets_cover_kappa_grid():
    assert PRESETS["tiny"]["kappa"] == 20
    assert PRESETS["medium"]["kappa"] == 100
    assert PRESETS["large"]["kappa"] == 500
    assert PRESETS["xl"]["kappa"] == 2000
    assert PRESETS["xxl"]["kappa"] == 5000


@pytest.mark.parametrize("variant", ["pd", "singular"])
def test_instance_is_feasible_by_construction(variant):
    inst = make_instance(6, 10, 8, variant=variant, seed=0)
    assert inst["G"].shape == (10, 6)
    assert inst["Qth"].shape == (6, inst["theta_dim"])
    assert inst["Hth"].shape == (10, inst["theta_dim"])
    assert inst["h0"].shape == (10,)
    theta = sobol_plus_walk(64, inst["theta_dim"], seed=1, theta_max=inst["theta_max"],
                            corners=True)
    _, h = qh_of(inst, theta.T)
    assert np.all(h >= 0.0), "u = 0 must stay feasible for every sampled theta"


def test_sobol_plus_walk_stays_in_box():
    theta = sobol_plus_walk(200, 6, seed=0, theta_max=1.0)
    assert theta.shape == (200, 6)
    assert np.all(np.abs(theta) <= 1.35 + 1e-12)
    corners = sobol_plus_walk(50, 6, seed=0, theta_max=1.0, corners=True)
    assert np.max(np.abs(corners)) > 1.0


def test_build_dataset_produces_certified_splits(tmp_path):
    manifest = build_dataset("tiny", 120, out_dir=str(tmp_path), seed=0,
                             shard_size=32, n_jobs=1, splits=SPLITS)
    assert set(manifest["splits"]) == set(SPLITS)
    assert manifest["total_samples"] > 0
    assert manifest["kappa"] == PRESETS["tiny"]["kappa"]
    assert os.path.exists(manifest["manifest_path"])

    total_dropped = sum(v["dropped"] for v in manifest["splits"].values())
    assert total_dropped == 0, "every tiny-preset sample must be certifiable"
    assert sum(v["samples"] for v in manifest["splits"].values()) == manifest["total_samples"]

    with ShardedQPDataset(str(tmp_path), "train") as ds:
        assert len(ds) == manifest["splits"]["train"]["samples"]
        row = ds[0]
        assert row["certified"]
        kappa = ds.instance["kappa"]
        assert row["slack"].shape == (kappa,)
        assert np.max(row["slack"]) <= 1e-10, "certified primal feasibility"
        assert np.all(row["nu_star"] >= -1e-10), "certified dual feasibility"
        assert np.isfinite(row["delta_price"])
        assert np.all(row["active_idx"] >= 0) and np.all(row["active_idx"] < kappa)


def test_ood_split_is_a_different_qp_and_at_the_box_corners(tmp_path):
    build_dataset("tiny", 80, out_dir=str(tmp_path), seed=3, shard_size=64, n_jobs=1)
    with ShardedQPDataset(str(tmp_path), "train") as tr, \
            ShardedQPDataset(str(tmp_path), "test_ood") as ood:
        P_tr, P_ood = tr.instance["P"], ood.instance["P"]
        assert not np.allclose(P_tr, P_ood), "OOD must perturb the plant"
        theta_ood = np.stack([ood[i]["theta"] for i in range(len(ood))])
        assert np.max(np.abs(theta_ood)) > 1.0, "OOD must reach the extreme faces"


def test_closed_loop_trajectories_carry_previous_active_set(tmp_path):
    inst = make_instance(6, 10, 8, seed=0)
    theta = closed_loop_thetas(inst, 24, seed=0, traj_len=8)
    assert theta.shape == (24, inst["theta_dim"])
    assert np.all(np.isfinite(theta))
    manifest = build_dataset("tiny", 80, out_dir=str(tmp_path), seed=1, shard_size=64,
                             n_jobs=1, mode="closed_loop", splits=("train", "val"))
    assert manifest["mode"] == "closed_loop"
    with ShardedQPDataset(str(tmp_path), "train") as ds:
        rows = [ds[i] for i in range(len(ds))]
        assert any(r["prev_idx"].size > 0 for r in rows), "persistence labels are present"


def test_parallel_generation_matches_serial_count(tmp_path):
    a = build_dataset("tiny", 96, out_dir=str(tmp_path / "serial"), seed=5,
                      shard_size=32, n_jobs=1, splits=("train", "val"))
    b = build_dataset("tiny", 96, out_dir=str(tmp_path / "parallel"), seed=5,
                      shard_size=32, n_jobs=2, splits=("train", "val"))
    assert a["total_samples"] == b["total_samples"]
    assert set(a["splits"]) == set(b["splits"])


def test_streaming_reader_features_and_batch(tmp_path):
    build_dataset("tiny", 60, out_dir=str(tmp_path), seed=2, shard_size=32, n_jobs=1,
                  splits=("train",))
    with ShardedQPDataset(str(tmp_path), "train") as ds:
        feats, labels = ds.features(0, min(10, len(ds)))
        assert feats.shape == (min(10, len(ds)), ds.instance["kappa"], 10)
        assert labels.shape == feats.shape[:2]
        assert set(np.unique(labels)) <= {0.0, 1.0}
        batch = ds.batch(range(min(5, len(ds))))
        assert batch["labels"].shape[1] == ds.instance["kappa"]


def test_manifest_is_json_serialisable(tmp_path):
    build_dataset("tiny", 40, out_dir=str(tmp_path), seed=0, shard_size=32, n_jobs=1,
                  splits=("train",))
    with open(tmp_path / "manifest.json", encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["preset"] == "tiny"
    assert data["variant"] == "pd"
    assert data["files"]
