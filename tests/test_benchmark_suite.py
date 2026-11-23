import os
import numpy as np

from exactmpc.data import generate_instance, generate_level, LEVELS


def test_generate_instance_shapes():
    inst = generate_instance(4, 6, seed=1)
    assert set(inst.keys()) >= {"P", "q", "G", "h", "u_feasible"}
    assert inst["P"].shape == (4, 4)
    assert inst["q"].shape == (4,)
    assert inst["G"].shape == (6, 4)
    assert inst["h"].shape == (6,)
    assert inst["u_feasible"].shape == (4,)
    for v in inst.values():
        assert v.dtype == np.float64
    # feasibility of u_feasible
    assert np.all(inst["G"] @ inst["u_feasible"] <= inst["h"] + 1e-9)


def test_generate_level_file(tmp_path):
    outdir = str(tmp_path)
    path = generate_level("L1", n_instances=2, seed=2, outdir=outdir, n_jobs=1)
    assert os.path.exists(path)
    data = np.load(path)
    assert data["P"].shape == (2, 4, 4)
    assert data["q"].shape == (2, 4)
    assert data["G"].shape == (2, 6, 4)
    assert data["h"].shape == (2, 6)
    assert str(data["level"]) == "L1"


def test_levels_importable():
    assert "L4" in LEVELS
    assert LEVELS["L4"]["n"] == 100
