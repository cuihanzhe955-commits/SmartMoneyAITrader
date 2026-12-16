import numpy as np
import pytest

from scripts import spot_model_status as status
from scripts.spot_model_checkpoint import Checkpoints
from scripts.spot_model_store import Vault


def pair(tmp_path, steps=(2, 4), wrong_step=False):
    vaults = [Vault(tmp_path / k, create=True) for k in ("alpha", "beta")]
    spec = {
        "rows": 8,
        "batch": 2,
        "epochs": 1,
        "parameter_order": ["x"],
        "seed": 42,
        "inputs": {"seed_source": "prior"},
    }
    cp = Checkpoints(*vaults, "tiny-42", spec)
    row = {
        "job": cp.job,
        "identity": cp.signature,
        "parent": "prior",
        "seed": 42,
        "curve": [0.75],
        "steps": 4,
    }
    for step in steps:
        cursor = {"epoch": step // 4, "next_batch": step % 4, "curve": row["curve"][: step // 4]}
        data = {
            "model.x": np.array([float(step)]),
            "rng.cpu": np.array([1], np.uint8),
            "rng.cuda": np.array([2], np.uint8),
            "opt.0.step": np.array(step - int(wrong_step), np.float32),
        }
        cp.save(step, cursor, data)
    return vaults, row, {"x": np.array([4.0])}


def test_full_chain_including_export(tmp_path):
    v, row, w = pair(tmp_path)
    assert status.validate_pair(v, row, w, 2) == 2
    w["x"][0] = 3
    with pytest.raises(ValueError, match="export"):
        status.validate_pair(v, row, w, 2)


def test_older_mirror_corruption_is_visible_even_with_good_latest(tmp_path):
    v, row, w = pair(tmp_path)
    path = next(v[1].root.glob("checkpoints/tiny-42/00000002-*.npz"))
    path.write_bytes(b"fault-in-test-only")
    with pytest.raises(ValueError, match="damaged"):
        status.validate_pair(v, row, w, 2)


@pytest.mark.parametrize(
    "steps,wrong,why", [((4,), False, "gap"), ((2,), False, "missing final"), ((2, 4), True, "optimizer")]
)
def test_snapshot_boundaries(tmp_path, steps, wrong, why):
    v, row, w = pair(tmp_path, steps, wrong)
    with pytest.raises(ValueError, match=why):
        status.validate_pair(v, row, w, 2)
