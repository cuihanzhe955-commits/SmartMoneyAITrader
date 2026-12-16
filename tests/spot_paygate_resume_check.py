import numpy as np
import pytest
import torch

from scripts import spot_paygate_model as model
from scripts import spot_focusnet_train as training
from scripts import spot_model_checkpoint as checkpoints
from scripts.spot_model_store import Vault


class InterruptedTraining(RuntimeError):
    pass


@pytest.fixture
def deterministic_cpu(monkeypatch):
    threads = torch.get_num_threads()
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    rng_state = torch.get_rng_state()
    # The trainer uses torch.manual_seed, which also schedules seeds on accelerators.
    monkeypatch.setattr(torch, "manual_seed", torch.default_generator.manual_seed)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_rng_state(rng_state)
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.set_num_threads(threads)


def checkpoint_bytes(vault, job, step):
    folder = vault.root / "checkpoints" / job
    (path,) = folder.glob(f"{step:08d}-*.npz")
    return path.read_bytes()


def test_paygate_training_resumes_with_identical_model_and_optimizer(
    tmp_path, deterministic_cpu
):
    vaults = tuple(Vault(tmp_path / name, create=True) for name in ("left", "right"))
    rng = np.random.default_rng(17)
    features = rng.normal(0, 0.2, (24, model.WIDTH)).astype(np.float32)
    gross = rng.uniform(-325, 425, len(features))
    eval_features = rng.normal(0, 0.2, (8, model.WIDTH)).astype(np.float32)
    eval_gross = rng.uniform(-325, 425, len(eval_features))
    options = {"batch": 8, "epochs": 2, "lr": 0.001, "save_every": 1}
    interrupted_job = "paygate-interrupted"
    control_job = "paygate-continuous"
    seen = []

    def run(job, notify=None):
        return training.train(
            torch,
            vaults,
            job,
            {"source": "paygate-synthetic"},
            None,
            (features, model.labels(gross)),
            (eval_features, eval_gross),
            options,
            seed=29,
            pick=lambda _: "cpu",
            model=model,
            notify=notify,
        )

    def interrupt(step):
        seen.append(step)
        if step == 4:  # First batch of the second epoch.
            raise InterruptedTraining

    with pytest.raises(InterruptedTraining):
        run(interrupted_job, notify=interrupt)
    assert seen == [1, 2, 3, 4]
    saved = checkpoint_bytes(vaults[0], interrupted_job, 4)
    assert checkpoint_bytes(vaults[1], interrupted_job, 4) == saved

    seen.clear()
    resumed, resume_info = run(interrupted_job, notify=seen.append)
    full, control_info = run(control_job)
    assert seen == [5, 6]
    assert checkpoint_bytes(vaults[0], interrupted_job, 4) == saved
    assert resume_info["identity"] != control_info["identity"]
    for key in ("trace", "steps", "epoch", "replicas_per_disk", "devices"):
        assert resume_info[key] == control_info[key]
    assert resume_info["steps"] == {"cpu": 6, "cuda": 0}
    assert resumed.keys() == full.keys()
    for name in full:
        np.testing.assert_array_equal(resumed[name], full[name])

    # Compare final optimizer state even if the earlier epoch won selection.
    resumed_raw = checkpoint_bytes(vaults[0], interrupted_job, 6)
    control_raw = checkpoint_bytes(vaults[0], control_job, 6)
    assert checkpoint_bytes(vaults[1], interrupted_job, 6) == resumed_raw
    _, resumed_state, resumed_arrays = checkpoints.decode(
        resumed_raw, resume_info["identity"], 6
    )
    _, control_state, control_arrays = checkpoints.decode(
        control_raw, control_info["identity"], 6
    )
    assert resumed_state == control_state
    assert resumed_arrays.keys() == control_arrays.keys()
    assert any(key.startswith("adam.") for key in control_arrays)
    for key in control_arrays:
        np.testing.assert_array_equal(resumed_arrays[key], control_arrays[key])
