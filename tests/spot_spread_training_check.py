"""Explicit CPU checks for the PyTorch training environment."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import spot_model_checkpoint as checkpoints
from scripts import spot_spread_model as model
from scripts import spot_spread_train as training

JOB = "spread-resume-test"
OPTIONS = {"batch": 8, "epochs": 2, "lr": 0.001, "save_every": 1}


class TrainingInterrupted(RuntimeError):
    pass


def vaults(root):
    return tuple(SimpleNamespace(root=root / name) for name in ("left", "right"))


@pytest.fixture
def exercise():
    original = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(17)
    features = rng.normal(size=(16, model.WIDTH)).astype(np.float32)
    gross = np.array([100, -180, 200, 130, -280, 125, -75, -25] * 2, dtype=np.float64)
    labels = model.labels(gross)
    try:
        yield (features, labels), (features, gross)
    finally:
        torch.use_deterministic_algorithms(original, warn_only=warn_only)


def run(disks, data, *, identity=None, notify=None):
    xy, selection = data
    if identity is None:
        identity = {"source": "synthetic"}
    return training.train(
        torch,
        disks,
        JOB,
        identity,
        None,
        xy,
        selection,
        OPTIONS,
        seed=29,
        pick=lambda _: "cpu",
        notify=notify,
    )


def sample(vault, step):
    folder = vault.root / "checkpoints" / JOB
    (file,) = folder.glob(f"{step:08d}-*.npz")
    return file


def interrupt(step):
    assert step == 1
    raise TrainingInterrupted


def test_resumed_training_matches_continuous_model_and_optimizer(tmp_path, exercise):
    control = vaults(tmp_path / "control")
    restart = vaults(tmp_path / "restart")
    full, expected = run(control, exercise)
    assert expected["steps"] == {"cpu": 4, "cuda": 0}

    with pytest.raises(TrainingInterrupted):
        run(restart, exercise, notify=interrupt)

    # Simulate publication to the backup before the primary got its copy.
    sample(restart[0], 1).unlink()
    resumed, observed = run(restart, exercise)
    assert expected == observed
    assert full.keys() == resumed.keys()
    for name, values in full.items():
        np.testing.assert_array_equal(resumed[name], values)

    for step in (1, 2, 3, 4):
        before = sample(control[0], step).read_bytes()
        after = sample(restart[0], step).read_bytes()
        assert sample(restart[1], step).read_bytes() == after
        _, expected_state, expected_arrays = checkpoints.decode(
            before, expected["identity"], step
        )
        _, observed_state, observed_arrays = checkpoints.decode(
            after, observed["identity"], step
        )
        assert observed_state == expected_state
        assert observed_arrays.keys() == expected_arrays.keys()
        assert any(key.startswith("adam.") for key in observed_arrays)
        for key in expected_arrays:
            np.testing.assert_array_equal(observed_arrays[key], expected_arrays[key])


def test_new_identity_cannot_resume_existing_state(tmp_path, exercise):
    disks = vaults(tmp_path)
    with pytest.raises(TrainingInterrupted):
        run(disks, exercise, notify=interrupt)

    with pytest.raises(ValueError, match="other model, dataset or protocol"):
        run(disks, exercise, identity={"source": "different"})


def test_tampered_only_copy_is_not_replaced_by_a_silent_restart(tmp_path, exercise):
    disks = vaults(tmp_path)
    with pytest.raises(TrainingInterrupted):
        run(disks, exercise, notify=interrupt)
    sample(disks[0], 1).unlink()
    backup = sample(disks[1], 1)
    backup.write_bytes(b"corrupt sole checkpoint")
    with pytest.raises(ValueError, match="all snapshots corrupt"):
        run(disks, exercise)
    assert backup.read_bytes() == b"corrupt sole checkpoint"
    assert not list((disks[0].root / "checkpoints" / JOB).glob("*.npz"))


def test_breadth_and_support_exclude_own_return_and_context_symbols():
    gross = np.array([100, 120, 200, 80, 200, 60, -20, -40], dtype=np.float64)
    baseline = model.labels(gross)
    changed_own = gross.copy()
    changed_own[0] = -250
    changed_context = gross.copy()
    changed_context[[2, 4]] = [-700, -800]

    np.testing.assert_array_equal(model.labels(changed_own)[0, 2:4], baseline[0, 2:4])
    assert model.labels(changed_own)[0, 4] != baseline[0, 4]
    assert baseline[0, 2] == 1.0
    assert baseline[0, 3] == pytest.approx(40 / 250)
    np.testing.assert_array_equal(
        model.labels(changed_context)[list(model.TARGETS)],
        baseline[list(model.TARGETS)],
    )


@pytest.mark.parametrize(
    ("capacity", "available", "device", "delays"),
    [
        ("wait", True, "cpu", []),
        ("full", False, "cpu", []),
        ("full", True, "cuda", []),
        ("paced", True, "cuda", [0.35]),
    ],
)
def test_choose_device_with_telemetry_and_cuda_availability(
    monkeypatch, capacity, available, device, delays
):
    received = []
    monkeypatch.setattr(training.capacity, "sample", lambda: "sample")
    monkeypatch.setattr(training.capacity, "decide", lambda _: capacity)
    monkeypatch.setattr(training, "time", SimpleNamespace(sleep=received.append))
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available))
    assert training.choose_device(fake) == device
    assert received == delays
