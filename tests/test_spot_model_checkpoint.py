import numpy as np
import pytest

from scripts.spot_model_checkpoint import Checkpoints
from scripts.spot_model_store import Vault

IDENTITY = {"seed": 3, "data": "a" * 64}
JOB = "fit-3"
REJECTED = (ValueError, OSError)


@pytest.fixture
def stores(tmp_path):
    return Vault(tmp_path / "A", create=True), Vault(tmp_path / "B", create=True)


def save(checkpoints, step):
    checkpoints.save(
        step,
        {"epoch": step, "cursor": [step, 0]},
        {"weights": np.array([step, -step], dtype=np.float32)},
    )


def assert_latest(checkpoints, expected_step):
    step, state, arrays = checkpoints.latest()
    assert step == expected_step
    assert state == {"epoch": expected_step, "cursor": [expected_step, 0]}
    assert set(arrays) == {"weights"}
    assert arrays["weights"].dtype == np.float32
    np.testing.assert_array_equal(arrays["weights"], [expected_step, -expected_step])


def damage(checkpoints, vault, step):
    (path,) = checkpoints.folder(vault).glob(f"{step:08d}-*.npz")
    path.write_bytes(b"corrupt")
    return path


def test_save_and_reopen_with_staging_files(stores):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    assert checkpoints.latest() is None
    save(checkpoints, 1)
    for store in stores:
        folder = checkpoints.folder(store)
        assert len(list(folder.glob("00000001-*.npz"))) == 1
        (folder / "99999999-incomplete.npz.part").write_bytes(b"incomplete")

    reopened = Checkpoints(*stores, JOB, IDENTITY)
    assert_latest(reopened, 1)
    save(reopened, 2)
    assert_latest(reopened, 2)


@pytest.mark.parametrize("changed", [{"seed": 4}, {"data": "b" * 64}])
def test_wrong_identity_rejected(stores, changed):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    save(checkpoints, 1)

    with pytest.raises(REJECTED):
        Checkpoints(*stores, JOB, {**IDENTITY, **changed}).latest()

    assert_latest(checkpoints, 1)


def test_same_root_rejected(tmp_path, stores):
    with pytest.raises(REJECTED):
        Checkpoints(stores[0], Vault(tmp_path / "A"), JOB, IDENTITY)


def test_unsafe_job_rejected(stores):
    with pytest.raises(REJECTED):
        Checkpoints(*stores, "../fit-3", IDENTITY)


def test_object_arrays_rejected(stores):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    with pytest.raises(REJECTED):
        checkpoints.save(1, {}, {"weights": np.array([object()], dtype=object)})
    assert checkpoints.latest() is None


@pytest.mark.parametrize("rejected_step", [1, 2])
def test_step_must_increase(stores, rejected_step):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    save(checkpoints, 2)
    with pytest.raises(REJECTED):
        save(checkpoints, rejected_step)
    assert_latest(checkpoints, 2)


def test_single_corrupt_copy_recovers_latest_without_rewriting_it(stores):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    save(checkpoints, 1)
    save(checkpoints, 2)
    corrupt = damage(checkpoints, stores[0], 2)
    (mirror,) = checkpoints.folder(stores[1]).glob("00000002-*.npz")
    original = mirror.read_bytes()

    assert_latest(Checkpoints(*stores, JOB, IDENTITY), 2)
    assert corrupt.read_bytes() == b"corrupt"
    assert mirror.read_bytes() == original


def test_two_corrupt_latest_copies_fall_back_to_earlier_step(stores):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    save(checkpoints, 1)
    save(checkpoints, 2)
    for store in stores:
        damage(checkpoints, store, 2)

    assert_latest(Checkpoints(*stores, JOB, IDENTITY), 1)


def test_no_valid_copies_raises_instead_of_silently_starting_over(stores):
    checkpoints = Checkpoints(*stores, JOB, IDENTITY)
    save(checkpoints, 1)
    for store in stores:
        damage(checkpoints, store, 1)

    with pytest.raises(REJECTED):
        Checkpoints(*stores, JOB, IDENTITY).latest()
