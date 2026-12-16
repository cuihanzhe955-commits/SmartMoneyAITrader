"""Check offline dispatch and the expected snapshot cadence without opening a real vault."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import spot_patch_audit as audit
from scripts import spot_patch_resume as resume
from scripts import spot_patch_run as runner
from scripts import spot_patch_verify as verify


@pytest.mark.parametrize("mode", ["train", "verify", "inputs", "eval", "audit", "resume"])
def test_launch_is_offline_before_model_import(mode):
    cmd = runner.command("python", mode)
    assert cmd[0] == "python" and "-s" in cmd and "-B" in cmd
    code = cmd[-1]
    assert (
        code.index("_worker(False)")
        < code.index("sys.addaudithook(_offline)")
        < code.index("runpy.run_module(")
    )
    assert f"scripts.spot_patch_{mode}" in code


@pytest.mark.parametrize("bad", ["archives", "live", "eval;train", "train'"])
def test_no_arbitrary_or_online_entry(bad):
    with pytest.raises(ValueError):
        runner.command("python", bad)


@pytest.mark.parametrize("pre,expected", [(True, [80, 160, 207, 287, 367, 414]), (False, [51, 102])])
def test_checkpoint_intervals(pre, expected):
    p = {"batch": 512, "pre_epochs": 2, "fine_epochs": 2, "save_every": 80}
    info = {"hourly": 105728, "supervised": 26072}
    assert verify.expected_steps(p, info, pre) == expected


def test_missing_replica_identity_fails_verification(tmp_path):
    stores = []
    for name in ("primary", "replica"):
        vault = tmp_path / name
        folder = vault / "checkpoints" / "patch24-1"
        folder.mkdir(parents=True)
        (folder / "identity.json").write_bytes(name.encode())
        stores.append(SimpleNamespace(root=vault))
    digest = verify.store.sha(b"primary")
    with pytest.raises(ValueError, match="unexpected run"):
        verify.snapshots(stores, {"job": "patch24-1", "identity": digest}, [1], {})


def test_week_exclusion_uses_shared_calendar_blocks():
    out = audit.week_stats(
        {
            "timestamp": np.repeat(np.arange(3) * 604800000 + 1704067200000, 2),
            "eligible": np.ones(6, dtype=bool),
            "scratch_raw": np.full(6, 2.0),
            "ssl_raw": np.array([0.0, 0.0, 2.0, 2.0, 4.0, 4.0]),
            "truth": np.zeros(6),
        }
    )
    assert out == {"weeks": 3, "beneficial_weeks": 1, "difference_bp": 0.0, "lower": -1.0, "upper": 1.0}


def test_paired_attribution_preserves_net_cost_and_opportunity_set():
    v = {
        "old_flag": np.ones(4, dtype=bool),
        "scratch_flag": np.array([True, True, False, False]),
        "ssl_flag": np.array([True, False, True, False]),
        "truth": np.array([80.0, 20.0, 25.0, 30.0]),
    }
    groups = audit.paired(v)
    assert groups["both"]["wins"] == 1
    assert groups["vetoed"]["count"] == 2 and groups["vetoed"]["net"] < 0
    assert groups["vetoed"]["net"] == pytest.approx(groups["direct_only"]["net"] + groups["neither"]["net"])
    v["old_flag"][2] = False
    with pytest.raises(ValueError, match="unexpected expansion"):
        audit.paired(v)


def test_recovery_checks_optimizer_and_rng_even_if_weights_match():
    params = {"model.a": np.ones(2), "opt.0.step": np.array(1), "rng.cuda": np.array([17], dtype=np.uint8)}
    original = (1, {"epoch": 1}, params)
    assert resume.same_state(original, original) == 3
    for name in params:
        copy = {k: x.copy() for k, x in params.items()}
        copy[name] += 1
        with pytest.raises(ValueError, match="resumption divergence"):
            resume.same_state((1, {"epoch": 1}, copy), original)
    with pytest.raises(ValueError, match="recovery cursor"):
        resume.same_state((2, {"epoch": 1}, params), original)
