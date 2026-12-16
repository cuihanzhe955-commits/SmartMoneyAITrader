import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (
    spot_shadow_data as ds,
    spot_shadow_gpu_report as report,
    spot_shadow_repeat as verify,
)


def two_runs(tmp_path):
    source = tmp_path / "first"
    retry = tmp_path / "repeat"
    items = []
    for folder in (source, retry):
        folder.mkdir()
        for i in range(6):
            f = folder / f"gpu-{i}.npz"
            np.savez(f, weights=np.array([i + 1.0]))
            if folder == source:
                items.append(
                    dict(
                        file=f.name,
                        seed=i,
                        sha256=ds.digest(f),
                        curve=[0.01],
                        parameters=1,
                        parity_gap=1e-7,
                    )
                )
    original = dict(
        protocol="fixture",
        gpu="simulated",
        members=items,
        started=1,
        finished=4,
        train_windows=100,
    )
    digest = ds.save(source / "model.json", original)
    ds.save(retry / "model.json", dict(original, started=8, finished=11))
    return source, retry, digest


def test_checks_bytes_curves_and_distinct_runs(tmp_path):
    source, retry, digest = two_runs(tmp_path)
    result = verify.confirm_models(source, retry, digest, horizon=True)
    assert len(result["same_weights"]) == 6 and result["original"] != result["repeat"]
    assert result["elapsed_ms"] == 3
    with pytest.raises(ValueError):
        verify.confirm_models(source, source, digest, horizon=True)
    row = json.loads((retry / "model.json").read_bytes())
    assert report.members(retry, row, 6) == dict(
        n=6, windows=100, parameters=6, max_error=1e-7
    )


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "different", "curve", "gpu", "paths", "new"]
)
def test_replication_refuses_missing_or_different_results(defect, tmp_path):
    source, retry, digest = two_runs(tmp_path)
    path = retry / "model.json"
    row = json.loads(path.read_bytes())
    if defect == "missing":
        row["members"].pop()
    if defect == "duplicate":
        row["members"][0] = row["members"][1]
    if defect == "different":
        (retry / "gpu-1.npz").write_bytes(b"test")
    if defect == "curve":
        row["members"][1]["curve"] = [0.0100001]
    if defect == "gpu":
        row["gpu"] = "unknown"
    if defect == "paths":
        row["members"][3]["file"] = "../gpu-3.npz"
    if defect == "new":
        row["other"] = "fake"
    path.write_bytes(ds.encode(row))
    with pytest.raises(ValueError):
        verify.confirm_models(source, retry, digest, horizon=True)
    if defect in ("paths", "missing", "duplicate", "different"):
        with pytest.raises(ValueError):
            report.members(retry, row, 6)


def test_predictions_must_agree_in_dtype_values_and_count(tmp_path):
    p = tmp_path / "series.npz"
    original = {"x": np.arange(3, dtype=np.int32)}
    np.savez(p, **original)
    verify.same_arrays(p, original)
    for modified in [
        {"x": np.arange(3, dtype=np.int64)},
        {"x": original["x"] + 1},
        {},
        dict(original, z=np.ones(1)),
    ]:
        with pytest.raises(ValueError):
            verify.same_arrays(p, modified)


@pytest.mark.parametrize(
    "name",
    ["../four", "ensemble", "six", ".", Path("..").as_posix() + "/trial", "a" * 24],
)
def test_rerun_cannot_use_own_forecasts(name):
    with pytest.raises(ValueError, match="separate rerun"):
        verify.audit(name)


def test_display_only_payoff_counts_wins_after_expenses():
    rows = [
        dict(net=0, stress_net=-1),
        dict(net=1, stress_net=0),
        dict(net=-5, stress_net=-6),
    ]
    assert report.payoff(rows, "net") == dict(
        wins=1, losses=1, average_win=1, average_loss=-5
    )
    assert report.payoff(rows, "stress_net") == dict(
        wins=0, losses=2, average_win=None, average_loss=-3.5
    )
    with pytest.raises(ValueError):
        report.payoff(rows, "gross")
    with pytest.raises(ValueError):
        report.payoff([], "net")
