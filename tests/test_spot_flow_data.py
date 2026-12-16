import numpy as np
import pytest

from scripts import spot_flow_archives as archives
from scripts import spot_flow_data as data


@pytest.mark.parametrize(
    ("offset", "target_available"),
    [(-1441, True), (-1440, False), (0, False), (241, False), (242, True)],
)
def test_grid_gap_mask_includes_both_ends(offset, target_available):
    month = "2024-09"
    target = 1919
    # Leave at least one unaffected comparison block after the gap.
    bars = np.ones((4800, 8))
    bars[target + offset, -1] = np.nan
    valid_hours = {"valid": np.ones(80, dtype=bool)}
    rows, stamps, _, stats = data.grid(
        bars, month, data.rd.start(month), valid_hours, training=False
    )
    assert (target in rows) is target_available
    np.testing.assert_array_equal(
        stamps, data.rd.start(month) + (rows + 1) * data.MINUTE
    )
    assert stats["grid"] - stats["available"] == stats["minute_gap"] > 0
    assert stats["context_gap"] == 0


def test_grid_rejects_no_complete_window():
    month = "2024-09"
    bars = np.ones((3000, 8))
    bars[1919, -1] = np.nan
    with pytest.raises(ValueError, match="empty grid"):
        data.grid(bars, month, data.rd.start(month), {"valid": np.ones(50, dtype=bool)}, training=False)


def test_august_floor_and_lag_use_decision_close():
    month = "2024-08"
    start = data.rd.start(month)
    bars = np.ones((14 * 1440, 8))
    hours = {"valid": np.ones(14 * 24, dtype=bool)}
    floor = 13 * 1440
    evaluation, stamps, slots, stats = data.grid(
        bars, month, start, hours, training=False
    )
    assert evaluation[0] == floor - 1
    assert stamps[0] == stats["first"] == start + floor * data.MINUTE
    assert slots[0] == floor // 60 - 2

    training, stamps, slots, _ = data.grid(bars, month, start, hours, training=True)
    assert training[0] == floor
    first_hour = training < floor + 60
    np.testing.assert_array_equal(training[first_hour][:4] + 1 - floor, [1, 6, 11, 16])
    np.testing.assert_array_equal(slots[first_hour][:4] - floor // 60, [-2, -2, -2, -1])
    age = stamps - (start + (slots + 1) * data.HOUR)
    assert np.all((age >= 15 * data.MINUTE) & (age < 75 * data.MINUTE))


@pytest.mark.parametrize(
    "problem", [None, "extra column", "missing event", "off-grid", "wrong interval"]
)
def test_funding_requires_monthly_eight_hour_events(monkeypatch, problem):
    month = "2024-02"
    url = archives.funding("BTCUSDT", month)
    inventory = {url: {"synthetic": True}}
    timestamps = data.rd.start(month) + np.arange(29 * 3) * 8 * data.HOUR
    rows = np.column_stack(
        (
            timestamps,
            np.full(len(timestamps), 8),
            np.linspace(-0.001, 0.001, len(timestamps)),
        )
    )
    if problem == "extra column":
        rows = np.column_stack((rows, np.zeros(len(rows))))
    elif problem == "missing event":
        rows = np.delete(rows, 12, axis=0)
    elif problem == "off-grid":
        rows[12, 0] += data.MINUTE
    elif problem == "wrong interval":
        rows[12, 1] = 4

    def synthetic_payload(source, supplied_inventory, is_rate):
        assert source == url and supplied_inventory is inventory and is_rate
        return rows

    monkeypatch.setattr(data, "payload", synthetic_payload)
    if problem is None:
        np.testing.assert_array_equal(
            data.rate(inventory, "BTCUSDT", month), rows[:, [0, 2]]
        )
    else:
        with pytest.raises(ValueError, match="incomplete or off-grid funding"):
            data.rate(inventory, "BTCUSDT", month)


def test_archive_whitelist_from_synthetic_protocol(monkeypatch):
    plan = {
        "fit": ["2024-01"],
        "calibration": ["2024-02"],
        "secondary": ["2024-03"],
        "primary": ["2024-08"],
        "assets": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    }
    base = "https://data.binance.vision/data/"
    expected = [
        f"{base}futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"
        for m in ("2024-01", "2024-02", "2024-03", "2024-08")
        for s in ("BTCUSDT", "ETHUSDT")
    ] + [f"{base}spot/monthly/klines/{s}/1m/{s}-1m-2024-08.zip" for s in plan["assets"]]
    assert archives.sources(plan) == expected

    def forged_inventory(path):
        assert path == archives.ROOT / "datasets/archives.json"
        forged = expected[:-1] + [expected[-1].replace("2024-08", "2024-03")]
        return {"protocol": archives.LOCK, "files": [{"url": url} for url in forged]}

    monkeypatch.setattr(archives, "read", forged_inventory)
    with pytest.raises(ValueError, match="source mismatch"):
        archives.inventory(plan)
