"""Exercise the GPU pilot and its comparison with synthetic inputs only."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import spot_shadow_gpu_compare as comparison
from scripts import spot_shadow_gpu_pilot as pilot
from scripts.spot_shadow_gpu_data import panel


ASSETS = ("SOLUSDT", "ETHUSDT", "BTCUSDT")
SYMBOL = ASSETS[0]
SLOT = 72
T = 1_780_000_000_000
KEY = (SYMBOL, SLOT)
SETTINGS = dict(
    price_delay_ms=2_000,
    max_entry_delay_ms=20_000,
    entry_before=T + 90_000,
    capital=400,
)


@pytest.fixture
def bars():
    minutes = np.arange(85)[:, None]
    return np.array([25.0, 250.0, 2_500.0]) * np.exp(
        np.sin(minutes * [0.13, 0.25, 0.17]) * [0.004, 0.002, 0.003]
        + minutes * [-0.0001, 0.0002, 0.0003]
    )


def quote_index(bars):
    return {
        (asset, slot): dict(mid=price, time=T + slot * 60_000)
        for slot, row in enumerate(bars)
        for asset, price in zip(ASSETS, row, strict=True)
    }


@pytest.mark.parametrize("slot", [61, SLOT, 78])
def test_online_features_agree_with_offline_panel(bars, slot):
    offline = panel(bars, ASSETS)
    indices = np.flatnonzero(offline["minute"] == slot)
    index = quote_index(bars)

    for asset, row in zip(ASSETS, indices, strict=True):
        history = pilot.sequences(index, asset, slot)
        assert [len(series) for series in history] == [62, 61, 61]
        features, scale = pilot.last_input(*history)
        assert features.shape == (64,) and features.dtype == np.float32
        np.testing.assert_allclose(features, offline["x"][row], rtol=1e-6, atol=1e-7)
        assert scale == pytest.approx(offline["scale"][row], rel=1e-10)


def test_current_peer_and_future_quotes_cannot_change_online_prediction_inputs(bars):
    changed = bars.copy()
    changed[SLOT, 1:] *= [0.91, 1.03]
    changed[SLOT + 1 :] *= [1.10, 0.96, 1.04]

    before, before_scale = pilot.last_input(
        *pilot.sequences(quote_index(bars), SYMBOL, SLOT)
    )
    after, after_scale = pilot.last_input(
        *pilot.sequences(quote_index(changed), SYMBOL, SLOT)
    )
    np.testing.assert_array_equal(after, before)
    assert after_scale == before_scale

    offline_before = panel(bars, ASSETS)
    offline_after = panel(changed, ASSETS)
    row = np.flatnonzero(offline_before["minute"] == SLOT)[0]
    np.testing.assert_array_equal(offline_after["x"][row], offline_before["x"][row])
    assert offline_after["target"][row] != offline_before["target"][row]


@pytest.mark.parametrize("asset, slot", [(SYMBOL, SLOT - 61), ("ETHUSDT", SLOT - 1)])
def test_forecast_explicitly_skips_missing_history(bars, asset, slot):
    index = quote_index(bars)
    del index[asset, slot]
    index[KEY].update(trained=12, predicted=0.02)

    assert pilot.sequences(index, *KEY) is None
    assert pilot.forecast(index, [KEY], None, 1.0) == [
        dict(symbol=SYMBOL, slot=SLOT, source_time=index[KEY]["time"], skipped=True)
    ]


@pytest.mark.parametrize("shift", [-60_000, 50_000])
def test_lookback_rejects_duplicate_timestamps_or_large_gaps(bars, shift):
    index = quote_index(bars)
    index[SYMBOL, SLOT - 1]["time"] += shift
    assert pilot.sequences(index, *KEY) is None


def test_lookback_rejects_a_peer_at_the_own_observation_time(bars):
    index = quote_index(bars)
    for slot in range(SLOT - 61, SLOT):
        index["BTCUSDT", slot]["time"] += 60_000
    assert pilot.sequences(index, *KEY) is None


@pytest.mark.parametrize("price", [0.0, -0.1, np.nan, np.inf])
def test_online_input_rejects_invalid_peer_price(bars, price):
    index = quote_index(bars)
    index["BTCUSDT", SLOT - 1]["mid"] = price
    with pytest.raises(ValueError, match="incomplete context"):
        pilot.last_input(*pilot.sequences(index, *KEY))


@pytest.fixture
def pairing():
    common = dict(source_time=T, trained=12, raw=0.01)
    reference = dict(
        common,
        symbol=SYMBOL,
        slot=SLOT,
        source_event=T - 10,
        sealed_at=T + 500,
        tcn=0.02,
        adaptive=0.0,
    )
    second = dict(common, event=T - 10, sealed_at=T + 1_500, estimate=0.03)
    issued = dict(
        source_time=T,
        source_event=T - 10,
        source_n=12,
        raw=0.01,
        calibrated=0.0,
        seen=T + 1_000,
        fee=0.001,
    )
    return {KEY: reference}, {KEY: second}, {KEY: issued}


@pytest.mark.parametrize("latest", [0, 1, 2])
def test_pairing_waits_for_all_three_publications(pairing, latest):
    reference, second, issued = pairing
    field = "seen" if latest == 2 else "sealed_at"
    pairing[latest][KEY][field] = T + 6_000
    row = comparison.paired_records(reference, second, issued)[KEY]
    assert row["ready"] == T + 6_000
    assert (row["raw"], row["tcn"], row["second"]) == (0.01, 0.02, 0.03)


@pytest.mark.parametrize("field", ["source_time", "event", "trained", "raw"])
def test_pairing_rejects_each_source_mismatch(pairing, field):
    reference, second, issued = pairing
    second[KEY][field] += 1
    with pytest.raises(ValueError, match="different underlying input"):
        comparison.paired_records(reference, second, issued)


def frame(after, bid, ask):
    book = dict(
        bid=bid, ask=ask, ts=T + after, bid_qty=4.0, ask_qty=2.0, quote_volume=3e6
    )
    return dict(
        seen=T + after, requested=T + after - 50, fee=0.001, books={SYMBOL: book}
    )


def test_all_models_use_the_same_delayed_quote_costs_and_notional(pairing):
    row = comparison.paired_records(*pairing)[KEY]
    frames = [
        frame(3_000, 99.0, 99.01),
        frame(4_000, 100.0, 100.01),
        frame(305_000, 101.0, 101.01),
    ]
    result = comparison.compare([row], frames, SETTINGS)
    assert result["coverage"] == {"quoted": 1, "incomplete": 0}
    ledgers = result["ledgers"]
    baseline = ledgers["raw"]
    trade = baseline["trades"][0]
    assert trade["entry"] == T + 4_000 and trade["exit_at"] == T + 305_000
    assert trade["paid"][0] == pytest.approx(25.0)
    assert trade["pnl"][0] == pytest.approx(
        trade["before_cost"] - trade["fees"] - trade["slippage"]
    )
    assert baseline["stress"]["net_usdt"] < baseline["base"]["net_usdt"]
    for model in ("tcn", "second"):
        item = ledgers[model]
        assert item["completed"] == 1 and item["unresolved"] == 0
        assert item["trades"] == [dict(trade, forecast=row[model])]
        assert item["base"] == baseline["base"] and item["stress"] == baseline["stress"]


@pytest.fixture
def score_inputs(monkeypatch, pairing):
    reference, second, issued = pairing
    capture = {"begin": T}
    plan = dict(SETTINGS, source_capture=capture, pretrain_assets=ASSETS)
    spec = dict(sample_from=T, before=T + 60_000)
    study = SimpleNamespace(outcomes=[])
    metadata = dict(last=T + 60_000, complete=True, sha256="fake-capture")
    monkeypatch.setattr(comparison.pilot, "spec", lambda: (spec, plan))
    monkeypatch.setattr(
        comparison, "replay", lambda *_: (second, {}, {"complete": False})
    )
    monkeypatch.setattr(comparison, "fixed_reference", lambda *_: reference)
    monkeypatch.setattr(comparison.ds, "ROOT", Path("synthetic") / "shadow")
    path = Path("synthetic") / "spot-demo-feedback-v1" / str(T) / "frames.jsonl"

    def open_capture(actual, mode):
        assert actual == path and mode == "rb"
        return BytesIO(comparison.ds.encode({"spec": capture}) + b"\n")

    monkeypatch.setattr(Path, "open", open_capture)
    monkeypatch.setattr(
        comparison.demo, "audit", lambda *_, **__: (study, issued, metadata)
    )
    monkeypatch.setattr(comparison.sc, "frames", lambda _: iter(()))
    return study, issued


@pytest.mark.parametrize("has_pair", [False, True])
def test_score_with_no_permitted_labels_leaves_metrics_undefined(
    score_inputs, has_pair
):
    study, issued = score_inputs
    if not has_pair:
        issued.clear()
    study.outcomes.append(dict(symbol="BTCUSDT", slot=SLOT, actual=0.09))

    report = comparison.score(partial=True)
    assert (
        report["paired"] == int(has_pair)
        and report["n"] == report["nonoverlapping"] == 0
    )
    assert report["up"] == report["down"] == 0
    assert report["score"]["flat"] == {"n": 0}
    for name in ("raw", "tcn", "second"):
        assert report["score"][name] == {"n": 0, "balanced": None}
        ledger = report["prices"]["ledgers"][name]
        assert ledger["completed"] == 0
        assert ledger["base"]["net_usdt"] == ledger["stress"]["net_usdt"] == 0
    assert report["authority"] == "never" and report["eligibility"] == "DO_NOT_PROMOTE"


def test_score_rejects_outcome_at_common_ready_timestamp(score_inputs, pairing):
    study, _ = score_inputs
    ready = pairing[1][KEY]["sealed_at"]
    study.outcomes.append(dict(symbol=SYMBOL, slot=SLOT, exit_ts=ready, at=ready + 1))
    with pytest.raises(ValueError, match="unsealed outcome"):
        comparison.score(partial=True)
