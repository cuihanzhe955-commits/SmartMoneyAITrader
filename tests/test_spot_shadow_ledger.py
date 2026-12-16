"""Causal shadow scoring: no networking, state discovery, wallet or real orders."""

import pytest

from scripts import spot_shadow_ledger as ledger
from scripts import spot_shadow_score as audit
from scripts import spot_shadow_watch as watch


T = 1_780_000_000_000
SETTINGS = {"price_delay_ms": 2000, "max_entry_delay_ms": 20000, "entry_before": T + 600000, "capital": 400}
S = "BTCUSDT"


def proposed(**kwargs):
    return dict(
        dict(
            ready=T,
            symbol=S,
            slot=T // 60000,
            raw=0.008,
            calibrated=0.0,
            tcn=0.009,
            adaptive=0.01,
            fee=0.001,
            p_up=0.6,
            disagreement_bp=1,
            shock={"flags": []},
        ),
        **kwargs,
    )


def frame(after, bid=100.0, ask=100.01, fee=0.001, delay=50, age=0, **overrides):
    q = dict(bid=bid, ask=ask, ts=T + after - age, bid_qty=4.0, ask_qty=2.0, quote_volume=3e6)
    q.update(overrides)
    return dict(seen=T + after, requested=T + after - delay, fee=fee, books={S: q})


def run(rows, frames):
    return ledger.simulate(rows, frames, SETTINGS)["ledgers"]


def test_earliest_entry_is_after_predictions_not_a_reused_quote():
    first = frame(2001, ask=100.02)
    second = frame(4000, age=2200, ask=100.04)
    final = frame(6000, ask=100.05)
    out = run([proposed()], [first, second, final, frame(306001, bid=999, ask=1000), frame(307000, 101, 102)])
    trade = out["tcn"]["trades"][0]
    assert trade["entry"] == T + 6000
    assert trade["ask"] == 100.05
    assert trade["exit_at"] == T + 307000
    assert trade["bid"] == 101
    assert trade["pnl"][0] == pytest.approx(25 * (101 / 100.05 * ledger.fb.cost_factor(0.001, 0.0015) - 1))
    assert trade["pnl"][1] == pytest.approx(trade["qty"] * (101 * 0.999 * 0.997 - 100.05 * 1.001 * 1.003))
    assert trade["pnl"][0] == pytest.approx(trade["before_cost"] - trade["fees"] - trade["slippage"])
    assert out["tcn"]["base"]["net_usdt"] > out["tcn"]["stress"]["net_usdt"]
    assert out["tcn"]["base"]["cash"] == pytest.approx(400 + trade["pnl"][0])
    assert out["flat"]["completed"] == out["calibrated"]["completed"] == 0
    assert out["raw"]["completed"] == out["adaptive"]["completed"] == 1


def test_interim_drawdown_includes_roundtrip_costs_and_losses():
    tcn = run([proposed()], [frame(3000), frame(60000, 91, 92), frame(304000, 102, 103)])["tcn"]
    assert tcn["base"]["net_usdt"] > 0
    assert tcn["base"]["drawdown_pct"] > 100 * 0.09 * 25 / 400
    assert tcn["stress"]["drawdown_pct"] > tcn["base"]["drawdown_pct"]


@pytest.mark.parametrize(
    "early",
    [
        frame(20001),
        frame(5000, age=4999),
        frame(5000, fee=0.002),
        frame(5000, ask_qty=0.001),
        frame(5000, quote_volume=999),
        frame(5000, 100, 105),
    ],
)
def test_ineligible_book_or_changed_fee_no_entry(early):
    out = run([proposed()], [early, frame(330000)])
    assert all(not x["trades"] and not x["pending"] for x in out.values())


@pytest.mark.parametrize("closing", [frame(323001), frame(310000, bid_qty=0.001), frame(310000, fee=0.002)])
def test_unverified_exit_never_reported_as_profit_or_cash(closing):
    item = run([proposed()], [frame(3000), closing, frame(344000, 150, 151)])["tcn"]
    assert item["completed"] == 0 and item["unresolved"] == 1 and item["base"]["net_usdt"] is None
    assert item["stress"]["net_usdt"] is None and item["base"]["cash"] == pytest.approx(375)


def test_no_stacking_or_reusing_a_frame_to_exit_and_reenter():
    rows = [proposed(), proposed(ready=T + 60000, slot=2), proposed(ready=T + 300000, slot=3)]
    # Keep the re-entry above costs, so the in-flight check actually runs.
    item = run(rows, [frame(3100), frame(65000), frame(305000, 101, 101.01)])["tcn"]
    assert item["completed"] == 1 and item["unresolved"] == 0
    assert item["reasons"]["in_flight"] == 2


def test_cannot_reuse_signal_or_rewind_frame():
    with pytest.raises(ValueError, match="duplicate signal"):
        run([proposed(), proposed()], [])
    with pytest.raises(ValueError, match="frame clock"):
        run([proposed()], [frame(6000), frame(5000)])


def test_shock_and_uncertainty_are_vetoes_only():
    for flags, p_up, disagreement in [(["jump"], 0.7, 1), ([], 0.499, 1), ([], 0.9, 60)]:
        r = proposed(shock={"flags": flags}, p_up=p_up, disagreement_bp=disagreement)
        result = run([r], [frame(3000), frame(304000, 104, 105)])
        assert result["adaptive"]["completed"] == 0
        assert result["tcn"]["completed"] == 1
    assert ledger.decision(proposed(tcn=0.006), 0.006, "tcn") == "cost"


def test_hash_chain_rejects_edits_and_torn_tail(tmp_path):
    file = tmp_path / "trial.jsonl"
    with file.open("xb") as f:
        h = watch.seal(f, "", dict(type="lock", at=T))
        tail = watch.seal(f, h, dict(type="end", at=T + 1))
    assert audit.read_chain(file)[1] == tail
    original = file.read_bytes()
    file.write_bytes(original.replace(b"lock", b"mock"))
    with pytest.raises(ValueError, match="chain"):
        audit.read_chain(file)
    file.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="torn"):
        audit.read_chain(file)


def test_paired_source_must_be_the_same_original_prediction():
    k = (S, 5)
    src = dict(source_time=T, source_event=T - 1, trained=17, raw=0.001, sealed_at=T + 2300)
    booked = dict(
        source_time=T, source_event=T - 1, source_n=17, raw=0.001, seen=T + 1200, fee=0.001, calibrated=0.0005
    )
    assert audit.pair({k: src}, {k: booked})[k]["ready"] == T + 2300
    with pytest.raises(ValueError, match="different source"):
        audit.pair({k: src}, {k: dict(booked, raw=0.0011)})


def test_no_improvement_by_silent_abstention_or_overlapping_cross_sections():
    rows = [
        proposed(slot=k, seen=T + k * 60000, at=T + 306000 + k * 60000, actual=r)
        for k, r in [(0, 0.005), (0, 0.005), (1, -0.009), (5, 0.001), (6, 0.012)]
    ]
    stats = audit.metric(rows, "flat")
    assert stats["correct"] == 0 and stats["issued_direction"] == 0
    assert stats["conditional_hit"] is None
    assert stats["mae_bp"] == pytest.approx(64.0)
    assert [g["slot"] for g in audit.blocks(rows)] == [0, 6]
