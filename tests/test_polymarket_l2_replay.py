import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from scripts import research_polymarket_l2_replay as replay


OPEN = datetime(2026, 8, 23, 9, 5, tzinfo=timezone.utc)
CLOSE = OPEN + timedelta(minutes=5)
DECISION = OPEN - timedelta(seconds=45)
SLUG = f"btc-updown-5m-{int(OPEN.timestamp())}"


def snapshot(side, delta_ms=0, **overrides):
    return {
        "market_slug": SLUG,
        "outcome": side,
        "token_id": {"Up": "101", "Down": "102"}[side],
        "is_winning_outcome": side == "Down",
        "market_end_at": CLOSE.isoformat(),
        "captured_at": (DECISION + timedelta(milliseconds=delta_ms)).isoformat(),
        "bid_prices": [0.39],
        "bid_sizes": [9],
        "ask_prices": [0.45],
        "ask_sizes": [10],
        "crossed": False,
        **overrides,
    }


def source(*rows):
    return [json.dumps(row) for row in rows]


def market(*rows):
    markets, count = replay.load_markets(source(*rows))
    assert count == len(rows)
    return markets[0]


def settings(**overrides):
    return replay.Settings(**{
        "shares": Decimal("5"),
        "price_cap": Decimal("0.50"),
        "fee_coefficient": Decimal("0.05"),
        **overrides,
    })


def test_books_are_selected_at_each_arrival_without_lookahead():
    sample = market(
        snapshot("Down", 1001, ask_prices=[0.40]),
        snapshot("Up", 1, ask_prices=[0.40]),
        snapshot("Down", -1001, ask_prices=[0.50]),
        snapshot("Down", 1000, ask_prices=[0.48]),
        snapshot("Up", -2000, ask_prices=[0.49]),
    )

    result = replay.replay_market(sample, settings(down_latency_ms=1000))
    up, down = result["legs"]
    assert up["snapshot"] == DECISION - timedelta(seconds=2)
    assert up["quote_age_ms"] == 2000
    assert up["gross"] == Decimal("2.45")
    assert down["snapshot"] == down["arrival"] == DECISION + timedelta(seconds=1)
    assert down["quote_age_ms"] == 0
    assert down["gross"] == Decimal("2.40")
    assert [event["net_up_shares"] for event in result["cash_events"]] == [5, 0]
    assert result["peak_unpaired_shares"] == 5
    assert result["terminal_net_up_shares"] == 0


@pytest.mark.parametrize(("frames", "expected_reason"), [
    ([snapshot("Up", 1)], "no_prior_snapshot"),
    ([snapshot("Up", -2001)], "stale_snapshot"),
    ([snapshot("Up", -1), snapshot("Up", crossed=True)], "crossed_snapshot"),
    ([snapshot("Up", -1), snapshot("Up", bid_prices=[0.46])], "crossed_snapshot"),
    ([snapshot("Up", -1), snapshot("Up", ask_prices=[], ask_sizes=[])], "empty_asks"),
])
def test_unavailable_current_frame_does_not_fall_back(frames, expected_reason):
    sample = market(*frames, snapshot("Down"))
    result = replay.replay_market(sample, settings())
    up, down = result["legs"]

    assert up["reason"] == expected_reason
    assert up["status"] == "no_fill"
    assert up["filled_shares"] == 0
    assert up["levels"] == []
    assert down["status"] == "full"
    assert result["terminal_net_up_shares"] == -5
    assert result["matched_payout"] == 0
    assert result["unpaired_payout"] == result["settlement_credit"] == 5


def test_arrival_at_close_is_rejected_even_with_fresh_liquidity():
    just_before_close = int((CLOSE - DECISION).total_seconds() * 1000) - 1
    sample = market(snapshot("Up", just_before_close), snapshot("Down"))
    result = replay.replay_market(sample, settings(up_latency_ms=just_before_close + 1))
    up, _ = result["legs"]

    assert up["arrival"] == CLOSE
    assert up["snapshot"] is None
    assert up["reason"] == "closed"
    assert up["cash_change"] == 0


def test_level_walk_fees_partial_fill_and_final_ledger_reconcile():
    sample = market(
        snapshot("Up", ask_prices=[0.40, 0.50, 0.51], ask_sizes=[2, 2, 99]),
        snapshot("Down"),
    )
    result = replay.replay_market(sample, settings())
    up, down = result["legs"]

    assert (up["status"], up["reason"]) == ("partial", "price_cap")
    assert [level["price"] for level in up["levels"]] == [Decimal("0.40"), Decimal("0.50")]
    assert [level["filled_shares"] for level in up["levels"]] == [2, 2]
    assert [level["fee"] for level in up["levels"]] == [Decimal("0.024"), Decimal("0.025")]
    assert (up["filled_shares"], up["unfilled_shares"]) == (4, 1)
    assert up["gross"] == Decimal("1.80")
    assert up["fee"] == Decimal("0.049")
    assert up["book_walk_cost"] == Decimal("0.20")
    assert down["status"] == "full"
    assert down["fee"] == Decimal("0.061875")
    assert result["cash_events"][0]["cash_delta_to_date"] == Decimal("-4.160875")
    assert len(result["cash_events"]) == 1
    assert result["cash_events"][0]["shares"] == {"Up": 4, "Down": 5}
    assert result["peak_unpaired_shares"] == 1
    assert result["terminal_net_up_shares"] == -1
    assert result["settlement_label"] == "Down"
    assert result["matched_payout"] == 4
    assert result["unpaired_payout"] == 1
    assert result["settlement_credit"] == 5
    assert result["net"] == Decimal("0.839125")

    zero_fee = replay.replay_market(sample, settings(fee_coefficient=Decimal("0")))
    assert zero_fee["fee"] == 0
    assert zero_fee["net"] - result["net"] == result["fee"]


def test_summary_counts_single_leg_separately_from_unequal_partial_fills():
    sample = market(
        snapshot("Up", ask_sizes=[2]),
        snapshot("Down", 1),
    )
    single = replay.summarize([sample], 2, settings())
    both = replay.summarize([sample], 2, settings(down_latency_ms=1))

    assert single["single_leg_markets"] == 1
    assert single["totals"]["settlement_credit"] == 0
    assert both["single_leg_markets"] == 0
    assert both["terminal_unpaired_markets"] == 1
    assert both["leg_statuses"] == {"partial": 1, "full": 1}
    assert both["leg_reasons"]["remaining_depth_exhausted"] == 1
    assert both["totals"]["settlement_credit"] == 5
    assert both["totals"]["net"] == (
        both["totals"]["settlement_credit"] - both["totals"]["gross"] - both["totals"]["fee"]
    )


def test_outcome_labels_affect_settlement_but_do_not_affect_fills():
    up = snapshot("Up", ask_sizes=[2])
    down = snapshot("Down")
    down_wins = replay.replay_market(market(up, down), settings())
    up_wins = replay.replay_market(
        market(up | {"is_winning_outcome": True}, down | {"is_winning_outcome": False}), settings(),
    )

    assert up_wins["legs"] == down_wins["legs"]
    assert up_wins["cash_events"] == down_wins["cash_events"]
    assert up_wins["settlement_credit"] == 2
    assert down_wins["settlement_credit"] == 5
    assert down_wins["net"] - up_wins["net"] == 3


@pytest.mark.parametrize(("prices", "sizes", "rejection"), [
    ([0.40, 0.50], [2, 2], "remaining_depth_exhausted"),
    ([0.40, 0.50, 0.51], [2, 2, 99], "price_cap"),
])
def test_fok_kills_only_the_leg_without_full_size(prices, sizes, rejection):
    sample = market(snapshot("Up", ask_prices=prices, ask_sizes=sizes), snapshot("Down", 500))
    baseline = replay.replay_market(sample, settings(down_latency_ms=500))
    result = replay.replay_market(sample, settings(down_latency_ms=500, fill_mode="fok"))
    up, down = result["legs"]

    assert baseline["legs"][0]["filled_shares"] == 4
    assert baseline["legs"][0]["reason"] == rejection
    assert up["status"] == "no_fill"
    assert up["reason"] == "fok_requires_full_size"
    assert up["depth_limit_reason"] == rejection
    assert up["fillable_shares_before_kill"] == 4
    assert (up["filled_shares"], up["unfilled_shares"], up["levels"]) == (0, 5, [])
    assert up["gross"] == up["fee"] == up["cash_change"] == up["book_walk_cost"] == 0
    assert down == baseline["legs"][1]
    assert down["status"] == "full"
    assert [event["outcomes"] for event in result["cash_events"]] == [["Down"]]
    assert result["peak_unpaired_shares"] == 5
    assert result["terminal_net_up_shares"] == -5
    assert result["matched_payout"] == 0
    assert result["unpaired_payout"] == result["settlement_credit"] == 5
    assert result["fee"] == Decimal("0.061875")
    assert result["net"] == Decimal("2.688125")


def test_fok_matches_fak_when_full_size_is_available_at_or_below_limit():
    sample = market(
        snapshot("Up", ask_prices=[0.40, 0.50, 0.51], ask_sizes=[2, 3, 99]),
        snapshot("Down"),
    )
    baseline = replay.replay_market(sample, settings())
    result = replay.replay_market(sample, settings(fill_mode="fok"))

    assert result == baseline
    assert result["legs"][0]["status"] == "full"
    assert [level["price"] for level in result["legs"][0]["levels"]] == [Decimal("0.40"), Decimal("0.50")]
    assert result["legs"][0]["fee"] == Decimal("0.0615")
    assert result["net"] == Decimal("0.326625")


def test_unsupported_fill_mode_is_rejected():
    with pytest.raises(ValueError, match="Unsupported fill mode"):
        settings(fill_mode="other")


@pytest.mark.parametrize(("rows", "diagnosis"), [
    ([snapshot("Up", ask_sizes=[])], "Invalid price and size arrays"),
    ([snapshot("Up", bid_prices=[0.38, 0.39], bid_sizes=[1, 1])], "Unsorted"),
    ([snapshot("Up", captured_at="2026-08-23T09:04:15")], "time zone"),
    ([snapshot("Up"), snapshot("Down", 1, token_id="101")], "distinct tokens"),
    ([snapshot("Up"), snapshot("Down", 1, is_winning_outcome=False)], "one winning label"),
    ([snapshot("Up"), snapshot("Up", 1, token_id="102"), snapshot("Down")], "Conflicting token"),
    ([snapshot("Up"), snapshot("Up"), snapshot("Down")], "Duplicate token snapshot"),
    ([snapshot("Up")], "Missing token stream"),
])
def test_invalid_input_is_rejected_instead_of_silently_remapped(rows, diagnosis):
    with pytest.raises(ValueError, match=diagnosis):
        replay.load_markets(source(*rows))


def test_cli_checks_digest_and_preserves_existing_report(tmp_path, monkeypatch, capsys):
    input_path = tmp_path / "input.jsonl"
    content = ("\n".join(source(snapshot("Up"), snapshot("Down"))) + "\n").encode()
    input_path.write_bytes(content)
    output_path = tmp_path / "report.json"
    digest = hashlib.sha256(content).hexdigest()

    def run(expected):
        monkeypatch.setattr(sys, "argv", [
            "research_polymarket_l2_replay.py", str(input_path), "--output", str(output_path),
            "--sha256", expected, "--shares", "5", "--price-cap", "0.5", "--fee-coefficient", "0.05",
        ])
        replay.main()

    with pytest.raises(SystemExit) as mismatch:
        run("0" * 64)
    assert mismatch.value.code == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not output_path.exists()

    run(digest)
    report = output_path.read_bytes()
    payload = json.loads(report)
    assert payload["input_sha256"] == digest
    assert payload["totals"]["net"] == "0.376250"
    with pytest.raises(SystemExit) as occupied:
        run(digest)
    assert occupied.value.code == 2
    assert output_path.read_bytes() == report
