import csv
import gzip
import json
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal

from scripts import project_polymarket_maker_archive as archive


def test_unavailable_stale_and_reordered_last_frames_fail_closed():
    latest = archive.Latest()
    latest.update(970, 985, {}, True)
    latest.update(960, 990, {}, True)
    assert latest.at(1000, 100) == (None, "reordered_latest")

    latest = archive.Latest()
    latest.update(900, 990, {}, True)
    assert latest.at(1000, 50) == (None, "stale_latest")
    assert latest.at(990, 100) == (None, "stale_latest")

    latest.update(990, 995, {}, True)
    assert latest.at(1000, 50)[0][:2] == (990, 995)
    latest.update(1001, 996, {}, False)
    assert latest.at(1000, 50) == (None, "invalid_latest_identity_or_clock")


def test_ladder_requires_two_sides_and_independent_top_agreement():
    payload = {"bids": [{"price": ".4", "size": "2"}, {"price": ".45", "size": "3"}],
               "asks": [{"price": ".55", "size": "4"}], "tick_size": ".01"}
    best = (970, 980, {"best_bid": "0.45", "best_ask": "0.55"})
    result, error = archive.validate_frame((975, 985, payload), best)
    assert error is None
    assert result["bids"] == [[.45, .4], [3., 2.]]
    assert result["receive_us"] == 985_000
    assert result["tick_size"] == .01

    best[2]["best_ask"] = ".56"
    assert archive.validate_frame((975, 985, payload), best) == (None, "independent_bbo_conflict")
    payload["asks"][0]["price"] = ".45"
    assert archive.validate_frame((975, 985, payload), best) == (None, "crossed_ladder")


def market_fixture():
    clock = datetime(2026, 11, 29, tzinfo=UTC)
    start = int(clock.timestamp())
    condition = "0x" + "a" * 64
    slug = f"btc-updown-5m-{start}"
    row = {
        "start_sec": start, "end_sec": start + 300, "slug": slug, "asset": "btc",
        "interval_sec": 300, "condition_id": condition, "token_ids": ["1", "2"],
        "outcome_prices": ["1", "0"], "resolved": True, "strike_value": "100",
        "raw": {
            "slug": slug, "conditionId": condition, "clobTokenIds": '["1","2"]',
            "outcomes": '["Up","Down"]', "outcomePrices": '["1","0"]',
            "feeSchedule": {"rate": .05, "exponent": 1, "takerOnly": True},
            "closedTime": "2026-11-29T00:05:04+00:00", "umaResolutionStatus": "resolved",
            "cryptoMarketConfig": {"twapLookbackSeconds": 60, "twapEnabled": True},
            "orderMinSize": 5,
        },
    }
    twap = {start * 1000: (start * 1000 + 22, 100),
            (start + 300) * 1000: ((start + 300) * 1000 + 5000, 100)}
    plan = {"expected_taker_fee": ".05", "shares_per_token": "20"}
    return row, twap, plan


def test_verified_settlement_uses_exact_twap_and_final_clock_past_close():
    row, twap, protocol = market_fixture()
    market, error = archive.verify_market(row, twap, set(), protocol)
    assert error is None
    assert market.winner == "Up"
    assert market.min_shares == Decimal(5)
    assert market.settle_ms == (row["start_sec"] + 300) * 1000 + 5000

    del twap[(row["start_sec"] + 300) * 1000]
    assert archive.verify_market(row, twap, set(), protocol) == (None, "missing_exact_twap_boundary")


def test_fee_and_order_minimum_are_taken_from_archive_metadata():
    row, twap, protocol = market_fixture()
    row["raw"]["orderMinSize"] = "21"
    assert archive.verify_market(row, twap, set(), protocol) == (
        None, "frozen_size_below_minimum_or_minimum_invalid"
    )
    del row["raw"]["orderMinSize"]
    assert archive.verify_market(row, twap, set(), protocol) == (
        None, "minimum_size_or_settlement_clock_unverified"
    )
    row["raw"]["feeSchedule"]["takerOnly"] = False
    assert archive.verify_market(row, twap, set(), protocol) == (None, "fee_unverified")


def test_twap_uses_earliest_receipt_of_identical_report_and_excludes_conflicts(tmp_path):
    path = tmp_path / "twap.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["feed_ts_ms", "recv_ms", "full_accuracy_value"])
        writer.writerows(((1000, 1033, 100), (1000, 1022, 100), (2000, 2022, 103), (2000, 2033, 104)))
    assert archive.read_twap(path, {1000, 2000}) == ({1000: (1022, 100)}, {2000})


def test_trade_identity_validates_nested_token_and_deduplicates_normalized_print():
    raw, twap, protocol = market_fixture()
    market, _ = archive.verify_market(raw, twap, set(), protocol)
    row = {
        "asset_id": "1", "event_ts_ms": 640, "recv_ms": 660, "event_type": "last_trade_price",
        "payload": {"asset_id": "1", "timestamp": "640", "event_type": "last_trade_price",
                    "market": market.condition, "price": "0.40", "size": "20.00", "side": "SELL"},
    }
    first, err = archive.distinct_sell(market, "Up", 640, 660, row)
    assert err is None
    row["recv_ms"] = 661
    row["payload"]["size"] = "2e1"
    echoed, err = archive.distinct_sell(market, "Up", 640, 661, row)
    assert err is None
    assert first["identity"] == echoed["identity"]
    row["payload"]["side"] = "BUY"
    assert archive.distinct_sell(market, "Up", 640, 661, row) == (None, "not_sell")
    row["payload"]["asset_id"] = "2"
    assert archive.distinct_sell(market, "Up", 640, 661, row) == (None, "invalid_trade_identity_or_clock")


def test_trade_union_excludes_boundaries_and_time_late_prints(tmp_path):
    raw, twap, protocol = market_fixture()
    market, _ = archive.verify_market(raw, twap, set(), protocol)
    anchor = market.start * 1000
    path = tmp_path / "trade.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for event, receive, asset in ((31_500, 31_501, "1"), (31_501, 31_502, "1"),
                                      (31_501, 31_503, "1"), (31_501, 31_504, "2"),
                                      (123_999, 124_000, "1")):
            payload = {
                "event_type": "last_trade_price", "market": market.condition, "asset_id": asset,
                "timestamp": str(anchor + event), "price": ".45", "size": "10", "side": "SELL",
            }
            row = {"slug": raw["slug"], "asset_id": asset, "event_type": "last_trade_price",
                   "event_ts_ms": anchor + event, "recv_ms": anchor + receive, "payload": payload}
            stream.write(json.dumps(row) + "\n")

    metrics = Counter()
    [first, second] = archive.collect_trades(path, {market.start: market}, 31_500, 124_000, metrics)[market.start]
    assert (first["side"], second["side"]) == ("Up", "Down")
    assert first["receive_ms"] == anchor + 31_502
    assert first["identity"] != second["identity"]
    assert metrics["duplicate_sell_print"] == 1
    assert metrics["trade_source_outside_union"] == 1
