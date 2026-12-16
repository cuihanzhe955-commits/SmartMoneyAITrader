from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import json

import pytest

from scripts import project_polymarket_native_depth as native
from scripts import research_polymarket_l2_replay as replay


def manifests(start=1788279300):
    opened = native.as_time(start * 1_000_000)
    closed = opened + timedelta(minutes=5)
    slug = f"btc-updown-5m-{start}"
    gamma = [{
        "slug": slug, "start_utc": opened.isoformat(), "http_status": 200,
        "metadata": {"slug": slug, "closed": True, "conditionId": "c", "endDate": closed.isoformat(),
                     "outcomes": '["Up","Down"]', "clobTokenIds": '["U","D"]', "outcomePrices": '["1","0"]'},
    }]
    resolution = {"matches": [{"slug": slug, "direction": "Up", "winner_token_matches": True,
                               "condition_matches": True, "collector_delay_after_end_ms": 112342}]}
    return gamma, resolution


@pytest.fixture
def spec():
    return next(iter(native.load_specs(*manifests()).values()))


def message(event_type, **fields):
    return {"event_type": event_type} | fields


def book():
    return message("book", bids=[{"price": Decimal(".47"), "size": 10}],
                   asks=[{"price": Decimal(".53"), "size": 30},
                         {"price": Decimal(".51"), "size": 20}])


def change(size, ask=".51", **fields):
    return (message("price_change", price=Decimal(".51"), size=size, side="SELL",
                    best_ask=Decimal(ask), best_bid=Decimal(".47")) | fields)


def event(received, sequence, data, venue=None):
    return (received, sequence, received // 1000 if venue is None else venue, data)


def test_absolute_delta_uses_only_causally_available_events(spec):
    first, second, third = spec.checkpoints
    results, coverage = native.checkpoints([
        event(third + 1, 6, change(99)),
        event(second, 4, change(0, ".53")),
        event(first - 70, 2, book()),
        event(first, 3, change(7)),
        event(first - 90, 1, change(999)),
    ], spec, "Up")
    assert [b["ask_sizes"] for b in results] == [[Decimal(7), Decimal(30)], [Decimal(30)]]
    assert [b["captured_at"] for b in results] == [native.as_time(first), native.as_time(second)]
    assert coverage["events_seen"] == 4
    assert coverage["counts"]["deltas_applied"] == 2
    assert coverage["counts"]["delta_while_unanchored"] == 1


@pytest.mark.parametrize(("invalid", "cause"), [
    (lambda t: event(t, 3, change(7, ".54")), "source_top_conflict"),
    (lambda t: event(t, 1, change(7)), "sequence_or_venue_regression"),
    (lambda t: event(t, 3, change(7), t // 1000 + 1), "venue_after_receive"),
    (lambda t: event(t, 3, message("tick_size_change")), "tick_size_reset"),
    (lambda t: event(t, 3, change(8, price=Decimal(".46"))), "crossed_delta"),
])
def test_invalid_event_masks_old_depth_until_new_anchor(spec, invalid, cause):
    first, second, third = spec.checkpoints
    failed_at = second - 1000
    rows, coverage = native.checkpoints([
        event(first, 2, book()), invalid(failed_at),
        event(second - 10, 4, change(7)), event(third, 5, book()),
    ], spec, "Up")
    assert [cut["status"] for cut in coverage["checkpoints"]] == ["ready", cause, "ready"]
    assert rows[1]["crossed"] is True and rows[1]["ask_sizes"] == []
    assert rows[1]["captured_at"] == native.as_time(failed_at)
    assert rows[2]["crossed"] is False
    assert coverage["counts"][cause] == 1


def test_reports_anchor_reconciliation_and_retains_stale_time(spec):
    first, _, third = spec.checkpoints
    rows, coverage = native.checkpoints([
        event(first - 3_000_000, 1, book()),
        event(first - 2_900_000, 2, change(7)),
        event(first - 2_100_000, 3, book()),
    ], spec, "Up")
    assert coverage["counts"]["reanchor_with_prior_deltas"] == 1
    assert coverage["counts"]["reanchor_depth_changed"] == 1
    assert all(cut["status"] == "stale" for cut in coverage["checkpoints"])
    assert len(rows) == 1 and rows[0]["captured_at"] < native.as_time(third)


def archive_row(spec, side, received, sequence, payload, witness="e"):
    return {"market_slug": spec.slug, "condition_id": spec.condition, "outcome": side,
            "token_id": spec.tokens[side], "source_witness": witness,
            "received_us": str(received), "venue_ms": str(received // 1000), "sequence": str(sequence)} | payload


def test_projection_keeps_verified_witness_and_reports_missing_market(tmp_path, spec):
    first, _, _ = spec.checkpoints
    missing = replace(spec, slug="btc-updown-5m-1788279600", opened=spec.opened + timedelta(minutes=5))
    archive = tmp_path / "sample.jsonl"
    archive.write_text("\n".join(json.dumps(row, default=native.encode) for row in [
        archive_row(spec, "Down", first, 3, book()),
        archive_row(spec, "Up", first - 10, 1, book()),
        archive_row(spec, "Up", first, 2, change(777), witness="c"),
    ]) + "\n", encoding="utf-8")
    rows, coverage = native.project({spec.slug: spec, missing.slug: missing}, [archive], "e")
    markets, count = replay.load_markets(json.dumps(row, default=native.encode) for row in rows)
    assert len(markets) == 1 and count == 2
    assert markets[0].tokens["Up"].frames[0].asks[0][1] == 20
    assert markets[0].tokens["Up"].wins
    assert coverage["input_counts"]["other_witness_rows"] == 1
    assert coverage["target_markets"] == 2 and coverage["included_markets"] == 1
    assert coverage["markets"][1]["reason"] == "missing_token_frames"


def test_load_specs_rejects_unmatched_official_settlement():
    gamma, resolution = manifests()
    resolution["matches"][0]["direction"] = "Down"
    with pytest.raises(ValueError, match="Unverified market identity or outcome"):
        native.load_specs(gamma, resolution)
