import csv
import io

import pytest

from scripts import research_polymarket_calibration as calibration


def market(day=1, **changes):
    base = {
        "slug": f"btc-updown-5m-{day}",
        "minutes_before": "1",
        "open_time": f"2026-01-{day:02d}T12:05:00Z",
        "close_time": f"2026-01-{day:02d}T12:10:00Z",
        "snapshot_time": f"2026-01-{day:02d}T12:04:00Z",
        "price_up": "0.8",
        "staleness_sec": "60",
        "outcome": "Up",
        "post_close_up": "0",
    }
    return base | changes


def input_rows(*rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=market())
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return csv.DictReader(stream)


def test_eligibility_uses_observation_cutoff_and_ignores_post_close_quote():
    samples, _, counts = calibration.collect(input_rows(
        market(),
        market(2, staleness_sec="-1"),
        market(3, staleness_sec="61"),
        market(4, snapshot_time="2026-01-04T12:05:00Z"),
        market(5, price_up="NaN"),
        market(6, outcome=""),
        market(7, minutes_before="2"),
        market(8, staleness_sec="0", outcome="Down"),
        market(9, open_time="2026-01-09T12:05:00"),
    ))

    assert [(sample.day.day, sample.price, sample.up) for sample in samples] == [
        (1, 0.8, True), (8, 0.8, False),
    ]
    assert counts == {
        "input_rows": 9,
        "target_rows": 8,
        "eligible": 2,
        "quote_after_cutoff": 1,
        "stale_quote": 1,
        "invalid_market_window": 2,
        "invalid_price": 1,
        "unresolved_or_unknown_outcome": 1,
        "other_offset": 1,
    }


def test_chronological_holdouts_use_open_dates_regardless_of_outcome_or_row_order():
    result = calibration.evaluate(input_rows(
        market(5, outcome="Down"), market(4), market(2), market(1),
        market(3, outcome=""), market(6), market(7, staleness_sec="-1"),
    ))
    periods = result["periods"]
    assert periods["reference"]["through_utc_open_date"] == "2026-01-04"
    assert periods["heldout_1"]["from_utc_open_date"] == "2026-01-05"
    assert periods["heldout_2"]["from_utc_open_date"] == "2026-01-06"
    assert periods["heldout_2"]["coverage"] == 0.5
    assert periods["heldout_combined"]["eligible"] == 2
    assert periods["heldout_combined"]["scores"]["market_up"]["brier"] == pytest.approx(0.34)
    assert periods["heldout_combined"]["scores"]["even_odds"]["brier"] == 0.25
    assert periods["heldout_combined"]["scores"]["halfway_to_even"]["brier"] == pytest.approx(0.2725)


def test_later_decision_still_rejects_future_quotes_and_measures_age_at_decision():
    samples, _, counts = calibration.collect(input_rows(
        market(1, staleness_sec="-15"),
        market(2, staleness_sec="-16"),
        market(3, staleness_sec="45"),
        market(4, staleness_sec="46"),
    ), 45)
    assert [sample.day.day for sample in samples] == [1, 3]
    assert counts["quote_after_cutoff"] == 1
    assert counts["stale_quote"] == 1


def test_duplicate_target_rows_fail_instead_of_arbitrarily_selecting_a_quote():
    with pytest.raises(ValueError, match="Duplicate one-minute snapshot"):
        calibration.collect(input_rows(market(), market(price_up="0.85")))
