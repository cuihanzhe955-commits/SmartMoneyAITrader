"""No market news automation. These are synthetic as-of observations."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from scripts.spot_shadow_context import Bulletin, DATES, context, release_url, windows


def test_rumor_reposts_and_later_corrections_do_not_leak_backwards():
    social = Bulletin("example", "social", "report", 100, 110)
    timeline = [
        social,
        social,
        Bulletin("example", "repost", "report", 105, 114, 121),
        Bulletin("example", "social", "dispute", 130, 150),
        Bulletin("example", "regulator", "withdrawal", 180, 195, 205),
    ]
    for t, state in [
        (109, "unseen"),
        (110, "unverified"),
        (122, "unverified"),
        (149, "unverified"),
        (150, "disputed"),
        (204, "disputed"),
        (205, "withdrawn"),
    ]:
        status = context(timeline, "example", t)
        assert status["state"] == state and status["direction"] is None and status["execution"] == "none"
        assert status["first_received"] == (None if t < 110 else 110)
    assert context(timeline, "unrelated", 9999)["state"] == "unseen"


def test_schedule_does_not_leak_contents_and_an_unknown_first_seen_is_never_admissible():
    events = [
        Bulletin("decision", "central_bank", "calendar", 100, 104, 120),
        Bulletin("decision", "central_bank", "document", 200, 218, 230),
    ]
    assert context(events, "decision", 119)["state"] == "unverified"
    assert context(events, "decision", 220)["state"] == "scheduled_only"
    assert context(events, "decision", 230)["state"] == "primary_document_seen"
    assert context([Bulletin("example", "issuer", "document", 97, None)], "example", 222)["state"] == "unseen"


@pytest.mark.parametrize(
    "row",
    [
        ("bad command", "issuer", "document", 1, 2, 3),
        ("press", "social", "document", 1, 2, 3),
        ("btc", "maintainer", "document", 10, 14, 13),
        ("btc", "maintainer", "document", 10, None, 15),
        ("btc", "repost", "withdrawal", 1, 2, 3),
        ("x", "regulator", "document", True, 8, 9),
    ],
)
def test_evidence_schema_excludes_instruction_text_and_false_attribution(row):
    with pytest.raises(ValueError):
        Bulletin(*row)


def test_schedule_uses_official_utc_offsets_and_release_dates():
    hours = [datetime.fromisoformat(s).hour for s in DATES]
    assert hours == [19, 18, 18, 18, 18, 18]
    assert release_url(datetime.fromisoformat(DATES[0])).endswith("monetary20250129a.htm")
    assert release_url(datetime.fromisoformat(DATES[-1])).endswith("monetary20250917a.htm")


def test_control_times_are_fixed_and_a_later_move_is_not_counted_in_five_minutes():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    at = start + timedelta(days=8, hours=12)
    prices = np.ones(17 * 1440) * 100
    t = int((at - start).total_seconds() / 60)
    prices[t + 4] = 99.5
    prices[t + 5] = 50.0
    panel = {k: prices for k in ["BTCUSDT", *map(str, range(7))]}
    rules = dict(jump_bp=35, mad_multiple=5, min_peers=8, breadth_bp=12, breadth_fraction=0.7)
    a, r, b = windows(panel, start, at, rules)["rows"]
    assert [a["shift"], r["shift"], b["shift"]] == [-7, 0, 7]
    assert a["max_abs5"] == b["max_abs5"] == 0
    assert r["max_abs5"] == pytest.approx(50) and r["btc5"] == pytest.approx(-50)
    assert r["drops5"] == 8
    assert r["breadth30"] == 6
    with pytest.raises(ValueError):
        windows(panel, start, at + timedelta(seconds=30), rules)
