"""Synthetic contract checks for the offline quote parser."""

import pytest

from scripts.spot_demo_quotes import parse_stream, parse_tickers


NOW = 1_785_000_000_000


def rest_quote(symbol="BTCUSDT", **overrides):
    return {
        "symbol": symbol,
        "bidPrice": "100.25",
        "askPrice": "100.50",
        "bidQty": "0.125",
        "askQty": "2",
        "lastPrice": "100.30",
        "quoteVolume": "12345.67",
        "closeTime": NOW - 250,
        **overrides,
    }


def stream_quote(**overrides):
    return {
        "e": "24hrTicker",
        "s": "BTCUSDT",
        "b": "100.25",
        "a": "100.50",
        "B": "0.125",
        "A": "2",
        "c": "100.30",
        "q": "12345.67",
        "C": NOW - 250,
        "E": NOW - 100,
        **overrides,
    }


def test_single_response_produces_exact_snapshot():
    assert parse_tickers(rest_quote(), ["BTCUSDT"], NOW) == {
        "BTCUSDT": {
            "symbol": "BTCUSDT",
            "bid": 100.25,
            "ask": 100.50,
            "bid_qty": 0.125,
            "ask_qty": 2.0,
            "last": 100.30,
            "quote_volume": 12345.67,
            "ts": NOW - 250,
        }
    }


def test_multiple_responses_are_matched_by_symbol():
    rows = [rest_quote("1000SATSUSDT"), rest_quote()]
    snapshots = parse_tickers(rows, ("BTCUSDT", "1000SATSUSDT"), NOW)
    assert set(snapshots) == {"BTCUSDT", "1000SATSUSDT"}
    assert snapshots["1000SATSUSDT"]["symbol"] == "1000SATSUSDT"


@pytest.mark.parametrize(
    "symbols",
    [
        [],
        "BTCUSDT",
        b"BTCUSDT",
        {"BTCUSDT"},
        ["BTCUSDT", "BTCUSDT"],
        ["btcusdt"],
        ["ＢＴＣUSDT"],
        ["BTC-USDT"],
        ["USDT"],
        ["BTCUSDC"],
        [True],
    ],
)
def test_invalid_requested_symbols_are_rejected(symbols):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(), symbols, NOW)


@pytest.mark.parametrize("rows", [[], [None], None, (rest_quote(),), [rest_quote()] * 2])
def test_invalid_response_structure_or_multiplicity_is_rejected(rows):
    with pytest.raises(ValueError):
        parse_tickers(rows, ["BTCUSDT"], NOW)


def test_multiple_requested_symbols_require_a_list_and_all_rows():
    for raw in (rest_quote(), [rest_quote()]):
        with pytest.raises(ValueError):
            parse_tickers(raw, ["BTCUSDT", "ETHUSDT"], NOW)


def test_unexpected_symbol_is_rejected_without_echoing_it():
    rows = [rest_quote(), rest_quote("UNEXTRAUSDT")]
    with pytest.raises(ValueError) as error:
        parse_tickers(rows, ["BTCUSDT"], NOW)
    assert "UNEXTRAUSDT" not in str(error.value)


@pytest.mark.parametrize(
    "field",
    ["symbol", "bidPrice", "askPrice", "bidQty", "askQty", "lastPrice", "quoteVolume", "closeTime"],
)
def test_required_fields_cannot_be_missing(field):
    raw = rest_quote()
    del raw[field]
    with pytest.raises(ValueError):
        parse_tickers(raw, ["BTCUSDT"], NOW)


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "0.00",
        "-1",
        "+1",
        "1e2",
        "1,000",
        " 1",
        "1\n",
        ".5",
        "1.",
        "１",
        "NaN",
        "inf",
        "9" * 400,
        "0." + "0" * 400 + "1",
        True,
        1,
        1.0,
    ],
)
def test_invalid_decimal_values_are_rejected(value):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(bidQty=value), ["BTCUSDT"], NOW)


@pytest.mark.parametrize("field", ["bidPrice", "askPrice", "bidQty", "askQty", "lastPrice", "quoteVolume"])
def test_each_decimal_field_requires_a_positive_value(field):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(**{field: "0"}), ["BTCUSDT"], NOW)


@pytest.mark.parametrize("ask", ["100.25", "100.24"])
def test_locked_or_crossed_quotes_are_rejected(ask):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(askPrice=ask), ["BTCUSDT"], NOW)


@pytest.mark.parametrize(
    "timestamp",
    [
        NOW - 20_001,
        NOW + 2_001,
        str(NOW),
        float(NOW),
        "2026-07-28T00:00:00Z",
        NOW // 1_000,
        -1,
        True,
    ],
)
def test_invalid_closing_time_is_rejected(timestamp):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(closeTime=timestamp), ["BTCUSDT"], NOW)


@pytest.mark.parametrize("timestamp", [NOW - 20_000, NOW + 2_000])
def test_freshness_bounds_are_inclusive(timestamp):
    snapshot = parse_tickers(rest_quote(closeTime=timestamp), ["BTCUSDT"], NOW)
    assert snapshot["BTCUSDT"]["ts"] == timestamp


@pytest.mark.parametrize("max_age", [0, -1, 20_001, True, 20_000.0, "20000"])
def test_invalid_max_age_is_rejected(max_age):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(), ["BTCUSDT"], NOW, max_age_ms=max_age)


@pytest.mark.parametrize("now", [False, -1, float(NOW), str(NOW)])
def test_invalid_current_time_is_rejected(now):
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(), ["BTCUSDT"], now)


def test_custom_max_age_is_enforced():
    snapshot = parse_tickers(rest_quote(closeTime=NOW - 1), ["BTCUSDT"], NOW, max_age_ms=1)
    assert snapshot["BTCUSDT"]["ts"] == NOW - 1
    with pytest.raises(ValueError):
        parse_tickers(rest_quote(closeTime=NOW - 2), ["BTCUSDT"], NOW, max_age_ms=1)


def test_stream_matches_rest_using_closing_time():
    expected = parse_tickers(rest_quote(), ["BTCUSDT"], NOW)["BTCUSDT"]
    assert parse_stream(stream_quote(), "BTCUSDT", NOW) == expected


@pytest.mark.parametrize("field", ["C", "E"])
@pytest.mark.parametrize("timestamp", [NOW - 20_001, NOW + 2_001, str(NOW), float(NOW), True, None])
def test_stream_rejects_invalid_or_stale_timestamps(field, timestamp):
    with pytest.raises(ValueError):
        parse_stream(stream_quote(**{field: timestamp}), "BTCUSDT", NOW)


@pytest.mark.parametrize("timestamp", [NOW - 20_000, NOW + 2_000])
def test_stream_accepts_inclusive_bounds_for_both_timestamps(timestamp):
    snapshot = parse_stream(stream_quote(C=timestamp, E=timestamp), "BTCUSDT", NOW)
    assert snapshot["ts"] == timestamp


@pytest.mark.parametrize(
    "raw",
    [None, [], stream_quote(e="bookTicker"), stream_quote(s="ETHUSDT"), stream_quote(B="0")],
)
def test_stream_rejects_invalid_payloads(raw):
    with pytest.raises(ValueError):
        parse_stream(raw, "BTCUSDT", NOW)
