from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import spot_swing_archives as archives

ASSETS = [
    "ADAUSDT",
    "ATOMUSDT",
    "BTCUSDT",
    "DOGEUSDT",
    "ETHUSDT",
    "LINKUSDT",
    "SOLUSDT",
    "XRPUSDT",
]
PLAN = {
    "assets": ASSETS,
    "targets": [symbol for symbol in ASSETS if symbol not in archives.CONTEXT_ASSETS],
    "months": [f"2026-{month:02d}" for month in range(1, 12)],
    "days": [f"2026-12-{day:02d}" for day in range(10, 15)],
}
UNIT = "2026-12-14"
STEP = 60_000_000


@pytest.fixture(autouse=True)
def no_live_transport(monkeypatch):
    def forbidden(*_args):
        pytest.fail("synthetic archive tests must not open the public client")

    monkeypatch.setattr(archives.arch.ds, "Public", forbidden)


def test_fixed_urls_and_paths():
    cross = archives.sources(PLAN, "cross")
    recent = archives.sources(PLAN, "recent")
    origin = "https://data.binance.vision/data/spot"
    for files, frequency, periods in (
        (cross, "monthly", PLAN["months"]),
        (recent, "daily", PLAN["days"]),
    ):
        assert list(files) == [
            f"{origin}/{frequency}/klines/{symbol}/1m/{symbol}-1m-{period}.zip"
            for period in periods
            for symbol in ASSETS
        ]
    assert sum(path.parent != archives.ROOT / "public" for path in cross.values()) == 22
    assert all(path.parent == archives.ROOT / "public" for path in recent.values())
    assert cross[archives.severity._url("BTCUSDT", "2026-03")].parent == (
        archives.arch.CONTEXT / "gpu2/four_hour/public"
    )
    assert cross[archives.severity._url("ETHUSDT", "2026-04")].parent == Path(
        "artifacts/dec14-amplitude-v2/public"
    )


def test_digit_in_ticker_allowed_in_both_panels():
    plan = {
        **PLAN,
        "assets": ["1INCHUSDT", *ASSETS[1:]],
        "targets": ["1INCHUSDT", *PLAN["targets"][1:]],
    }
    for panel, period in (("cross", "2026-01"), ("recent", "2026-12-10")):
        first = next(iter(archives.sources(plan, panel)))
        assert first.endswith(f"/1INCHUSDT/1m/1INCHUSDT-1m-{period}.zip")


@pytest.mark.parametrize(
    "changes",
    [
        {"assets": ["../ADAUSDT", *ASSETS[1:]]},
        {"targets": PLAN["targets"][::-1]},
        {"assets": [*ASSETS[:2], "ETHUSDT", ASSETS[3], "BTCUSDT", *ASSETS[5:]]},
        {"days": PLAN["days"][::-1]},
        {"days": PLAN["days"] + ["2026-12-15"]},
        {"months": PLAN["months"] + ["2026-12"]},
    ],
)
def test_invalid_cohorts_refused(changes):
    with pytest.raises(ValueError, match="archive cohort"):
        archives.sources({**PLAN, **changes}, "recent")
    with pytest.raises(ValueError, match="unknown archive panel"):
        archives.sources(PLAN, "../recent")


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_bytes(archives.store.encode(PLAN))
    model = tmp_path / "models/model.json"
    model.parent.mkdir()
    model.write_bytes(b"{}")
    (tmp_path / "sealed.json").write_bytes(
        archives.store.encode(
            {
                "protocol": archives.store.digest(protocol),
                "model": archives.store.digest(model),
            }
        )
    )
    return model


def test_unbound_protocol_or_model_refused_before_request(frozen):
    with pytest.raises(ValueError, match="differs from the frozen protocol"):
        archives.fetch({**PLAN, "changed": True}, "cross")
    frozen.write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        archives.fetch(PLAN, "recent")


def test_fetch_has_panel_allowlists_and_independent_immutable_receipts(
    monkeypatch, frozen
):
    reduced = {
        panel: dict([next(iter(archives.sources(PLAN, panel).items()))])
        for panel in archives.PANELS
    }
    monkeypatch.setattr(archives, "sources", lambda _p, panel: reduced[panel])
    monkeypatch.setattr(archives, "_spot", lambda *_: None)
    cross_url, cross_path = next(iter(reduced["cross"].items()))
    recent_url = next(iter(reduced["recent"]))
    calls = []
    blob = b"synthetic archive transport"
    sha = archives.store.sha(blob)

    class FakePublic:
        def __init__(self, _p):
            self.allow = set()

        def read(self, url, limit):
            base = url.removesuffix(".CHECKSUM")
            assert self.allow == {base, base + ".CHECKSUM"} and limit > 0
            calls.append(url)
            if base == recent_url:
                raise archives.arch.ds.Refusal("public archive HTTP 404")
            assert base == cross_url
            if url.endswith(".CHECKSUM"):
                return f"{sha} {cross_path.name}\n".encode("ascii")
            return blob

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(archives.arch.ds, "Public", FakePublic)
    cross = archives.fetch(PLAN, "cross")
    with pytest.raises(ValueError, match="recent archive unavailable.*HTTP 404"):
        archives.fetch(PLAN, "recent")
    assert not (archives.ROOT / "archives-recent.json").exists()
    assert archives.fetch(PLAN, "cross") == archives.inventory(PLAN, "cross") == cross
    cross_path.write_bytes(b"tampered archive payload!")
    with pytest.raises(ValueError, match="archive changed"):
        archives.fetch(PLAN, "cross")
    assert calls == [
        cross_url + ".CHECKSUM",
        cross_url,
        "closed",
        recent_url + ".CHECKSUM",
        "closed",
    ]


def _write_pair(path, url, period, price, *, skip=None, shift_close=None):
    count = (
        archives.MINUTES_PER_DAY
        if len(period) == 10
        else archives.arch.flow.size(period)
    )
    start = archives.ledger._start(period) * 1_000_000
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as bundle:
        rows = []
        for minute in range(count):
            if minute == skip:
                continue
            opened = start + minute * STEP
            closed = opened + STEP - 1 + int(minute == shift_close)
            rows.append(
                f"{opened},{price},{price + 1},{price - 1},{price},5,{closed},500,7,3,300,0\n"
            )
        bundle.writestr(path.stem + ".csv", "".join(rows))
    sha = archives.store.digest(path)
    path.with_suffix(".zip.CHECKSUM").write_text(
        f"{sha} {path.name}\n", encoding="ascii"
    )
    return path, {"url": url, "bytes": path.stat().st_size, "sha256": sha}


@pytest.fixture
def daily_files(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    expected = archives.sources(PLAN, "recent")
    files = {}
    for day_index, period in enumerate(reversed(PLAN["days"])):
        for symbol_index, symbol in enumerate(ASSETS):
            url = archives.severity._url(symbol, period)
            files[url] = _write_pair(
                expected[url], url, period, 500 - 100 * day_index + symbol_index
            )
    return files


def test_recent_daily_order_alignment_and_independent_parser(monkeypatch, daily_files):
    closes, tape = archives.read(PLAN, "recent", daily_files, UNIT)
    assert closes.shape == (7200, 8)
    assert tape.shape == (7200, 8, 3)
    np.testing.assert_array_equal(
        closes[::1440], np.arange(100, 501, 100)[:, None] + np.arange(8)
    )
    np.testing.assert_array_equal(closes[1439::1440], closes[::1440])
    np.testing.assert_array_equal(tape[-1, 6], [500, 300, 7])

    def forbidden(*_args):
        pytest.fail("the independent parser used the primary parser")

    monkeypatch.setattr(archives, "_spot", forbidden)
    np.testing.assert_array_equal(
        archives.independent_closes(PLAN, "recent", daily_files, UNIT), closes
    )


@pytest.mark.parametrize("fault", [{"skip": 30}, {"shift_close": 1439}])
def test_missing_minute_or_day_cutoff_refused(daily_files, fault):
    url = archives.severity._url(ASSETS[0], UNIT)
    path, _ = daily_files[url]
    daily_files[url] = _write_pair(path, url, UNIT, 500, **fault)
    with pytest.raises(ValueError, match="off-grid"):
        archives.read(PLAN, "recent", daily_files, UNIT)
    with pytest.raises(ValueError, match="minute clock mismatch"):
        archives.independent_closes(PLAN, "recent", daily_files, UNIT)


def test_missing_warmup_or_out_of_panel_period_refused(daily_files):
    del daily_files[archives.severity._url(ASSETS[0], PLAN["days"][0])]
    with pytest.raises(ValueError, match="missing declared archive"):
        archives.read(PLAN, "recent", daily_files, UNIT)
    with pytest.raises(ValueError, match="undeclared recent unit"):
        archives.independent_closes(PLAN, "recent", daily_files, "2026-12-15")
    with pytest.raises(ValueError, match="undeclared cross unit"):
        archives.read(PLAN, "cross", daily_files, "2026-12")
