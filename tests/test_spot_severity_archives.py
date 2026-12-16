import json
import zipfile

import numpy as np
import pytest

from scripts import spot_severity_archives as archives

PLAN = {
    "panels": {
        "cross": {
            "assets": [
                "COMPUSDT",
                "CRVUSDT",
                "BTCUSDT",
                "HBARUSDT",
                "ETHUSDT",
                "INJUSDT",
                "SANDUSDT",
                "ZECUSDT",
            ],
            "months": list(archives.CROSS_MONTHS),
            "daily": [],
        },
        "recent": {
            "assets": list(archives.RECENT_ASSETS),
            "months": ["2026-12"],
            "daily": list(archives.RECENT_DAYS),
        },
    },
}


def test_sources_lock_official_urls_and_context_reuse():
    cross = archives.sources(PLAN, "cross")
    recent = archives.sources(PLAN, "recent")
    assert len(cross) == 88 and len(recent) == 104
    assert len(archives.sources(PLAN)) == 192
    assert all(
        url.startswith("https://data.binance.vision/data/spot/monthly/klines/")
        for url in cross
    )
    assert all(
        url.startswith("https://data.binance.vision/data/spot/daily/klines/")
        for url in recent
    )
    assert sum(path.parent != archives.ROOT / "public" for path in cross.values()) == 22
    assert cross[archives._url("BTCUSDT", "2026-01")].parent == (
        archives.arch.CONTEXT / "gpu2/four_hour/public"
    )
    assert cross[archives._url("ETHUSDT", "2026-04")].parent.name == "public"
    assert (
        cross[archives._url("ETHUSDT", "2026-04")].parent.parent.name
        == "dec14-amplitude-v2"
    )


def _frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    (tmp_path / "protocol.json").write_text(json.dumps(PLAN), encoding="utf8")
    (tmp_path / "sealed.json").write_text('{"seal":"fixture"}', encoding="utf8")


def test_fetch_requires_protocol_and_seal_before_client(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)

    def forbidden(*_args):
        pytest.fail("public client reached without the frozen plan and seal")

    monkeypatch.setattr(archives.arch.ds, "Public", forbidden)
    with pytest.raises(ValueError, match="protocol.json"):
        archives.fetch(PLAN)
    (tmp_path / "protocol.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="sealed.json"):
        archives.fetch(PLAN)
    (tmp_path / "sealed.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="differs from the frozen protocol"):
        archives.fetch(PLAN)


def test_partial_recent_failure_preserves_cross_receipt(monkeypatch, tmp_path):
    _frozen(monkeypatch, tmp_path)
    prescribed = archives.sources
    reduced = {
        panel: {url: path}
        for panel in archives.PANELS
        for url, path in [
            next(
                (url, path)
                for url, path in prescribed(PLAN, panel).items()
                if path.parent == tmp_path / "public"
            )
        ]
    }
    monkeypatch.setattr(archives, "sources", lambda _p, name: reduced[name])
    closed = []
    cross_url = next(iter(reduced["cross"]))
    blob = b"fixture archive bytes"
    digest = archives.store.sha(blob)

    class FakePublic:
        def __init__(self, _):
            self.allow = set()

        def read(self, url, limit):
            assert url in self.allow and limit > 0
            if url == cross_url:
                return blob
            if url == cross_url + ".CHECKSUM":
                return f"{digest} {cross_url.rsplit('/', 1)[-1]}\n".encode()
            raise archives.arch.ds.Refusal("public archive HTTP 404")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(archives.arch.ds, "Public", FakePublic)
    missing = next(iter(reduced["recent"]))
    with pytest.raises(ValueError, match="recent archive unavailable") as error:
        archives.fetch(PLAN)
    assert missing in str(error.value) and "HTTP 404" in str(error.value)
    assert closed == [True, True]
    assert list(archives.inventory(PLAN, "cross")) == [cross_url]
    assert not (tmp_path / "archives-recent.json").exists()
    with pytest.raises(ValueError, match="archives-recent"):
        archives.inventory(PLAN)
    (tmp_path / "sealed.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="receipt differs"):
        archives.inventory(PLAN, "cross")


@pytest.fixture
def daily_files(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    files = {}
    expected = archives.sources(PLAN, "recent")
    origin = archives.arch.rd.start("2026-12") * 1000
    for day_index, day in enumerate(archives.RECENT_DAYS):
        for symbol_index, symbol in enumerate(archives.RECENT_ASSETS):
            url = archives._url(symbol, day)
            path = expected[url]
            path.parent.mkdir(exist_ok=True)
            price = 100 + symbol_index
            start = origin + day_index * archives.MINUTES_PER_DAY * archives.MINUTE_US
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr(
                    path.stem + ".csv",
                    "".join(
                        f"{t},{price},{price + 1},{price - 1},{price},5,{t + archives.MINUTE_US - 1},500,7,3,300,0\n"
                        for t in range(
                            start,
                            start + archives.MINUTES_PER_DAY * archives.MINUTE_US,
                            archives.MINUTE_US,
                        )
                    ),
                )
            sha = archives.store.digest(path)
            path.with_suffix(".zip.CHECKSUM").write_text(
                f"{sha} {path.name}\n", encoding="ascii"
            )
            files[url] = path, {"url": url, "bytes": path.stat().st_size, "sha256": sha}
    return files


def test_recent_daily_feed_returns_exact_finite_prefix(daily_files):
    close, tape = archives.read(PLAN, daily_files, "recent", "2026-12")
    assert close.shape == (13 * 1440, 8)
    assert tape.shape == (13 * 1440, 8, 3)
    assert np.isfinite(close).all() and np.isfinite(tape).all()
    np.testing.assert_array_equal(close[0], np.arange(100, 108))
    np.testing.assert_array_equal(close[-1], close[0])
    np.testing.assert_array_equal(tape[-1, 6], [500, 300, 7])


def test_off_grid_daily_and_missing_archive_refuse(daily_files):
    url = archives._url("BCHUSDT", "2026-12-01")
    path, _ = daily_files[url]
    day = archives.arch._load(path, False)
    day[700, 6] += 1
    with pytest.raises(ValueError, match="off-grid"):
        archives._complete(day, "2026-12-01", 1440)
    del daily_files[url]
    with pytest.raises(ValueError, match="missing declared archive"):
        archives.read(PLAN, daily_files, "recent", "2026-12")
