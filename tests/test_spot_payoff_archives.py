from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import spot_payoff_archives as archives

PLAN = {"months": list(archives.MONTHS), "assets": list(archives.ASSETS)}
MONTH = "2026-02"


def test_sources_enforce_monthly_cohort_and_context_paths():
    expected = archives.sources(PLAN)
    assert len(expected) == 88
    assert all(
        url.startswith("https://data.binance.vision/data/spot/monthly/klines/")
        for url in expected
    )
    assert (
        sum(path.parent != archives.ROOT / "public" for path in expected.values()) == 22
    )
    url = archives.arch.ds.archive.archive_url
    assert expected[url("BTCUSDT", "2026-03")].parent == (
        archives.arch.CONTEXT / "gpu2/four_hour/public"
    )
    assert (
        expected[url("ETHUSDT", "2026-04")].parent.parent.name == "dec14-amplitude-v2"
    )
    with pytest.raises(ValueError, match="archive cohort"):
        archives.sources({**PLAN, "assets": PLAN["assets"][::-1]})
    with pytest.raises(ValueError, match="archive cohort"):
        archives.sources({**PLAN, "months": PLAN["months"] + ["2026-12"]})


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_bytes(archives.store.encode(PLAN))
    model = tmp_path / "models/model.json"
    model.parent.mkdir()
    model.write_bytes(b"{}")
    seal = tmp_path / "sealed.json"
    seal.write_bytes(
        archives.store.encode(
            {
                "protocol": archives.store.digest(protocol),
                "model": archives.store.digest(model),
            }
        )
    )
    return model


def test_fetch_refuses_unbound_model_before_client(monkeypatch, frozen):
    def forbidden(*_args):
        pytest.fail("opened an archive client before verifying the seal")

    monkeypatch.setattr(archives.arch.ds, "Public", forbidden)
    with pytest.raises(ValueError, match="differs from the frozen protocol"):
        archives.fetch({**PLAN, "extra": True})
    frozen.write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        archives.fetch(PLAN)


def test_fetch_uses_zip_and_checksum_allowlist_and_immutable_receipt(
    monkeypatch, tmp_path, frozen
):
    url, path = next(iter(archives.sources(PLAN).items()))
    monkeypatch.setattr(archives, "sources", lambda _: {url: path})
    monkeypatch.setattr(archives, "_spot", lambda *_: None)
    blob = b"synthetic archive transport"
    sha = archives.store.sha(blob)
    calls = []

    class Public:
        def __init__(self, _):
            self.allow = set()

        def read(self, requested, limit):
            assert self.allow == {url, url + ".CHECKSUM"}
            calls.append(requested)
            assert limit > 0
            if requested == url + ".CHECKSUM":
                return f"{sha} {path.name}\n".encode("ascii")
            assert requested == url
            return blob

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(archives.arch.ds, "Public", Public)
    expected = {url: (path, {"url": url, "sha256": sha, "bytes": len(blob)})}
    assert archives.fetch(PLAN) == expected
    receipt = (tmp_path / "archives.json").read_bytes()
    assert archives.fetch(PLAN) == archives.inventory(PLAN) == expected
    assert calls == [url + ".CHECKSUM", url, "closed"]
    assert (tmp_path / "archives.json").read_bytes() == receipt
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        archives.fetch(PLAN)
    assert path.read_bytes() == b"tampered"
    assert calls == [url + ".CHECKSUM", url, "closed"]


def _write_pair(path, prices, faulty_minute=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    start = archives.ledger._start(MONTH) * 1_000_000
    step = archives.severity.MINUTE_US
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        rows = []
        for i, price in enumerate(prices):
            opened = start + i * step
            closed = opened + step - 1 + int(i == faulty_minute)
            rows.append(
                f"{opened},{price},{price + 1},{price - 1},{price},5,{closed},500,7,3,300,0\n"
            )
        archive.writestr(path.stem + ".csv", "".join(rows))
    digest = archives.store.digest(path)
    path.with_suffix(".zip.CHECKSUM").write_text(
        f"{digest} {path.name}\n", encoding="ascii"
    )
    return {"sha256": digest, "bytes": path.stat().st_size}


@pytest.fixture
def monthly_files(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path / "payoff")
    monkeypatch.setattr(archives.arch, "CONTEXT", tmp_path / "context")
    sources = archives.sources(PLAN)
    files = {}
    count = 28 * 1440
    for index, symbol in enumerate(archives.ASSETS):
        url = archives.arch.ds.archive.archive_url(symbol, MONTH)
        path = sources[url]
        prices = 100 + index + np.arange(count)
        files[url] = path, {"url": url, **_write_pair(path, prices)}
    return files


def test_monthly_tape_and_independent_paths_match(monthly_files):
    closes, tape = archives.read(PLAN, monthly_files, MONTH)
    stamps, paths = archives.independent_paths(PLAN, monthly_files, MONTH)
    assert closes.shape == (28 * 1440, 8)
    assert tape.shape == (28 * 1440, 8, 3)
    np.testing.assert_array_equal(tape[-1, 6], [500, 300, 7])
    np.testing.assert_array_equal(closes[0], np.arange(100, 108))
    assert paths.shape == (len(stamps), 241, 8)
    np.testing.assert_array_equal(paths[0], closes[1680:1921])
    np.testing.assert_array_equal(paths[1, 0], paths[0, -1])
    assert stamps[0] == archives.ledger._start(MONTH) * 1000 + 1680 * 60_000


def test_both_parsers_reject_off_grid_and_missing_minutes(monthly_files):
    url = next(iter(monthly_files))
    path, _ = monthly_files[url]
    prices = 100 + np.arange(28 * 1440)
    monthly_files[url] = path, {"url": url, **_write_pair(path, prices, 5)}
    with pytest.raises(ValueError, match="off-grid"):
        archives.read(PLAN, monthly_files, MONTH)
    with pytest.raises(ValueError, match="minute clock mismatch"):
        archives.independent_paths(PLAN, monthly_files, MONTH)
    monthly_files[url] = path, {"url": url, **_write_pair(path, np.delete(prices, 5))}
    with pytest.raises(ValueError, match="incomplete"):
        archives.read(PLAN, monthly_files, MONTH)
    with pytest.raises(ValueError, match="minute clock mismatch"):
        archives.independent_paths(PLAN, monthly_files, MONTH)
    del monthly_files[url]
    with pytest.raises(ValueError, match="missing declared archive"):
        archives.read(PLAN, monthly_files, MONTH)
