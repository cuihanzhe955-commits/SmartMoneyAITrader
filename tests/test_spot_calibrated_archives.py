import zipfile

import numpy as np
import pytest

from scripts import spot_calibrated_archives as archives

MONTH = "2025-10"
PLAN = {
    "targets": ["BCHUSDT", "BNBUSDT", "DOTUSDT", "LTCUSDT", "TRXUSDT", "UNIUSDT"],
    "holdout": [MONTH, "2025-11", "2025-12"],
    "context_warmup": ["2025-09"],
}


def spot_rows():
    start = archives.rd.start(MONTH) * 1_000
    first = [start, 100, 105, 95, 102, 5, start + 59_999_999, 500, 7, 3, 300, 0]
    rows = np.array([first, first], dtype=np.float64)
    rows[1, [0, 6]] += 120_000_000
    return rows


def test_exact_remote_and_context_files(monkeypatch, tmp_path):
    monkeypatch.setattr(archives.cfg, "ROOT", tmp_path / "study")
    monkeypatch.setattr(archives, "CONTEXT", tmp_path / "anchors")
    remote, local = archives.sources(PLAN)
    assert len(remote) == 24 and len(local) == 8
    assert [url.split("/", 5)[4] for url in remote].count("spot") == 18
    assert [url.split("/", 5)[4] for url in remote].count("futures") == 6
    assert all(url.startswith("https://data.binance.vision/data/") for url in remote + local)
    assert all(archives._path(url, True).parent == tmp_path / "study/public" for url in remote)
    for url in local:
        suffix = "tail/timing/public" if "2025-09" in url else "gpu2/public"
        assert archives._path(url, False).parent == tmp_path / "anchors" / suffix


@pytest.mark.parametrize(
    "symbol,month,rate",
    [
        ("BCHUSDT", "2025-09", False),
        ("BTCUSDT", "2025-09", True),
        ("BCHUSDT", MONTH, True),
        ("ADAUSDT", MONTH, False),
        ("ETHUSDT", "2026-01", False),
    ],
)
def test_read_refuses_undeclared_files_even_if_inventory_contains_them(symbol, month, rate):
    url = archives.fa.funding(symbol, month) if rate else archives.ds.archive.archive_url(symbol, month)
    with pytest.raises(ValueError, match="undeclared holdout input"):
        archives.read(PLAN, symbol, month, {url: {"url": url}}, rate=rate)


def test_manifest_rejects_extra_or_duplicate_sources():
    remote, local = archives.sources(PLAN)
    rows = [{"url": url} for url in remote + local]
    receipt = {"protocol": archives.cfg.LOCK, "model": "model", "files": rows}
    assert list(archives._inventory(receipt, "model", remote, local)) == remote + local
    for altered in (rows + [rows[0]], rows[:-1] + rows[:1], rows[1:]):
        with pytest.raises(ValueError, match="unexpected archive inventory"):
            archives._inventory({**receipt, "files": altered}, "model", remote, local)


def test_fetch_refuses_missing_or_changed_model_seal(monkeypatch, tmp_path):
    monkeypatch.setattr(archives.cfg, "ROOT", tmp_path)

    def forbidden(*_args, **_kwargs):
        pytest.fail("intake accessed a public client before verifying the seal")

    monkeypatch.setattr(archives.ds, "Public", forbidden)
    with pytest.raises(ValueError, match="model must be sealed"):
        archives.fetch()
    seal = tmp_path / "sealed.json"
    seal.write_bytes(archives.store.encode({"protocol": "wrong", "model": "wrong"}))
    with pytest.raises(ValueError, match="seal protocol mismatch"):
        archives.fetch()
    seal.write_bytes(archives.store.encode({"protocol": archives.cfg.LOCK, "model": "wrong"}))
    model = tmp_path / "models/model.json"
    model.parent.mkdir()
    model.write_bytes(b"{}")
    with pytest.raises(ValueError, match="seal model mismatch"):
        archives.fetch()


def test_microseconds_convert_to_completed_minutes_and_leave_gaps_empty():
    rows = spot_rows()
    untouched = rows.copy()
    bars, tape = archives._spot(rows, MONTH)
    np.testing.assert_array_equal(rows, untouched)
    np.testing.assert_allclose(bars[:3], [102, np.nan, 102])
    np.testing.assert_allclose(tape[0], [500, 300, 7])
    assert np.isnan(tape[1]).all()


@pytest.mark.parametrize("defect", ["millis", "late-close", "off-grid", "duplicate", "reversed"])
def test_spot_rejects_wrong_units_and_chronology(defect):
    rows = spot_rows()
    if defect == "millis":
        rows[:, [0, 6]] //= 1_000
    elif defect == "late-close":
        rows[0, 6] += 1
    elif defect == "off-grid":
        rows[0, [0, 6]] += 1
    elif defect == "duplicate":
        rows[1] = rows[0]
    else:
        rows = rows[::-1]
    with pytest.raises(ValueError, match="microsecond chronology"):
        archives._spot(rows, MONTH)


@pytest.mark.parametrize("column,value", [(3, -1), (8, 7.5), (7, np.inf), (9, 6), (10, 501)])
def test_spot_rejects_invalid_values(column, value):
    rows = spot_rows()
    rows[0, column] = value
    with pytest.raises(ValueError):
        archives._spot(rows, MONTH)


def test_funding_preserves_signed_rates_and_integer_millisecond_offsets():
    start = archives.rd.start(MONTH)
    timestamps = start + np.arange(0, archives.flow.size(MONTH), 480) * archives.rd.MINUTE + 2
    rows = np.column_stack([timestamps, np.full(len(timestamps), 8), np.full(len(timestamps), -0.0001)])
    np.testing.assert_array_equal(archives._funding(rows, MONTH), rows[:, [0, 2]])
    for changes in (timestamps * 1_000, timestamps + 0.5, timestamps[::-1]):
        bad = rows.copy()
        bad[:, 0] = changes
        with pytest.raises(ValueError, match="funding"):
            archives._funding(bad, MONTH)


def test_member_identity_and_textual_timestamp_before_numeric_conversion(tmp_path):
    path = tmp_path / "fixture.zip"
    fields = [str(int(value)) for value in spot_rows()[0]]
    with zipfile.ZipFile(path, "w") as target:
        target.writestr("unexpected.csv", ",".join(fields))
    with pytest.raises(ValueError, match="unexpected archive member"):
        archives._load(path, False)

    fields[6] += ".01"
    with zipfile.ZipFile(path, "w") as target:
        target.writestr("fixture.csv", ",".join(fields))
    with pytest.raises(ValueError):
        archives._load(path, False)


def test_read_verifies_retained_pair_and_parses_one_synthetic_candle(monkeypatch, tmp_path):
    monkeypatch.setattr(archives.cfg, "ROOT", tmp_path)
    symbol = PLAN["targets"][0]
    url = archives.ds.archive.archive_url(symbol, MONTH)
    path = archives._path(url, True)
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as target:
        target.writestr(path.stem + ".csv", ",".join(str(int(value)) for value in spot_rows()[0]))
    sha = archives.store.digest(path)
    seal = archives._sidecar(path)
    seal.write_bytes(f"{sha}  {path.name}\n".encode("ascii"))
    entry = archives._entry(path, url)
    bars, tape = archives.read(PLAN, symbol, MONTH, {url: entry})
    assert bars[0] == 102 and np.isnan(bars[1])
    np.testing.assert_array_equal(tape[0], [500, 300, 7])

    seal.write_bytes(f"{'0' * 64}  {path.name}\n".encode("ascii"))
    with pytest.raises(ValueError, match="archive changed"):
        archives.read(PLAN, symbol, MONTH, {url: entry})
    with pytest.raises(ValueError, match="retained archive differs"):
        archives._entry(path, url)
    assert archives.store.digest(path) == sha
