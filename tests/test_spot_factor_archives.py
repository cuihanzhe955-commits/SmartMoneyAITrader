"""The derived reader must retain both public source records and fail on any disagreement."""

from datetime import UTC, datetime
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from scripts import spot_factor_archives as archive
from scripts import spot_factor_roster as roster
from scripts import spot_model_store as store


def publish(path, rows):
    content = BytesIO()
    with ZipFile(content, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(path.stem + ".csv", b"\n".join(rows) + b"\n")
    store.publish_file(path, data=content.getvalue())
    sidecar = archive.arch._sidecar(path)
    store.publish_file(
        sidecar, data=f"{store.digest(path)}  {path.name}\n".encode("ascii")
    )


def sample(tmp_path, monkeypatch, conflict=False):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    start = int(datetime(2026, 2, 1, tzinfo=UTC).timestamp()) * 1000000
    day = 1440
    t = range(start, start + 28 * day * 60000000, 60000000)
    rows = [f"{v},10,10,10,10,2,{v + 59999999},20,2,1,10,0".encode("ascii") for v in t]
    rows[day + 3 : day + 3] = rows[day : day + 3]
    raw = tmp_path / "public" / "ANKRUSDT-1m-2026-02.zip"
    daily = tmp_path / "daily-proof" / "ANKRUSDT-1m-2026-02-02.zip"
    publish(raw, rows)
    proof = rows[day : 2 * day + 3]
    if conflict:
        proof[-1] = proof[-1].replace(b",10,", b",11,", 1)
    publish(daily, proof)
    return raw, daily


def test_echo_correction_preserves_raw_with_independent_verification(
    tmp_path, monkeypatch
):
    raw, daily = sample(tmp_path, monkeypatch)
    raw_hash, day_hash = store.digest(raw), store.digest(daily)
    local, proof = archive.echo(raw, True)
    assert local != raw and proof["count"] == 40320 and proof["removed"] == 3
    assert archive.echo(raw, False) == (local, proof)
    assert store.digest(raw) == raw_hash and store.digest(daily) == day_hash
    closes = archive.old.tide.ledger._minute_closes(local, local.stem, "2026-02")
    assert len(closes) == 40320 and (closes == 10).all()


def test_conflicting_archives_rejected(tmp_path, monkeypatch):
    raw, _ = sample(tmp_path, monkeypatch, conflict=True)
    with pytest.raises(ValueError, match="differ"):
        archive.echo(raw, True)
    assert not (tmp_path / "derived").exists()


def test_archive_list_cannot_change_after_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    groups = roster.roster({k: v[:6] for k, v in roster.POOLS.items()})
    store.publish_file(tmp_path / "groups.json", data=store.encode(groups))
    p = {"groups": groups, "months": archive.MONTHS}
    paths = archive.sources(p)
    assert len(paths) == 196 and all(
        u.startswith("https://data.binance.vision/data/spot/monthly/klines/")
        for u in paths
    )
    groups["A"][0] = "OTHERUSDT"
    with pytest.raises(ValueError):
        archive.sources(p)


def test_unsealed_read_prevents_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        archive.binding({})
