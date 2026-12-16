"""Reproducible derived input, preserving both raw archives and the sealed experiment."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts import spot_choice_archives as ar
from scripts import spot_model_store as store
from scripts.spot_minute_echo import reconcile

ROOT = Path("artifacts/dec16-echo-v2")
DAY = "2026-07-16"
MONTH = DAY[:7]
SYMBOL = "VIRTUALUSDT"
NAME = f"{SYMBOL}-1m-{MONTH}.zip"
DAILY = f"{SYMBOL}-1m-{DAY}.zip"
DAY_URL = f"https://data.binance.vision/data/spot/daily/klines/{SYMBOL}/1m/{DAILY}"
DAY_PIN = "2de87db9f739199f9c5fe511e81cd487d41cc430a2cc4358a58e11d61e396273"
check = store.require


def csv_lines(path):
    with ZipFile(store.safe_path(path)) as z:
        members = z.infolist()
        check(
            len(members) == 1
            and members[0].filename == path.stem + ".csv"
            and 0 < members[0].file_size <= 18_000_000,
            "untrusted archive",
        )
        return z.read(members[0]).splitlines()


def corrected(raw, raw_hash):
    """The original ZIP never changes. Revalidate the raw and derived digests on every use."""
    check(raw.name == NAME and store.digest(raw) == raw_hash, "wrong echo input")
    day = store.safe_path(ar.ROOT / "audit" / DAILY)
    official = ar.arch._entry(day, DAY_URL)
    check(official["sha256"] == DAY_PIN, "daily pin mismatch")
    lines, repeats = reconcile(csv_lines(raw), csv_lines(day), DAY)
    check(repeats == 54 and len(lines) == 44640, "unreviewed anomaly")
    buf = BytesIO()
    with ZipFile(buf, "w") as f:
        f.writestr(
            ZipInfo(raw.stem + ".csv"),
            b"\n".join(lines) + b"\n",
            compress_type=ZIP_DEFLATED,
            compresslevel=6,
        )
    target = store.safe_path(ROOT / "derived" / NAME)
    store.publish_file(target, data=buf.getvalue())
    check(csv_lines(target) == lines, "derived rows changed")
    closes, _ = ar.tide.swing._spot(target, MONTH)
    independent = ar.tide.ledger._minute_closes(target, target.stem, MONTH)
    check(np.array_equal(closes, independent), "second reader differs")
    return target, {
        "rule": "Only byte-identical repeats; preserve first occurrence, no fill, no sort",
        "raw": raw_hash,
        "daily": official,
        "removed": repeats,
        "count": len(lines),
        "derived": store.digest(target),
    }


class Panel:
    def __init__(self, p, group, observer):
        check(group in ar.GROUPS, "unknown cohort")
        self.group, self.observer = group, observer
        self.assets = ar.GROUPS[group]
        self.paths = {}
        pins = ar._frozen(p)
        inputs = ar.sources(p)
        self.evidence = {
            "binding": ar._binding(p),
            "group": group,
            "raw": [],
            "echo": [],
        }
        for month in ar.MONTHS:
            for symbol in self.assets:
                url = ar._url(symbol, month)
                raw = store.safe_path(inputs[url])
                row = ar.arch._entry(raw, url)
                if symbol in ar.TARGETS:
                    check(row["sha256"] == pins[url], "primary checksum mismatch")
                self.evidence["raw"].append(row)
                path, key = raw, row["sha256"]
                if symbol == SYMBOL and month == MONTH:
                    path, record = corrected(raw, key)
                    self.evidence["echo"].append(record)
                    key = record["derived"]
                self.paths[(month, symbol)] = raw, row, path, key
        check(
            len(self.paths) == 112 and len(self.evidence["echo"]) == int(group == "A"),
            "incomplete panel",
        )
        store.publish_file(
            ROOT / (group + "-inventory.json"), data=store.encode(self.evidence)
        )

    def inventory(self, p):
        check(
            tuple(p["assets"]) == self.assets
            and tuple(p["months"]) == ar.MONTHS
            and tuple(p["targets"]) == tuple(x for x in self.assets if x in ar.TARGETS),
            "membership drift",
        )
        return self.paths

    def files(self, p, files, month):
        check(self.inventory(p) is files and month in ar.MONTHS, "wrong dataset")
        for symbol in self.assets:
            raw, row, path, key = files[(month, symbol)]
            ar.arch._verify(raw, row, ar._url(symbol, month))
            check(
                store.digest(store.safe_path(path)) == key, "data changed between reads"
            )
            yield path

    def read(self, p, files, month):
        bars, tape = zip(
            *(ar.tide.swing._spot(path, month) for path in self.files(p, files, month))
        )
        result = np.column_stack(bars), np.stack(tape, axis=1)
        self.observer(month, *result)
        return result

    def independent_closes(self, p, files, month):
        return np.column_stack(
            [
                ar.tide.ledger._minute_closes(path, path.stem, month)
                for path in self.files(p, files, month)
            ]
        )
