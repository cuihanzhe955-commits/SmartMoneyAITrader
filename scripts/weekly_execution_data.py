"""Only locked historical ZIPs for the prior out-of-sample fills, no trading hosts."""
import csv
import io
import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from scripts.fetch_dated_basis_archives import CHECKSUM, MAX_UNCOMPRESSED_BYTES, download
from scripts.research_weekly_spot import DATA, sha

DIR = Path("artifacts/dec12-weekly-execution")
LOCK = "201c117fb7796cea4832b295c08a8841a02355174298f36cf7ba23bcd1db1579"


def sources():
    raw = (DIR / "protocol.json").read_bytes()
    if sha(raw) != LOCK:
        raise ValueError("Protocol changed")
    spec = json.loads(raw)
    raw = Path("artifacts/dec12-weekly-spot/results.json").read_bytes()
    if sha(raw) != spec["historical_sha256"]:
        raise ValueError("Historical results changed")
    quarters = json.loads(raw)["windows"]
    keys = sorted({(l["symbol"], l["day"]) for w in quarters for group in w["cases"].values()
                   for r in group.values() for l in r["ledger"]})
    if len(keys) != 107 or [list(k) for k in keys] != spec["inputs"]:
        raise ValueError("Locked day list differs")
    return quarters, keys


def parse(payload, name, day):
    midnight = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    result = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        items = archive.infolist()
        if len(items) != 1 or items[0].file_size > MAX_UNCOMPRESSED_BYTES or items[0].filename != name[:-4]+".csv":
            raise ValueError("Unexpected CSV structure")
        for row in csv.reader(io.StringIO(archive.read(items[0]).decode("ascii"))):
            start = int(row[0])
            if not midnight <= start < midnight + 300_000:
                continue
            idx = (start-midnight) // 60_000
            if len(row) != 12 or start % 60_000 or int(row[6]) != start+59_999 or idx in result:
                raise ValueError("Bad minute boundary")
            opened, high, low, close, amount = map(float, row[1:6])
            quote = float(row[7])
            if (not 0 < low <= opened <= high < math.inf or not low <= close <= high
                    or not 0 < amount < math.inf or not 0 < quote < math.inf or int(row[8]) <= 0
                    or not low-1e-5 <= quote/amount <= high+1e-5):
                raise ValueError("Bad price or volume")
            result[idx] = dict(high=high, low=low, base=amount, quote=quote)
    if set(result) != set(range(5)):
        raise ValueError("Missing one or more execution minutes")
    return [result[i] for i in range(5)]


def archive(key, collect=False):
    symbol, day = key
    name = f"{symbol}-1m-{day}.zip"
    url = f"{DATA}/daily/klines/{symbol}/1m/{name}"
    dest = DIR / "market" / name
    side = dest.with_suffix(".zip.CHECKSUM")

    def read(file, remote, limit):
        if not collect or file.exists():
            return file.read_bytes()
        return download(remote, limit)

    claim = read(side, url+".CHECKSUM", 1024)
    match = CHECKSUM.fullmatch(claim.strip())
    if not match or match.group(2).decode("ascii") != name:
        raise ValueError("Checksum filename mismatch")
    raw = read(dest, url, 2_000_000)
    if match.group(1).decode("ascii").lower() != sha(raw):
        raise ValueError(f"Checksum mismatch for {name}")
    bars = parse(raw, name, day)
    if collect:
        for path, contents in [(side, claim), (dest, raw)]:
            if not path.exists():
                with path.open("xb") as fp:
                    fp.write(contents)
    return dict(url=url, sha256=sha(raw), minutes=bars)


def main():
    _, keys = sources()
    (DIR / "market").mkdir(exist_ok=True)
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {k: pool.submit(archive, k, True) for k in keys}
        for k, task in tasks.items():
            try:
                task.result()
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                failures[str(k)] = str(exc)[:160]
    print(json.dumps({"valid":len(tasks)-len(failures), "failed":len(failures),
                      "examples":list(failures.items())[:4]}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
