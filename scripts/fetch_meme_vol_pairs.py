"""Collect only the pinned monthly public files for one offline Meme pair diagnostic."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

from scripts.fetch_dated_basis_archives import CHECKSUM, MAX_ZIP_BYTES, MAX_UNCOMPRESSED_BYTES, download
from scripts.research_daily_paper import digest
from scripts.research_meme_holdouts import KINDS
from scripts.research_meme_modes import expected_url
from scripts.research_meme_perp_regime import BROAD

ROOT = Path(__file__).resolve().parents[1] / "artifacts/dec12-meme-vol-pairs"
LOCK = "cb057005b67d1e419597bf583b5aee11d0a0d23db9a6f2841e74ceed1af7d35d"


def protocol(root):
    raw = (root / "frozen-plan.json").read_bytes()
    if digest(raw) != LOCK:
        raise ValueError("Study protocol changed")
    plan = json.loads(raw)
    for name, expected in plan["sources"].items():
        if digest((Path(__file__).resolve().parents[1] / name).read_bytes()) != expected:
            raise ValueError(f"Changed research dependency: {name}")
    return plan


def sources(plan):
    months = sorted({w[k][:7] for w in plan["windows"] for k in ("warmup", "start")})
    if set(months).intersection(plan["excluded_meme_months"]):
        raise ValueError("Prior Meme sample overlaps the frozen holdout")
    for folder, assets, kinds in (("meme", plan["assets"], KINDS), ("broad", BROAD, ["spot"])):
        for symbol, asset in assets.items():
            for month in months:
                for kind in kinds:
                    url = expected_url(asset, kind, month)
                    yield folder, {"month": month, "symbol": symbol, "kind": kind, "url": url,
                                   "file": kind + "/" + url.split("/")[-1]}


def checked_file(root, folder, item, online=False):
    path = root / folder / item["file"]
    url = item["url"]
    if online:
        path.parent.mkdir(parents=True, exist_ok=True)
    checksum = path.with_suffix(".zip.CHECKSUM")
    claim = download(url + ".CHECKSUM", 1024) if online and not checksum.exists() else checksum.read_bytes()
    match = CHECKSUM.fullmatch(claim.strip())
    if not match or match[2].decode("ascii") != path.name:
        raise ValueError("Publisher checksum identity mismatch")
    payload = download(url, MAX_ZIP_BYTES) if online and not path.exists() else path.read_bytes()
    h = digest(payload)
    if h != match[1].decode("ascii").lower():
        raise ValueError("Publisher digest mismatch")
    if online:
        for dest, data in ((path, payload), (checksum, claim)):
            if not dest.exists():
                with dest.open("xb") as stream:
                    stream.write(data)
    with ZipFile(path) as archive:
        member, = archive.infolist()
        if member.filename != path.stem + ".csv" or member.file_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Unexpected archive member")
        if archive.testzip() is not None:
            raise ValueError("Archive CRC mismatch")
    return {**item, "sha256": h}


def gather(root, online=False):
    plan = protocol(root)
    verified = {"meme": [], "broad": []}
    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(checked_file, root, folder, item, online): (folder, item)
                for folder, item in sources(plan)}
        for future in as_completed(jobs):
            folder, item = jobs[future]
            try:
                verified[folder].append(future.result())
            except Exception as exc:
                failures.append((item["file"], str(exc)))
    if failures:
        raise ValueError(f"{len(failures)}/{len(jobs)} missing or invalid\n" +
                         "\n".join(str(f) for f in sorted(failures)))
    for folder, records in verified.items():
        records.sort(key=lambda row: row["file"])
        out = root / folder / "data-manifest.json"
        if online and not out.exists():
            with out.open("x", encoding="utf8") as stream:
                json.dump(records, stream, indent=2)
        if json.loads(out.read_bytes()) != records:
            raise ValueError(f"{folder} evidence changed")
    return {f: len(v) for f, v in verified.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Only Binance historical ZIPs and checksums")
    args = parser.parse_args()
    print(gather(ROOT, args.download))
