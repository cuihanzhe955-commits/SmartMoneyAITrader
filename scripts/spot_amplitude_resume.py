"""Resume verified public downloads on a single TLS connection when new handshakes time out."""

from __future__ import annotations

import hashlib
import http.client
import ssl
import time

from scripts import spot_amplitude_data as data
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_tail_data as archive


class Reader:
    def __init__(self):
        self.connection = None

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def read(self, url, limit):
        ds.check(
            url.startswith(archive.BASE) and archive.BASE.startswith("https://data.binance.vision/"), "host"
        )
        for attempt in range(6):
            try:
                if self.connection is None:
                    self.connection = http.client.HTTPSConnection("data.binance.vision", timeout=9)
                self.connection.request("GET", url.removeprefix("https://data.binance.vision"))
                with self.connection.getresponse() as r:
                    # Never retry an HTTP denial, redirect, malformed successful payload, or bad certificate.
                    ds.check(r.status == 200, f"archive HTTP {r.status}")
                    raw = r.read(limit + 1)
                    if r.length not in (None, 0):
                        raise http.client.IncompleteRead(b"")
                    ds.check(0 < len(raw) <= limit, "size mismatch")
                    return raw
            except ssl.SSLCertVerificationError:
                raise
            except (OSError, http.client.IncompleteRead) as exc:
                self.close()
                print(url.split("/")[-1], type(exc).__name__, attempt + 1, flush=True)
                if attempt >= 5:
                    raise
                time.sleep(1 + attempt)


def resume():
    folder = data.ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == data.ROOT.resolve(), "archive directory")
    folder.mkdir(exist_ok=True)
    source, rows = Reader(), []
    try:
        for url in data.keys(data.protocol()):
            name = url.split("/")[-1]
            zip_path = folder / name
            seal = folder / (name + ".CHECKSUM")
            ds.check(not seal.is_symlink() and not zip_path.is_symlink(), "archive symlink")
            raw = seal.read_bytes() if seal.exists() else source.read(url + ".CHECKSUM", 512)
            expected = archive.checksum(raw, name)
            archive.retain(seal, raw)
            blob = zip_path.read_bytes() if zip_path.exists() else source.read(url, 8_000_000)
            ds.check(hashlib.sha256(blob).hexdigest() == expected, "checksum failure")
            archive.retain(zip_path, blob)
            rows.append({"url": url, "bytes": len(blob), "sha256": expected})
            print(len(rows), name, expected[:12], flush=True)
    finally:
        source.close()
    archive.retain(data.ROOT / "archives.json", ds.encode(rows))
    print("sealed", len(rows), ds.digest(data.ROOT / "archives.json"), flush=True)


if __name__ == "__main__":
    resume()
