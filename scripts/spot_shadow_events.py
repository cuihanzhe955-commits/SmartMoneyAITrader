"""Offline reaction study. Historical anchors cannot become advance trading signals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import statistics

import numpy as np

from scripts import spot_shadow_data as ds
from scripts.spot_shadow_watch import secondary


@dataclass(frozen=True)
class Release:
    label: str
    at_utc: str
    source: str
    timing: str


RELEASES = (
    Release(
        "FOMC-20240612",
        "2024-06-12T18:00:00+00:00",
        "https://www.federalreserve.gov/monetarypolicy/files/monetary20240612a1.pdf",
        "scheduled release 14:00 EDT",
    ),
    Release(
        "NVDA-8K-20241120",
        "2024-11-20T21:21:20+00:00",
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000315/0001045810-24-000315-index.htm",
        "EDGAR accepted 16:21:20 Eastern; not necessarily first dissemination",
    ),
    Release(
        "FOMC-20241218",
        "2024-12-18T19:00:00+00:00",
        "https://www.federalreserve.gov/monetarypolicy/files/monetary20241218a1.pdf",
        "scheduled release 14:00 EST",
    ),
)


@dataclass(frozen=True)
class EvidenceClock:
    """An annotation, never an instruction. None means the time cannot be established."""

    published: int | None
    first_seen: int | None
    corroborated: int | None

    def state_at(self, decision_ms):
        for t in (self.published, self.first_seen, self.corroborated, decision_ms):
            if t is not None:
                ds.check(type(t) is int and t > 0, "unknown event timestamp")
        if self.first_seen is None or self.first_seen > decision_ms:
            return "unseen"
        if self.published is None or self.published > decision_ms:
            return "unverified"
        if self.corroborated is None or self.corroborated > decision_ms:
            return "unverified"
        return "source_confirmed"


def first_full_minute(iso):
    stamp = datetime.fromisoformat(iso)
    ds.check(stamp.tzinfo is not None, "timezone required")
    stamp = stamp.astimezone(timezone.utc)
    return stamp.replace(second=0, microsecond=0) + timedelta(
        minutes=int(bool(stamp.second or stamp.microsecond))
    )


def reaction(panel, start, rules):
    """The last close before the first whole minute anchors all returns. Use no quote proxies."""
    ds.check(start >= 17 and all(len(q) >= start + 30 for q in panel.values()), "window incomplete")
    ds.check("BTCUSDT" in panel and len(panel) >= rules["min_peers"], "reference missing")
    out = {}
    breadth = []
    for symbol, close in sorted(panel.items()):
        p = np.asarray(close[start - 17 : start + 30], dtype=np.float64)
        ds.check(np.isfinite(p).all() and np.all(p > 0), "corrupt series")
        change = (p[1:] / p[:-1] - 1) * 10000
        returns = {str(k): float((p[16 + k] / p[16] - 1) * 10000) for k in (1, 5, 30)}
        # At minute i the lagged breadth can use only returns through minute i-1.
        breadth.append(change[15:45] <= -rules["breadth_bp"])
        triggers = [
            i + 1
            for i in range(30)
            if abs(change[16 + i])
            >= max(
                rules["jump_bp"], rules["mad_multiple"] * statistics.median(np.abs(change[1 + i : 16 + i]))
            )
        ]
        out[symbol] = dict(
            return_bp=returns,
            first_jump=triggers[0] if triggers else None,
            max_one_minute_bp=float(np.max(np.abs(change[16:]))),
        )
    collective = np.asarray(breadth).sum(axis=0)
    flags = np.flatnonzero(collective / len(panel) >= rules["breadth_fraction"])
    return dict(
        assets=out,
        symbols=len(panel),
        first_broad_selloff=int(flags[0]) + 1 if len(flags) else None,
        max_falling=int(max(collective)),
        btc_5bp=out["BTCUSDT"]["return_bp"]["5"],
        btc_max_one_minute_bp=out["BTCUSDT"]["max_one_minute_bp"],
        jump_symbols=sum(row["first_jump"] is not None for row in out.values()),
    )


def run():
    plan = ds.plan()
    rules = secondary(plan)["shocks"]
    manifest = ds.ARCHIVES / "data-manifest.json"
    ds.check(ds.digest(manifest) == plan["minute_hash"], "unverified archive list")
    lookup = {q["url"]: q for q in json.loads(manifest.read_bytes())}
    results = []
    for event in RELEASES:
        at = first_full_minute(event.at_utc)
        month = at.strftime("%Y-%m")
        panel = {}
        for symbol in plan["pretrain_assets"]:
            name = f"{symbol}-1m-{month}.zip"
            url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{name}"
            panel[symbol] = ds.candles(ds.ARCHIVES / name, lookup[url], month)
        records = []
        for shift in (-7, 0, 7):
            start = at + timedelta(days=shift)
            ds.check(start.strftime("%Y-%m") == month, "cross-month comparison")
            pos = (start.day - 1) * 1440 + start.hour * 60 + start.minute
            records.append(dict(shift=shift, anchor=start.isoformat(), **reaction(panel, pos, rules)))
        results.append(
            dict(
                event=event.label,
                source=event.source,
                timing=event.timing,
                windows=records,
                reference_ms=int(datetime.fromisoformat(event.at_utc).timestamp() * 1000),
                received_in_real_time=False,
            )
        )
    return dict(
        mode="retrospective_coincidence_only",
        causal=False,
        tradable=False,
        event_features_used_in_fit=False,
        archived_market_reused=True,
        price_only=True,
        uncertainty="No first-received news evidence",
        rules=rules,
        events=results,
    )


if __name__ == "__main__":
    print(ds.encode(run()).decode())
