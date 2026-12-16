"""An offline event clock plus a retrospective scheduled-window check.

There is no news scraper or link to the desk here. No text reaches a model or order handler.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_events as events
from scripts import spot_shadow_tail_data as data
from scripts import spot_shadow_tail_equal as equal
from scripts import spot_shadow_tail_timing as timing
from scripts.spot_shadow_watch import secondary

CALENDAR = "https://www.federalreserve.gov/newsevents/pressreleases/monetary20240809a.htm"
SEC = "https://www.sec.gov/newsroom/speeches-statements/gensler-x-account"
CORE = "https://bitcoincore.org/en/security-advisories/"
# Exact UTC statement times cross-checked against each official release (EST in January, then EDT).
DATES = (
    "2025-01-29T19:00:00+00:00",
    "2025-03-19T18:00:00+00:00",
    "2025-05-07T18:00:00+00:00",
    "2025-06-18T18:00:00+00:00",
    "2025-07-30T18:00:00+00:00",
    "2025-09-17T18:00:00+00:00",
)
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Bulletin:
    """Typed evidence, whose status always refers to this specific claim, not a market direction."""

    claim: str
    source: str
    kind: str
    published: int | None
    received: int | None
    reviewed: int | None = None

    def __post_init__(self):
        channel = {
            "social": {"report", "dispute"},
            "repost": {"report", "dispute"},
            "central_bank": {"calendar", "document", "withdrawal"},
            "regulator": {"document", "withdrawal"},
            "issuer": {"document", "withdrawal"},
            "maintainer": {"document", "withdrawal"},
        }
        ds.check(self.kind in channel.get(self.source, set()), "unsupported evidence pair")
        ds.check(
            type(self.claim) is str
            and self.claim.isascii()
            and self.claim.isidentifier()
            and len(self.claim) < 80,
            "typed claim ID required",
        )
        for stamp in (self.published, self.received, self.reviewed):
            if stamp is not None:
                ds.check(type(stamp) is int and stamp > 0, "invalid bulletin timestamp")
        if self.reviewed is not None:
            ds.check(
                self.received is not None
                and self.published is not None
                and self.reviewed >= max(self.received, self.published),
                "review precedes observation",
            )


def context(items, claim, now):
    """No future revisions. Duplicate retweets cannot establish primary evidence."""
    ds.check(type(now) is int and now > 0, "bad as-of time")
    known = {x for x in items if x.claim == claim and x.received is not None and x.received <= now}
    checked = {x.kind for x in known if x.reviewed is not None and x.reviewed <= now}
    if "withdrawal" in checked:
        status = "withdrawn"
    elif "dispute" in {x.kind for x in known}:
        status = "disputed"
    elif "document" in checked:
        status = "primary_document_seen"
    elif "calendar" in checked:
        status = "scheduled_only"
    elif known:
        status = "unverified"
    else:
        status = "unseen"
    return dict(
        state=status,
        first_received=min((x.received for x in known), default=None),
        execution="none",
        direction=None,
    )


def release_url(instant):
    return (
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary"
        + instant.strftime("%Y%m%d")
        + "a.htm"
    )


def windows(panel, start, at, rules):
    """A descriptive reaction only. Instantaneous information was not available through a live news feed."""
    ds.check(
        at.tzinfo is not None and start.tzinfo is not None and not at.second and not at.microsecond,
        "exact UTC minute required",
    )
    rows = []
    for shift in (-7, 0, 7):
        anchor = at + timedelta(days=shift)
        elapsed = (anchor - start).total_seconds()
        ds.check(elapsed % 60 == 0, "misaligned calendar")
        index = int(elapsed // 60)
        r = events.reaction(panel, index, rules)
        btc = panel["BTCUSDT"]
        changes = (btc[index : index + 5] / btc[index - 1] - 1.0) * 10000
        # Use five **closes**, not intrabar highs/lows or quotes assumed to be fillable.
        rows.append(
            dict(
                shift=shift,
                at=anchor.isoformat(),
                btc5=r["btc_5bp"],
                max_abs5=float(np.abs(changes).max()),
                min5=float(changes.min()),
                drops5=int(sum((a[index : index + 5] <= a[index - 1] * 0.995).any() for a in panel.values())),
                breadth30=r["first_broad_selloff"],
                jumps30=r["jump_symbols"],
            )
        )
    return dict(time=at.isoformat(), release=release_url(at), rows=rows)


def summarize(rows):
    return dict(
        windows=len(rows),
        up=sum(r["btc5"] > 0 for r in rows),
        down=sum(r["btc5"] < 0 for r in rows),
        abs_btc5_median=float(np.median([abs(r["btc5"]) for r in rows])),
        max_abs5_median=float(np.median([r["max_abs5"] for r in rows])),
        broad_windows=sum(r["breadth30"] is not None for r in rows),
        drops=sum(r["drops5"] for r in rows),
    )


def analysis():
    rules = secondary(ds.plan())["shocks"]
    spec = data.plan()
    series = {a: [] for a in spec["assets"]}
    sources = [(data.ROOT, data.TEST_MANIFEST), (equal.ROOT, equal.ARCHIVES), (timing.ROOT, timing.ARCHIVES)]
    for quarter, (root, digest) in enumerate(sources):
        manifest = root / "archives.json"
        ds.check(ds.digest(manifest) == digest, "event data not verified")
        entries = {x["url"]: x for x in json.loads(manifest.read_bytes())}
        for m in range(quarter * 3 + 1, quarter * 3 + 4):
            month = f"2025-{m:02d}"
            for sym in spec["assets"]:
                url = data.archive_url(sym, month)
                series[sym].append(data.series(root / "public" / url.split("/")[-1], entries[url], month))
    panel = {a: np.concatenate(v) for a, v in series.items()}
    results = [windows(panel, START, datetime.fromisoformat(instant), rules) for instant in DATES]
    main = [e["rows"][1] for e in results]
    controls = [r for e in results for r in e["rows"] if r["shift"]]
    return dict(
        calendar=CALENDAR,
        calendar_published_date="2024-08-09",
        release_clock="14:00 US Eastern",
        references=dict(unauthorized_post=SEC, maintainer_notice=CORE),
        scope="retrospective_only_no_trades_no_live_news",
        n_assets=len(panel),
        manifest=[h for _, h in sources],
        release=results,
        on_date=summarize(main),
        matched_controls=summarize(controls),
    )


if __name__ == "__main__":
    import argparse

    arg = argparse.ArgumentParser()
    arg.add_argument("--verify", action="store_true")
    args = arg.parse_args()
    result = analysis()
    path = ds.ROOT / "scheduled-windows.json"
    if args.verify:
        ds.check(ds.encode(result) == path.read_bytes(), "event replay mismatch")
    else:
        ds.save(path, result)
    print(result["on_date"], result["matched_controls"], ds.digest(path))
