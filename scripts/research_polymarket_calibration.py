"""Compare causal pre-open probability forecasts on an offline Polymarket cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

OFFSET = timedelta(minutes=1)
HORIZON = timedelta(minutes=5)
MAX_QUOTE_AGE_SEC = 60
DECISION_SECONDS_BEFORE_OPEN = (60, 45)
RULES = ("even_odds", "market_up", "halfway_to_even")
REQUIRED_COLUMNS = frozenset({
    "slug", "minutes_before", "open_time", "close_time", "snapshot_time",
    "price_up", "staleness_sec", "outcome",
})


@dataclass(frozen=True)
class Sample:
    day: date
    price: float
    up: bool


def utc(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("Timestamp has no time zone")
    return timestamp.astimezone(timezone.utc)


def collect(
    rows: csv.DictReader, decision_seconds_before_open: int = 60,
) -> tuple[list[Sample], Counter, Counter]:
    missing = REQUIRED_COLUMNS.difference(rows.fieldnames or ())
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(sorted(missing))}")
    if decision_seconds_before_open not in DECISION_SECONDS_BEFORE_OPEN:
        raise ValueError("Unsupported decision cutoff")
    delay = int(OFFSET.total_seconds()) - decision_seconds_before_open
    samples = []
    dates = Counter()
    counts = Counter()
    seen = set()
    for row in rows:
        counts["input_rows"] += 1
        try:
            offset = float(row["minutes_before"])
        except (ValueError, TypeError):
            counts["invalid_offset"] += 1
            continue
        if not math.isfinite(offset):
            counts["invalid_offset"] += 1
            continue
        if offset != 1:
            counts["other_offset"] += 1
            continue
        counts["target_rows"] += 1
        slug = (row["slug"] or "").strip()
        if not slug:
            counts["missing_slug"] += 1
            continue
        if slug in seen:
            raise ValueError(f"Duplicate one-minute snapshot: {slug}")
        seen.add(slug)
        try:
            opened = utc(row["open_time"])
            dates[opened.date()] += 1
            valid_window = (
                utc(row["close_time"]) == opened + HORIZON
                and utc(row["snapshot_time"]) == opened - OFFSET
            )
        except (ValueError, TypeError):
            valid_window = False
        if not valid_window:
            counts["invalid_market_window"] += 1
            continue
        try:
            quote_age = float(row["staleness_sec"]) + delay
        except (ValueError, TypeError):
            counts["invalid_quote_age"] += 1
            continue
        if not math.isfinite(quote_age):
            counts["invalid_quote_age"] += 1
            continue
        if quote_age < 0:
            counts["quote_after_cutoff"] += 1
            continue
        if quote_age > MAX_QUOTE_AGE_SEC:
            counts["stale_quote"] += 1
            continue
        try:
            price = float(row["price_up"])
        except (ValueError, TypeError):
            counts["invalid_price"] += 1
            continue
        if not 0 <= price <= 1:
            counts["invalid_price"] += 1
            continue
        outcome = (row["outcome"] or "").strip().lower()
        if outcome not in ("up", "down"):
            counts["unresolved_or_unknown_outcome"] += 1
            continue
        counts["eligible"] += 1
        samples.append(Sample(opened.date(), price, outcome == "up"))
    return samples, dates, counts


def scores(samples: list[Sample]) -> dict:
    results = {}
    for name in RULES:
        brier = []
        log_loss = []
        for sample in samples:
            probability = {
                "even_odds": 0.5,
                "market_up": sample.price,
                "halfway_to_even": (sample.price + 0.5) / 2,
            }[name]
            brier.append((probability - sample.up) ** 2)
            realized = probability if sample.up else 1 - probability
            log_loss.append(-math.log(max(1e-6, realized)))
        results[name] = {
            "brier": math.fsum(brier) / len(samples) if samples else None,
            "log_loss": math.fsum(log_loss) / len(samples) if samples else None,
        }
    return results


def cohort_report(samples: list[Sample], dates: Counter, period: list[date]) -> dict:
    period_days = set(period)
    cohort = [sample for sample in samples if sample.day in period_days]
    input_rows = sum(dates[day] for day in period)
    return {
        "from_utc_open_date": period[0].isoformat(),
        "through_utc_open_date": period[-1].isoformat(),
        "observed_utc_days": len(period),
        "target_rows_with_open_date": input_rows,
        "eligible": len(cohort),
        "coverage": len(cohort) / input_rows,
        "up_count": sum(sample.up for sample in cohort),
        "scores": scores(cohort),
    }


def evaluate(rows: csv.DictReader, decision_seconds_before_open: int = 60) -> dict:
    samples, dates, counts = collect(rows, decision_seconds_before_open)
    days = sorted(dates)
    if len(days) < 5:
        raise ValueError("At least five observed UTC opening dates are required")
    reference_end = len(days) * 3 // 5
    heldout_middle = (reference_end + len(days)) // 2
    return {
        "method": {
            "market_duration_seconds": int(HORIZON.total_seconds()),
            "snapshot_offset_seconds_before_open": int(OFFSET.total_seconds()),
            "decision_seconds_before_open": decision_seconds_before_open,
            "max_quote_age_seconds": MAX_QUOTE_AGE_SEC,
            "split": "First 60% of observed UTC opening dates, then two chronological holdouts",
            "trained_on_labels": False,
            "quote_is_executable": False,
            "log_loss_floor": 1e-6,
        },
        "counts": dict(counts),
        "overall_coverage": len(samples) / counts["target_rows"],
        "periods": {
            "reference": cohort_report(samples, dates, days[:reference_end]),
            "heldout_1": cohort_report(samples, dates, days[reference_end:heldout_middle]),
            "heldout_2": cohort_report(samples, dates, days[heldout_middle:]),
            "heldout_combined": cohort_report(samples, dates, days[reference_end:]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort_csv", type=Path)
    parser.add_argument(
        "--decision-seconds-before-open", type=int, choices=DECISION_SECONDS_BEFORE_OPEN, default=60,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.cohort_csv.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with args.cohort_csv.open(encoding="utf-8-sig", newline="") as source:
        report = evaluate(csv.DictReader(source), args.decision_seconds_before_open)
    report["input_sha256"] = digest
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(encoded)
    else:
        with args.output.open("x", encoding="utf-8") as target:
            target.write(encoded + "\n")


if __name__ == "__main__":
    main()
