"""Independently check the frozen offline signal and matched-rank books."""

import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import spot_amplitude_data as data

ARMS = ("old", "old_cal", "new_raw", "new")
RANKS = ("old_rank", "new_rank")
LEVELS = {"base": 0.0015, "stress": 0.003}
RESULT = "3e4b8e1c40c084315bd1b266d80850560040890d087102623031ecf8f389c5ef"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, context):
    require(actual.keys() == expected.keys(), f"{context}: fields differ")
    for key, value in actual.items():
        other = expected[key]
        equal = (
            abs(value - other) < 1e-8
            if isinstance(value, float) and isinstance(other, (int, float))
            else value == other
        )
        require(equal, f"{context}.{key}: {value!r} != {other!r}")


def settlement(prices, slip):
    entry = prices[0]
    qty = 25 / (1.001 * 1.0015 * entry)
    purchase = qty * entry * (1 + slip)
    sale = qty * prices * (1 - slip)
    spent = float(sum(purchase) * 1.001)
    marks = sale.sum(axis=1) * 0.999 - spent
    gross = float(sum(qty * (prices[-1] - entry)))
    fees = float((sum(purchase) + sum(sale[-1])) * 0.001)
    slippage = float(sum(qty * (entry + prices[-1])) * slip)
    return marks, {
        "spent": spent,
        "gross": gross,
        "fees": fees,
        "slippage": slippage,
        "net": float(marks[-1]),
    }


def replay(rows, level):
    cash = peak = 400.0
    drawdown = fee = gross = slip = 0.0
    weeks = defaultdict(float)
    tickets = 0
    for record, scenarios in rows:
        marks, p = scenarios[level]
        require(cash >= p["spent"], "cash below purchase cost")
        for mark in marks:
            equity = cash + float(mark)
            peak = max(peak, equity)
            drawdown = max(drawdown, 100 * (peak - equity) / peak)
        cash += p["net"]
        gross += p["gross"]
        fee += p["fees"]
        slip += p["slippage"]
        weeks[record["week"]] += p["net"]
        tickets += record["k"]
    net = cash - 400
    require(abs(net - (gross - fee - slip)) < 1e-8, "cash reconciliation")
    best = max(weeks, key=weeks.get) if weeks else None
    return {
        "tickets": tickets,
        "groups": len(rows),
        "cash": cash,
        "gross": gross,
        "fee": fee,
        "slip": slip,
        "net": net if tickets else None,
        "return_pct": net / 4 if tickets else None,
        "drawdown_pct": drawdown if tickets else None,
        "best_week": best,
        "weekly": dict(weeks),
        "without_best_week": net - weeks[best] if len(weeks) > 1 else None,
    }


def reconcile(books, summary):
    numbers = {}
    for arm, rows in books.items():
        reference = summary[arm] if arm in RANKS else summary[arm]["books"]["signal"]
        numbers[arm] = {}
        for level in LEVELS:
            expected = dict(reference[level])
            actual = replay(rows, level)
            compare(actual.pop("weekly"), expected.pop("weekly"), f"{arm}.{level}.weekly")
            compare(actual, expected, f"{arm}.{level}")
            numbers[arm][level] = {
                k: actual[k] for k in ("tickets", "groups", "cash", "net", "fee", "drawdown_pct")
            }
    return numbers


def audit():
    folder = data.ROOT / "history-confirmed"
    result_bytes = (folder / "result.json").read_bytes()
    require(sha256(result_bytes).hexdigest() == RESULT, "unrecognized sealed result")
    result, protocol = json.loads(result_bytes), data.protocol()
    seal = result["freeze"]
    require(seal == data.load_json(folder / "before.json")["freeze"], "commitment differs")
    require(
        seal["protocol"] == data.LOCK and seal["reference"] == protocol["old"], "protocol/reference differs"
    )
    sources = {"scoring": "study", "accounting": "eval", "training": "train", "data": "data"}
    files = {key: Path(__file__).with_name(f"spot_amplitude_{name}.py") for key, name in sources.items()}
    files.update(
        model=data.MODEL / "repeat-nine/model.json",
        archive=data.ROOT / "archives.json",
        ledger=folder / "cashflows.jsonl",
        vectors=folder / "vectors.npz",
    )
    for key, path in files.items():
        require(sha256(path.read_bytes()).hexdigest() == (seal | result)[key], f"{key} digest differs")
    assets = protocol["assets"]
    require(
        result["assets"] == assets and list(result["monthly"]) == protocol["reserve"],
        "study coverage differs",
    )
    rows = {}
    for line in files["ledger"].read_bytes().splitlines():
        record = json.loads(line)
        key = (record["arm"], record["when"])
        require(key not in rows, f"duplicate record: {key}")
        rows[key] = record
    with np.load(files["vectors"], allow_pickle=False) as saved:
        v = dict(saved)
    width = len(assets)
    threshold = (1.001 * 1.0015 / (0.999 * 0.9985) - 1) * 10_000
    flags = {arm: (v[arm + "_pred"] - v[arm + "_sd"] > threshold) & (v[arm + "_up"] > 0.5) for arm in ARMS}
    for arm, mask in flags.items():
        require(
            v[arm + "_flag"].dtype == np.bool_ and np.array_equal(mask, v[arm + "_flag"]),
            f"{arm} flags differ",
        )
    books = {arm: [] for arm in (*ARMS, *RANKS)}
    cursor = minutes = 0
    for month in protocol["reserve"]:
        month_start = datetime.fromisoformat(month + "-01").replace(tzinfo=UTC)
        prices = data.reserve_prices(month, seal["archive"])
        minutes += prices.size
        monthly = {arm: [] for arm in books}
        for i in range(960, len(prices) - 240, 240):
            decision = month_start + timedelta(minutes=i)
            start = decision + timedelta(minutes=1)
            span = slice(cursor, cursor + width)
            cursor += width
            path = prices[i : i + 241]
            target = (path[-1] / path[0] - 1) * 10_000
            require(
                np.array_equal(v["stamp"][span], [int(decision.timestamp()) * 1000] * width),
                f"{decision} grid",
            )
            require(np.allclose(target, v["target"][span], atol=1e-8, rtol=0), f"{decision} target")
            require(
                np.array_equal(np.any(path[1:] <= 0.995 * path[0], axis=0), v["drop"][span]),
                f"{decision} adverse",
            )
            masks = {arm: mask[span] for arm, mask in flags.items()}
            for arm in RANKS:
                points = v[arm[:-5] + "_pred"][span]
                masks[arm] = points == np.max(points)
            if any(masks[arm].sum() != 1 for arm in RANKS):
                for arm in RANKS:
                    masks[arm] = np.zeros(width, dtype=bool)
            for arm, mask in masks.items():
                if not mask.any():
                    continue
                record = rows.pop((arm, start.isoformat()))
                year, week, _ = start.isocalendar()
                require(
                    record["symbols"] == list(np.array(assets)[mask])
                    and record["k"] == int(mask.sum())
                    and record["end"] == (start + timedelta(hours=4)).isoformat()
                    and record["week"] == f"{year}-W{week:02d}",
                    f"{arm} {start} record metadata",
                )
                scenarios = {level: settlement(path[:, mask], slip) for level, slip in LEVELS.items()}
                for level, (_, parts) in scenarios.items():
                    compare(parts, record["values"]["signal"][level], f"{arm}.{start}.{level}")
                monthly[arm].append((record, scenarios))
                books[arm].append((record, scenarios))
        reconcile(monthly, result["monthly"][month])
    require(
        not rows and minutes == result["original_minutes"] and all(x.shape == (cursor,) for x in v.values()),
        "coverage counters",
    )
    return {
        "pass_": True,
        "months": len(protocol["reserve"]),
        "source_values": minutes,
        "decisions": cursor // width,
        "labels": cursor,
        "books": reconcile(books, result["total"]),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(audit(), separators=(",", ":"), allow_nan=False))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps({"pass_": False, "error": str(exc)}, separators=(",", ":")))
        raise SystemExit(1) from None
