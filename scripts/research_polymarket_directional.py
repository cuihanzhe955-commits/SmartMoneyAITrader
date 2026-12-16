"""BTC five-minute directional research. No exchange execution or account access."""
from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import TextIOWrapper
from pathlib import Path
from statistics import fmean, pstdev

from scripts.research_polymarket_l2_replay import ONE, ZERO, ladder


@dataclass(frozen=True)
class Bar:
    close: float
    volume: float
    taker_buy: float


@dataclass(frozen=True)
class Policy:
    latency_ms: int
    max_age_ms: int
    shares: Decimal
    fee: Decimal
    slippage_bps: int
    edge: Decimal


def spot_bars(path: Path, day: str) -> dict[int, Bar]:
    origin = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
    with zipfile.ZipFile(path) as archive:
        files = archive.namelist()
        if len(files) != 1 or not files[0].endswith(".csv"):
            raise ValueError("Unexpected Binance ZIP members")
        result = {}
        with archive.open(files[0]) as stream:
            for index, row in enumerate(csv.reader(TextIOWrapper(stream, encoding="ascii"))):
                opened = origin + index
                close, total, buys = float(row[4]), float(row[5]), float(row[9])
                if (int(row[0]) != opened * 1_000_000 or
                    int(row[6]) != (opened + 1) * 1_000_000 - 1 or
                    not all(math.isfinite(v) for v in (close, total, buys)) or
                    close <= 0 or not 0 <= buys <= total + 1e-9):
                    raise ValueError(f"Invalid BTCUSDT 1s bar at {opened}")
                result[opened] = Bar(close, total, min(buys, total))
    if len(result) != 86400:
        raise ValueError(f"Incomplete spot day {day}")
    return result


def spot_features(bars: dict[int, Bar], start: int, offset: int, delay: int) -> tuple | None:
    # The bar is usable at its end plus delay, not at its opening timestamp.
    cut = start + offset - delay
    try:
        recent = [bars[second] for second in range(cut - 241, cut)]
        strike_proxy = [bars[second] for second in range(start - 60, start)] if offset > 0 else []
    except KeyError:
        return None
    prices = [math.log(bar.close) for bar in recent]
    volatility = max(pstdev(b - a for a, b in zip(prices[-121:-1], prices[-120:])), 0.000005)

    def move(seconds: int) -> float:
        return (prices[-1] - prices[-1-seconds]) / (volatility * math.sqrt(seconds))

    def flow(seconds: int) -> float:
        tail = recent[-seconds:]
        volume = sum(row.volume for row in tail)
        return sum(2 * row.taker_buy - row.volume for row in tail) / volume if volume else 0.0

    tail = (move(15), move(60), move(240), flow(15), flow(60), math.log(volatility))
    if offset < 0:
        return tail
    gap = (fmean(prices[-15:]) - fmean(math.log(bar.close) for bar in strike_proxy))
    return (gap / (volatility * math.sqrt(90)),) + tail


@dataclass(frozen=True)
class Model:
    indices: tuple[int, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]

    def vector(self, features: tuple) -> tuple:
        return (1.0,) + tuple(
            max(-6.0, min(6.0, (features[index] - mean) / scale))
            for index, mean, scale in zip(self.indices, self.mean, self.scale)
        )

    def predict(self, features: tuple) -> float:
        vector = self.vector(features)
        value = max(-20.0, min(20.0, sum(a * b for a, b in zip(self.weights, vector))))
        return 1 / (1 + math.exp(-value))


def fit(examples: list[tuple], indices: tuple[int, ...]) -> Model:
    if len(examples) < 100 or set(label for _, label in examples) != {0, 1}:
        raise ValueError("Training set needs at least 100 examples and both outcomes")
    cols = [[row[index] for row, _ in examples] for index in indices]
    means = tuple(fmean(col) for col in cols)
    scales = tuple(max(pstdev(col), 1e-8) for col in cols)
    weights = [0.0] * (len(indices) + 1)
    base = Model(indices, means, scales, tuple(weights))
    rows = [(base.vector(row), label) for row, label in examples]
    for _ in range(360):
        grad = [0.0] * len(weights)
        for row, label in rows:
            logit = sum(a * b for a, b in zip(weights, row))
            residual = 1 / (1 + math.exp(-max(-40.0, min(40.0, logit)))) - label
            for i, value in enumerate(row):
                grad[i] += residual * value
        for i in range(len(weights)):
            weights[i] -= 0.2 * (grad[i] / len(rows) + (0.03 * weights[i] if i else 0.0))
    return Model(indices, means, scales, tuple(weights))


def prediction_stats(data: list[tuple[float, int]]) -> dict:
    count = len(data)
    if not count:
        return {"n": 0}
    return {
        "n": count,
        "accuracy": fmean((p >= 0.5) == y for p, y in data),
        "brier": fmean((p - y) ** 2 for p, y in data),
        "log_loss": -fmean(math.log(max(1e-12, p if y else 1 - p)) for p, y in data),
    }


def visible(frame: dict | None, target: int, max_age_ms: int) -> tuple | None:
    if not frame or frame["valid"] is not True:
        return None
    limit = 1_000 * max_age_ms
    event_age, receipt_age = (target - frame[k] for k in ("event_us", "receive_us"))
    if not (0 <= event_age <= limit and 0 <= receipt_age <= limit):
        return None
    bids = ladder(*frame["bids"], ascending=False)
    asks = ladder(*frame["asks"], ascending=True)
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        return None
    return bids, asks


def walk(asks: tuple, probability: Decimal, policy: Policy) -> dict | None:
    remaining = policy.shares
    levels = []
    for price, size in asks:
        fee = policy.fee * price * (ONE - price)
        slip = price * policy.slippage_bps / 10_000
        if probability - price - fee - slip < policy.edge:
            break
        quantity = min(size, remaining)
        levels.append((price, quantity, quantity * fee, quantity * slip))
        remaining -= quantity
        if remaining == ZERO:
            gross = sum((p * qty for p, qty, _, _ in levels), ZERO)
            fees = sum((entry[2] for entry in levels), ZERO)
            slippage = sum((entry[3] for entry in levels), ZERO)
            return {
                "gross": gross, "fee": fees, "slippage": slippage,
                "book_walk": gross - policy.shares * asks[0][0],
                "cost": gross + fees + slippage,
                "expected_net": probability * policy.shares - gross - fees - slippage,
                "limit": levels[-1][0], "levels": levels,
            }
    return None


def select(decision: dict, decision_us: int, probability: float, policy: Policy) -> tuple:
    # Use both outcomes at the same decision clock. A single selected side gets the only attempt.
    p = Decimal(str(probability))
    candidates = []
    for side, win_prob in (("Up", p), ("Down", ONE - p)):
        book = visible(decision.get(side), decision_us, policy.max_age_ms)
        if book is None:
            return None, "unavailable_decision_book"
        budget = walk(book[1], win_prob, policy)
        if budget:
            candidates.append((side, win_prob, budget))
    if not candidates:
        return None, "no_after_cost_edge_at_decision"
    return max(candidates, key=lambda candidate: candidate[2]["expected_net"]), None


def simulate_entry(clocks: dict, decision_us: int, probability: float, policy: Policy) -> tuple:
    selected, reason = select(clocks.get("0", {}), decision_us, probability, policy)
    if selected is None:
        return None, reason
    side, win_prob, budget = selected
    arrival_us = decision_us + policy.latency_ms * 1000
    book = visible(clocks.get(str(policy.latency_ms), {}).get(side), arrival_us, policy.max_age_ms)
    if book is None:
        return None, "unavailable_arrival_book"
    capped = tuple((p, size) for p, size in book[1] if p <= budget["limit"])
    executed = walk(capped, win_prob, policy)
    if not executed:
        return None, "arrival_lost_full_depth_at_limit"
    return {"side": side, "probability": win_prob, "decision_limit": budget["limit"],
            "decision_expected_net": budget["expected_net"], "arrival_us": arrival_us,
            "frame_event_us": clocks[str(policy.latency_ms)][side]["event_us"],
            "frame_receive_us": clocks[str(policy.latency_ms)][side]["receive_us"],
            **executed}, "full_simulated"


def quoted_probability(decision: dict, target_us: int, policy: Policy) -> float | None:
    mids = []
    for side in ("Up", "Down"):
        book = visible(decision.get(side), target_us, policy.max_age_ms)
        if not book:
            return None
        bids, asks = book
        mids.append((bids[0][0] + asks[0][0]) / 2)
    return float(mids[0] / sum(mids))


def ledger(fills: list[dict], bank: Decimal = Decimal(1000)) -> dict:
    if len({row["start"] for row in fills}) != len(fills):
        raise ValueError("One simulated entry per market")
    if any(row["arrival_us"] >= row["resolved_us"] for row in fills):
        raise ValueError("Settlement must follow the simulated entry")
    cash = bank
    attributed_equity = bank
    cash_peak = bank
    equity_peak = bank
    cash_dd = equity_dd = cash_floor = ZERO
    active = {}
    events = sorted(
        event for index, row in enumerate(fills)
        for event in ((row["arrival_us"], 1, index), (row["resolved_us"], 0, index))
    )
    for _, kind, index in events:
        row = fills[index]
        if kind:
            if row["cost"] > cash:
                raise ValueError("Paper budget exceeded")
            cash -= row["cost"]
            active[index] = row["cost"]
        else:
            cash += row["payout"]
            attributed_equity += row["payout"] - active.pop(index)
        cash_peak = max(cash_peak, cash)
        equity_peak = max(equity_peak, attributed_equity)
        cash_dd = max(cash_dd, (cash_peak - cash) / cash_peak)
        equity_dd = max(equity_dd, (equity_peak - attributed_equity) / equity_peak)
        cash_floor = max(cash_floor, (equity_peak - cash) / equity_peak)
    if active or cash != attributed_equity:
        raise ValueError("Paper ledger does not reconcile")
    return {
        "fills": len(fills), "wins": sum(row["payout"] > 0 for row in fills),
        "net": cash - bank, "ending_cash": cash,
        "fee": sum((row["fee"] for row in fills), ZERO),
        "slippage": sum((row["slippage"] for row in fills), ZERO),
        "book_walk": sum((row["book_walk"] for row in fills), ZERO),
        "expected_net": sum((row["expected_net"] for row in fills), ZERO),
        "settled_drawdown_pct": 100 * equity_dd, "cash_drawdown_pct": 100 * cash_dd,
        "cash_floor_from_equity_peak_pct": 100 * cash_floor,
    }


def observations(directory: Path, dates: list, markets: dict, configure: dict):
    for day in dates:
        previous = (datetime.fromisoformat(day).date() - timedelta(days=1)).isoformat()
        bars = spot_bars(directory / f"BTCUSDT-1s-{previous}.zip", previous)
        bars.update(spot_bars(directory / f"BTCUSDT-1s-{day}.zip", day))
        origin = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
        for start in range(origin, origin + 86400, 300):
            label = markets.get(str(start))
            early = spot_features(bars, start, -configure["decision_before_open_s"], configure["spot_delay_s"])
            late = spot_features(bars, start, configure["entry_after_open_s"], configure["spot_delay_s"])
            yield day, start, label, early, late


def train(directory: Path, configuration: dict, markets: dict) -> dict:
    early = []
    late = []
    for _, start, label, x_early, x_late in observations(directory, configuration["train_utc"], markets, configuration):
        if label and label["resolved_us"] >= (start + 300) * 1_000_000:
            if x_early:
                early.append((x_early, label["up"]))
            if x_late:
                late.append((x_late, label["up"]))
    return {
        "pre_open_spot": fit(early, tuple(range(6))),
        "spot_gap_volatility": fit(late, (0, 6)),
        "spot_gap_momentum_aggressor_flow": fit(late, tuple(range(7))),
    }


def evaluate_one(rows, checkpoints, models, configuration, stressed=False):
    edge = Decimal(configuration["min_probability_edge"])
    policy = Policy(
        configuration["stress_latency_ms" if stressed else "entry_latency_ms"],
        configuration["book_max_age_ms"], Decimal(configuration["stake_shares"]),
        Decimal(configuration["stress_fee_coefficient" if stressed else "fee_coefficient"]),
        configuration["stress_slippage_bps" if stressed else "slippage_bps"], edge,
    )
    market_counts = Counter()
    scores = {key: [] for key in ["pre_open_spot", "chance", "market_common", "chance_common",
                                  *[name + s for name in models if name != "pre_open_spot"
                                    for s in ("", "_common")]]}
    fills = {name: [] for name in models if name != "pre_open_spot"}
    reasons = {name: Counter() for name in fills}
    for day, start, label, early, late in rows:
        market_counts["scheduled"] += 1
        target = (start + configuration["entry_after_open_s"]) * 1_000_000
        clocks = checkpoints.get(str(start), {})
        if not label or label["resolved_us"] < (start + 300) * 1_000_000:
            market_counts["missing_or_invalid_resolution"] += 1
            continue
        y = label["up"]
        if early is not None:
            scores["pre_open_spot"].append((models["pre_open_spot"].predict(early), y))
        if late is None:
            market_counts["missing_spot"] += 1
            continue
        scores["chance"].append((0.5, y))
        market = quoted_probability(clocks.get("0", {}), target, policy)
        if market is not None:
            scores["market_common"].append((market, y))
            scores["chance_common"].append((0.5, y))
        else:
            market_counts["missing_decision_book"] += 1
        for name in fills:
            probability = models[name].predict(late)
            scores[name].append((probability, y))
            if market is not None:
                scores[name + "_common"].append((probability, y))
            fill, reason = simulate_entry(clocks, target, probability, policy)
            reasons[name][reason] += 1
            if fill is not None:
                payout = policy.shares if (fill["side"] == "Up") == bool(y) else ZERO
                fills[name].append({"day": day, "start": start, "resolved_us": label["resolved_us"],
                                    "payout": payout, "net": payout - fill["cost"], **fill})
    return {
        "counts": market_counts,
        "scores": {name: prediction_stats(seq) for name, seq in scores.items()},
        "entry_reasons": reasons,
        "ledgers": {name: ledger(entries) for name, entries in fills.items()},
        "fills": fills,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=["train", "holdout", "forward"])
    parser.add_argument("--prediction-only", action="store_true",
                        help="Score independent predictions without estimating trading returns.")
    args = parser.parse_args()
    root = args.directory
    configuration = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if sorted(set(configuration["train_utc"] + configuration["holdout_utc"] +
                  configuration["sealed_forward_utc"])) != (
                  configuration["train_utc"] + configuration["holdout_utc"] +
                  configuration["sealed_forward_utc"]):
        raise ValueError("Date splits must be unique and strictly chronological")
    if args.action == "train":
        if args.prediction_only:
            raise ValueError("--prediction-only is available for historical evaluations")
        cutoff = int(datetime.fromisoformat(configuration["holdout_utc"][0])
                     .replace(tzinfo=timezone.utc).timestamp()) * 1_000_000
        training_labels = json.loads((root / "labels-train.json").read_text(encoding="utf-8"))
        markets = {key: label for key, label in training_labels.items() if label["resolved_us"] < cutoff}
        output = {name: vars(model) for name, model in train(root, configuration, markets).items()}
        path = root / "frozen-models.json"
        if path.exists():
            raise FileExistsError("Frozen model already exists")
    else:
        cohort = configuration["holdout_utc" if args.action == "holdout" else "sealed_forward_utc"]
        suffix = "-prediction-only" if args.prediction_only else ""
        path = root / f"{args.action}{suffix}-report.json"
        models = {name: Model(**kwargs) for name, kwargs in json.loads(
            (root / "frozen-models.json").read_text(encoding="utf-8")).items()}
        all_rows, checkpoints = [], {}
        for day in cohort:
            market_file = root / f"{day}-labels.json"
            markets = json.loads(market_file.read_text(encoding="utf-8"))
            if not args.prediction_only:
                checkpoints.update(json.loads((root / f"{day}-books.json").read_text(encoding="utf-8"),
                                              parse_float=Decimal))
            all_rows.extend(observations(root, [day], markets, configuration))
        output = {}
        for case in ("base", "stress"):
            stressed = case == "stress"
            output[case] = {
                "cohort": evaluate_one(all_rows, checkpoints, models, configuration, stressed),
                "by_day": {day: evaluate_one(
                    [r for r in all_rows if r[0] == day], checkpoints, models, configuration, stressed)
                    for day in cohort},
            }
    if args.prediction_only:
        output = {"basis": "prediction_only_no_quote_evidence", "cohort": output["base"]["cohort"]["scores"],
                  "by_day": {day: row["scores"] for day, row in output["base"]["by_day"].items()}}
    path.write_text(json.dumps(output, default=str, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
