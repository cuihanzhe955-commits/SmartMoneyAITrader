"""Offline, predeclared rule strategy comparisons through the paper scanner."""

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache, partial
from io import TextIOWrapper
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from challenge import manager
from events.store import Store
from market.feeds import SYMBOLS, bar, history
from strategy.rules import analyze
from terminal.config import Session

MINUTE = 60
DAY = 86400
FIXTURE = "2024-08-05"
FIXTURE_NAV = 943.8943549007662
DRAWDOWN_LIMIT_PCT = 8.0
BLOCKS = ("2024-06-06", "2024-11-18", "2024-12-12")
ARMS = {
    "baseline": {},
    "cost_only": {"cost_multiple": 1.5},
    "confirmation_only": {"confirm_bars": 2},
    "combined": {"cost_multiple": 1.5, "confirm_bars": 2},
}
ENTRY_BLOCKS = ("2024-06-19", "2024-11-24", "2024-12-22")
ENTRY_CONTROL = "combined_control"
ENTRY_ARMS = {
    ENTRY_CONTROL: ARMS["combined"].copy(),
    "trend_alignment": dict(ARMS["combined"], trend_filter=True),
    "volume_breakout": dict(ARMS["combined"], breakout_filter=True),
    "both_filters": dict(ARMS["combined"], trend_filter=True, breakout_filter=True),
}
EXIT_BLOCKS = ("2024-06-25", "2024-11-03", "2024-12-27")
EXIT_CONTROL = "breakout_control"
BREAKOUT_OPTIONS = ENTRY_ARMS["volume_breakout"]
EXIT_ARMS = {
    EXIT_CONTROL: BREAKOUT_OPTIONS.copy(),
    "soft_exit_grace": dict(BREAKOUT_OPTIONS, min_soft_hold_minutes=15),
    "same_symbol_cooldown": dict(BREAKOUT_OPTIONS, same_symbol_cooldown_minutes=15),
    "both_exit_rules": dict(BREAKOUT_OPTIONS, min_soft_hold_minutes=15, same_symbol_cooldown_minutes=15),
}
REGIME_BLOCKS = ("2024-06-11", "2024-11-13", "2024-12-17")
REGIME_CONTROL = "breakout_cooldown_control"
REGIME_COMMIT_BATCH_MINUTES = 60
BREAKOUT_COOLDOWN_OPTIONS = EXIT_ARMS["same_symbol_cooldown"]
REGIME_ARMS = {
    REGIME_CONTROL: BREAKOUT_COOLDOWN_OPTIONS.copy(),
    "higher_timeframe": dict(BREAKOUT_COOLDOWN_OPTIONS, higher_timeframe_filter=True),
    "retest_confirmation": dict(BREAKOUT_COOLDOWN_OPTIONS, retest_filter=True),
    "both_filters": dict(
        BREAKOUT_COOLDOWN_OPTIONS, higher_timeframe_filter=True, retest_filter=True,
    ),
}
DEFAULT_MARKET = ROOT / "artifacts" / "dec01-profitability" / "market"
OUTPUT = ROOT / "artifacts" / "dec08-rule-turnover"
ENTRY_OUTPUT = ROOT / "artifacts" / "dec08-entry-quality"
EXIT_OUTPUT = ROOT / "artifacts" / "dec08-exit-quality"
REGIME_OUTPUT = ROOT / "artifacts" / "dec08-regime-retest"
CONTROL_CHECK_DAY = BLOCKS[0]
CONTROL_REFERENCE = OUTPUT / "evaluation-axrt6vri" / "results.json"
EXIT_REFERENCE = ENTRY_OUTPUT / "evaluation-rark29ok" / "results.json"
REGIME_REFERENCE = EXIT_OUTPUT / "evaluation-to31axws" / "results.json"
INITIAL_RESEARCH_DAYS = ("2024-06-02", FIXTURE, "2024-11-11", "2024-12-05")


def prohibit_network():
    def guard(event, _args):
        if event.startswith("socket."):
            raise RuntimeError("Rule turnover replay is offline")

    sys.addaudithook(guard)


def utc(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


def settings():
    return Session(consent=True, execution="paper", product="spot", source="history",
                   profile="normal", capital=1000.0, speed=3600, settlement="close",
                   loss_limit=90, breaker=50, engine="rules").settings()


def date_blocks(first_days):
    return {first: [str(date.fromisoformat(first) + timedelta(days=i)) for i in range(4)]
            for first in first_days}


def assert_novel_windows(blocks, earlier_blocks):
    prior_days = set(INITIAL_RESEARCH_DAYS)
    for cohort in earlier_blocks:
        for days in date_blocks(cohort).values():
            prior_days.update(days)
    warmup = 239 * MINUTE
    prior_spans = [(utc(day) - warmup, utc(day) + DAY, day) for day in prior_days]
    for days in blocks.values():
        for day in days:
            start, end = utc(day) - warmup, utc(day) + DAY
            for left, right, previous_day in prior_spans:
                if start <= right and left <= end:
                    raise ValueError(f"Evaluation window {day} overlaps previously evaluated window {previous_day}")
    return sorted(prior_days)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(market_dir, fixture_only, months):
    expected = {}
    for line in (ROOT / "data" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, file = line.split()
        expected[ROOT / "data" / file] = checksum
    if not fixture_only:
        manifest = json.loads((market_dir / "data-manifest.json").read_text(encoding="utf-8"))
        urls = {source["url"]: source["sha256"] for source in manifest}
        for month in months:
            for symbol in SYMBOLS:
                ticker = symbol + "USDT"
                name = f"{ticker}-1m-{month}.zip"
                url = f"https://data.binance.vision/data/spot/monthly/klines/{ticker}/1m/{name}"
                expected[market_dir / name] = urls[url]
    verified = {}
    for path, checksum in expected.items():
        if sha256(path) != checksum:
            raise ValueError(f"Historical data checksum does not match: {path}")
        verified[str(path)] = checksum
    return verified


@lru_cache(maxsize=1)
def load_market(market_dir, month):
    rows = {}
    for symbol in SYMBOLS:
        if month is None:
            rows[symbol] = history(symbol)
            continue
        source = market_dir / f"{symbol}USDT-1m-{month}.zip"
        with zipfile.ZipFile(source) as archive:
            (member,) = archive.namelist()
            with archive.open(member) as stream:
                rows[symbol] = [bar(row) for row in csv.reader(TextIOWrapper(stream, encoding="utf-8"))]
    timeline = [row[0] for row in rows[SYMBOLS[0]]]
    if (not timeline or any(b - a != MINUTE for a, b in zip(timeline, timeline[1:]))
            or any([row[0] for row in other] != timeline for other in rows.values())):
        raise ValueError("Market candles are missing, duplicated, or misaligned")
    return timeline, rows


def candle_window(timeline, rows, timestamp):
    end = bisect_right(timeline, timestamp)
    if end < 240 or timeline[end - 1] != timestamp:
        raise ValueError("Missing closed candle or fewer than 240 warm-up bars")
    return {symbol: series[end - 240:end] for symbol, series in rows.items()}


def buy_and_hold(timeline, rows, start, end, cfg):
    capital = cfg["capital"]
    fee = cfg["fee"] / 100
    first = start + MINUTE
    before = {s: analyze(c, first, cfg) for s, c in candle_window(timeline, rows, first).items()}
    after = {s: analyze(c, end, cfg) for s, c in candle_window(timeline, rows, end).items()}
    quantities = {s: capital / len(rows) / (m["price"] * (1 + m["slip"]) * (1 + fee))
                  for s, m in before.items()}
    final = sum(quantities[s] * m["price"] * (1 - m["slip"]) * (1 - fee)
                for s, m in after.items())
    start_index = bisect_right(timeline, start) - 1
    end_index = bisect_right(timeline, end) - 1
    peak, drawdown = capital, 0.0
    for i in range(start_index + 1, end_index + 1):
        nav = final if i == end_index else sum(quantities[s] * series[i][4]
                                               for s, series in rows.items())
        peak = max(peak, nav)
        drawdown = max(drawdown, 100 * (1 - nav / peak))
    btc = rows["BTC"][start_index:end_index + 1]
    return {
        "btc_move_pct": 100 * (btc[-1][4] / btc[0][4] - 1),
        "btc_intraday_range_pct": 100 * (max(r[2] for r in btc) / min(r[3] for r in btc) - 1),
        "cash_return_pct": 0.0,
        "equal_weight_hold_net_pct": 100 * (final / capital - 1),
        "equal_weight_hold_drawdown_pct": drawdown,
    }


def close(a, b, detail):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{detail}: {a} != {b}")


@contextmanager
def temporary_store():
    with tempfile.TemporaryDirectory(prefix="smat-turnover-") as tmp:
        store = Store(Path(tmp) / "paper.db")
        with closing(store.db):
            yield store


def replay_arm(timeline, rows, start, end, options, *, trade_diagnostics=False,
               commit_batch_minutes=1):
    policy = None
    if options:
        from strategy.turnover import TurnoverPolicy

        policy = TurnoverPolicy(**options)
    cfg = settings()
    # Use the paper scanner without creating a Runtime or credential store.
    with temporary_store() as store:
        connection = store.db
        if (connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal"
                or connection.execute("PRAGMA synchronous").fetchone()[0] != 2):
            raise RuntimeError("Research replay requires the production WAL/FULL setup")
        with connection:
            state = manager.create(store, {}, validated=cfg)
            state.update(start=start, t=start, deadline=end, next_scan=start, revision=0, account_ref="paper")
            manager.action(store, state, "start")
        options = {} if policy is None else {"rule_policy": policy}
        batch_span = commit_batch_minutes * MINUTE
        for batch_start in range(start, end + 1, batch_span):
            with connection:
                for t in range(batch_start, min(batch_start + batch_span, end + MINUTE), MINUTE):
                    manager.scan(store, state, t, candle_window(timeline, rows, t), manage=t < end, **options)
                    if not state["feed_valid"]:
                        raise ValueError(f"Invalid scanner data at {t}")
                    if t == end:
                        manager.finish(store, state)
        if (state["lifecycle_status"] != "COMPLETED" or state["positions"]
                or state["pending"] or state.get("paper_pending")):
            raise ValueError("Replay did not close all positions and orders")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Research paper database failed integrity check")
        cid = state["id"]
        (report_row,) = store.entries("reports", cid)
        report = report_row["data"]
        fills = list(reversed(store.entries("fills", cid)))
        marks = list(reversed(store.entries("portfolio_snapshots", cid)))
        market_times = [row["t"] for row in reversed(store.entries("market_snapshots", cid))]
        expected = list(range(start, end + 1, MINUTE))
        if market_times != expected or sorted({row["t"] for row in marks}) != expected:
            raise ValueError("Research replay did not advance exactly once per closed minute")
        result = reconcile(state, report, fills, marks, policy, len(market_times))
        if trade_diagnostics:
            result["trade_diagnostics"] = describe_round_trips(fills)
        return result


def describe_round_trips(fills):
    openings, last_sale = {}, {}
    holding_seconds = Counter()
    reentries = {"count": 0, "net_usdt": 0.0}
    exits = defaultdict(lambda: {"count": 0, "gross_usdt": 0.0, "fees_usdt": 0.0,
                                 "slippage_usdt": 0.0, "net_usdt": 0.0})
    for row in fills:
        symbol, timestamp = row["symbol"], row["t"]
        data = row["data"]
        if row["kind"] == "BUY":
            openings[symbol] = row
            continue
        buy = openings.pop(symbol)
        buy_data = buy["data"]
        holding_seconds[data["held"]] += 1
        exit_stats = exits[data["reason"]]
        exit_stats["count"] += 1
        exit_stats["gross_usdt"] += (data["reference"] - buy_data["reference"]) * data["qty"]
        exit_stats["fees_usdt"] += data["fee"] + buy_data["fee"]
        exit_stats["slippage_usdt"] += data["slippage"] + buy_data["slippage"]
        exit_stats["net_usdt"] += data["pnl"]
        if symbol in last_sale and 0 <= buy["t"] - last_sale[symbol] <= 15 * MINUTE:
            reentries["count"] += 1
            reentries["net_usdt"] += data["pnl"]
        last_sale[symbol] = timestamp
    return {"holding_seconds": dict(holding_seconds), "exit_reasons": dict(exits),
            "same_symbol_reentry_within_15m": reentries}


def reconcile(state, report, fills, marks, policy, minutes):
    capital = state["config"]["capital"]
    balance, gross, fees, slippage = capital, 0.0, 0.0, 0.0
    peak, drawdown = capital, 0.0
    positions = {}
    sell_pnl = 0.0
    duration = []
    exit_stats = defaultdict(lambda: {"count": 0, "net_usdt": 0.0})
    for row in fills:
        data = row["data"]
        symbol = row["symbol"]
        if row["kind"] == "BUY":
            if symbol in positions:
                raise ValueError(f"Duplicate open paper position: {symbol}")
            positions[symbol] = data["qty"]
            sign = -1
        else:
            close(positions.pop(symbol), data["qty"], "Closed quantity")
            sign = 1
            sell_pnl += data["pnl"]
            duration.append(data["held"])
            reason = exit_stats[data["reason"]]
            reason["count"] += 1
            reason["net_usdt"] += data["pnl"]
        balance += sign * data["nominal"] - data["fee"]
        gross += sign * data["reference"] * data["qty"]
        fees += data["fee"]
        slippage += data["slippage"]
        close(balance, data["cash"], "Fill cash")
    for row in marks:
        nav = row["data"]["nav"]
        peak = max(peak, nav)
        drawdown = max(drawdown, 100 * (1 - nav / peak))
    # The scanner also updates its running peak at the pre-fill mark. The
    # stored per-snapshot drawdown includes that peak, while NAV alone cannot
    # always reconstruct it after costs have already been booked.
    production_drawdown = max(row["data"]["dd"] for row in marks)
    if positions:
        raise ValueError("Matched paper fill ledger still contains open positions")
    net = report["nav"] - capital
    close(balance, report["nav"], "NAV cash")
    close(gross - fees - slippage, net, "Gross, cost, and net identity")
    close(sell_pnl, net, "Sum of realized trade P&L")
    close(fees, report["fees"], "Report fees")
    close(slippage, report["slippage"], "Report slippage")
    close(production_drawdown, report["max_drawdown"], "Report drawdown")
    if drawdown > production_drawdown + 1e-7:
        raise ValueError("Post-fill mark drawdown exceeds the scanner drawdown")
    return {
        "nav": report["nav"], "net_usdt": net, "net_return_pct": 100 * net / capital,
        "max_drawdown_pct": production_drawdown, "post_fill_mark_drawdown_pct": drawdown,
        "gross_at_reference_usdt": gross,
        "fee_usdt": fees, "slippage_usdt": slippage, "total_cost_usdt": fees + slippage,
        "fixed_ledger_cost_stress_125pct_net_usdt": gross - 1.25 * (fees + slippage),
        "fills": len(fills), "closed_trades": len(duration),
        "median_holding_minutes": median(duration) / MINUTE if duration else None,
        "fill_sources": dict(Counter(row["data"].get("source", "unmarked") for row in fills)),
        "exit_reasons": dict(exit_stats), "risk_rejections": report["rejections"],
        "policy_funnel": policy.metrics() if policy else {},
        "market_minutes": minutes, "integrity_check": "ok", "ledger_reconciled": True,
    }


def run_day(job, *, trade_diagnostics=False, commit_batch_minutes=1):
    market_dir, day, arms = job
    start = utc(day)
    end = start + DAY
    timeline, rows = load_market(market_dir, None if day == FIXTURE else day[:7])
    market = buy_and_hold(timeline, rows, start, end, settings())
    result = {"utc_day": day, "market": market, "arms": {}}
    for arm, options in arms.items():
        try:
            m = replay_arm(timeline, rows, start, end, options,
                           trade_diagnostics=trade_diagnostics,
                           commit_batch_minutes=commit_batch_minutes)
        except ValueError as error:
            raise ValueError(f"{day} {arm}: {error}") from error
        result["arms"][arm] = m
        print(f"{day} {arm} net={m['net_return_pct']:+.4f}% "
              f"drawdown={m['max_drawdown_pct']:.4f}% fills={m['fills']}", flush=True)
    if day == FIXTURE:
        base = result["arms"]["baseline"]
        if base["fills"] != 272 or base["market_minutes"] != 1441:
            raise ValueError("Original fixture fill count or minute count changed")
        close(base["nav"], FIXTURE_NAV, "Original fixture NAV")
    return result


def check_control(market_dir, reference, *, day, archived_arm, replay_arm_name, options,
                  trade_diagnostics=False, commit_batch_minutes=1):
    archived = json.loads(reference.read_text(encoding="utf-8"))
    saved, = (window["arms"][archived_arm] for window in archived["windows"]
              if window["utc_day"] == day)
    replay = run_day((market_dir, day, {replay_arm_name: options}),
                     trade_diagnostics=trade_diagnostics,
                     commit_batch_minutes=commit_batch_minutes)
    actual = json.loads(json.dumps(replay["arms"][replay_arm_name], allow_nan=False))
    if saved != actual:
        keys = sorted(key for key in saved.keys() | actual.keys() if saved.get(key) != actual.get(key))
        raise ValueError(f"Archived {archived_arm} control changed for {day}: {', '.join(keys)}")
    return {"utc_day": day, "saved_results_sha256": sha256(reference),
            "all_saved_ledger_metrics_matched": True, "matched_fields": sorted(saved),
            "replay": replay}


def summarize_trade_diagnostics(metrics):
    holds = []
    exits = defaultdict(Counter)
    reentries = Counter()
    for result in metrics:
        diagnostics = result["trade_diagnostics"]
        for seconds, count in diagnostics["holding_seconds"].items():
            holds.extend([int(seconds)] * count)
        for reason, detail in diagnostics["exit_reasons"].items():
            exits[reason].update(detail)
        reentries.update(diagnostics["same_symbol_reentry_within_15m"])
    return {"median_holding_minutes": median(holds) / MINUTE if holds else None,
            "exit_reasons": {reason: dict(detail) for reason, detail in exits.items()},
            "same_symbol_reentry_within_15m": dict(reentries)}


def summarize(rows, blocks, arm_names, control):
    block_by_day = {day: first for first, days in blocks.items() for day in days}
    arms = {}
    for arm in arm_names:
        grouped = defaultdict(list)
        m = [row["arms"][arm] for row in rows]
        for row in rows:
            grouped[block_by_day[row["utc_day"]]].append(row["arms"][arm]["net_return_pct"])
        means = {first: mean(values) for first, values in grouped.items()}
        max_dd = max(v["max_drawdown_pct"] for v in m)
        positive_blocks = sum(v > 0 for v in means.values())
        return_mean = mean(v["net_return_pct"] for v in m)
        worst = min(rows, key=lambda r: r["arms"][arm]["net_return_pct"])
        arms[arm] = {
            "mean_daily_net_return_pct": return_mean, "max_daily_drawdown_pct": max_dd,
            "positive_days": sum(v["net_return_pct"] > 0 for v in m),
            "block_mean_net_return_pct": means, "positive_blocks": positive_blocks,
            "worst_day_utc": worst["utc_day"], "worst_day_net_pct": worst["arms"][arm]["net_return_pct"],
            "total_gross_at_reference_usdt": sum(v["gross_at_reference_usdt"] for v in m),
            "total_fees_usdt": sum(v["fee_usdt"] for v in m),
            "total_slippage_usdt": sum(v["slippage_usdt"] for v in m),
            "total_cost_usdt": sum(v["total_cost_usdt"] for v in m),
            "total_fills": sum(v["fills"] for v in m),
            "fixed_ledger_cost_stress_125pct_net_usdt": sum(v["fixed_ledger_cost_stress_125pct_net_usdt"] for v in m),
            "research_gate_passed": return_mean > 0 and positive_blocks >= 2 and max_dd <= DRAWDOWN_LIMIT_PCT,
        }
        if control in (ENTRY_CONTROL, EXIT_CONTROL, REGIME_CONTROL):
            funnel = Counter()
            for value in m:
                funnel.update(value["policy_funnel"])
            arms[arm]["total_policy_funnel"] = dict(funnel)
        if control in (EXIT_CONTROL, REGIME_CONTROL):
            arms[arm]["trade_diagnostics"] = summarize_trade_diagnostics(m)
    baseline = arms[control]
    for m in arms.values():
        m["mean_net_delta_vs_baseline_pp"] = m["mean_daily_net_return_pct"] - baseline["mean_daily_net_return_pct"]
        m["fill_change_vs_baseline_pct"] = (
            100 * (m["total_fills"] / baseline["total_fills"] - 1) if baseline["total_fills"] else None
        )
    return {
        "arms": arms,
        "cash_return_pct": 0.0,
        "equal_weight_hold_mean_net_pct": mean(r["market"]["equal_weight_hold_net_pct"] for r in rows),
        "equal_weight_hold_max_daily_drawdown_pct": max(r["market"]["equal_weight_hold_drawdown_pct"] for r in rows),
    }


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    experiments = {
        "turnover": (BLOCKS, ARMS, "baseline", OUTPUT),
        "entry-quality": (ENTRY_BLOCKS, ENTRY_ARMS, ENTRY_CONTROL, ENTRY_OUTPUT),
        "exit-quality": (EXIT_BLOCKS, EXIT_ARMS, EXIT_CONTROL, EXIT_OUTPUT),
        "regime-retest": (REGIME_BLOCKS, REGIME_ARMS, REGIME_CONTROL, REGIME_OUTPUT),
    }
    controls = {
        ENTRY_CONTROL: (CONTROL_CHECK_DAY, CONTROL_REFERENCE, "combined"),
        EXIT_CONTROL: (ENTRY_BLOCKS[0], EXIT_REFERENCE, "volume_breakout"),
        REGIME_CONTROL: (EXIT_BLOCKS[0], REGIME_REFERENCE, "same_symbol_cooldown"),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=tuple(experiments), default="turnover")
    parser.add_argument("--market-dir", type=Path, default=DEFAULT_MARKET,
                        help="Verified cached Binance monthly archives and their manifest")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--control-reference", type=Path,
                        help="Archived research results used to verify the selected experiment control")
    args = parser.parse_args()
    prohibit_network()
    market_dir = args.market_dir.resolve()
    first_days, arms, control, parent = experiments[args.experiment]
    entry_quality = control == ENTRY_CONTROL
    exit_quality = control == EXIT_CONTROL
    regime_quality = control == REGIME_CONTROL
    trade_diagnostics = exit_quality or regime_quality
    commit_batch_minutes = REGIME_COMMIT_BATCH_MINUTES if regime_quality else 1
    archived = controls.get(control)
    months = {first[:7] for first in first_days}
    if archived:
        control_day, reference, archived_arm = archived
        months.add(control_day[:7])
    input_shas = verify_inputs(market_dir, args.fixture_only, months)
    blocks = date_blocks(first_days)
    if exit_quality:
        prior_days = assert_novel_windows(blocks, (BLOCKS, ENTRY_BLOCKS))
    elif regime_quality:
        prior_days = assert_novel_windows(blocks, (BLOCKS, ENTRY_BLOCKS, EXIT_BLOCKS))
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="fixture-" if args.fixture_only else "evaluation-", dir=parent))
    plan = {
        "fixture_utc": FIXTURE, "fixture_excluded_from_aggregate": True,
        "blocks_utc": blocks, "symbols": SYMBOLS, "arms": arms, "config": settings(),
        "accounting": "Each 24-hour position ledger starts with the same capital; do not compound across windows.",
        "selection": "Fixed before evaluation; no optimization or candidate selection on these 12 days.",
        "drawdown": "The research gate uses the production peak, which includes pre-fill equity. A post-fill mark-only drawdown is reported separately.",
        "cost_stress": "Sensitivity of the fixed realized ledger at 125% of fees and slippage; no refit or new fills.",
        "benchmarks": "Uninvested cash and equal-weight spot bought at the first next minute close, sold at final close, with the same cost formula.",
        "research_gate": {"mean_daily_return_pct": "> 0", "positive_blocks": ">= 2 of 3",
                          "daily_drawdown_pct": f"<= {DRAWDOWN_LIMIT_PCT:g}"},
        "input_sha256": input_shas, "script_sha256": sha256(Path(__file__)),
        "fixture_only": args.fixture_only, "workers": args.workers,
    }
    if entry_quality:
        plan.update(experiment=args.experiment, control=control, control_check_utc=CONTROL_CHECK_DAY,
                    entry_filters={"trend_filter": "Positive fifteen-minute trend and EMA9 above EMA21",
                                   "breakout_filter": "Positive close breakout and relative volume at least 1.25"})
    if exit_quality:
        plan.update(experiment=args.experiment, control=control, control_check_utc=control_day,
                    prior_research_days_utc=prior_days, warmup_exclusion_minutes=239,
                    exit_filters={
                        "min_soft_hold_minutes": "Delay soft trend or momentum exits after a filled BUY",
                        "same_symbol_cooldown_minutes": "Delay the next entry signal after a filled SELL",
                    })
    if regime_quality:
        plan.update(
            experiment=args.experiment, control=control, control_check_utc=control_day,
            prior_research_days_utc=prior_days, warmup_exclusion_minutes=239,
            sqlite_research_transactions={
                "journal_mode": "WAL", "synchronous": "FULL",
                "max_sequential_minute_steps_per_commit": commit_batch_minutes,
                "scope": "Disposable regime-retest research database",
            },
            entry_filters={
                "higher_timeframe_filter": {
                    "input": "Last 12 fully closed UTC-aligned fifteen-minute closes",
                    "condition": "EMA4 above EMA12 and latest close above its value four bars ago",
                    "assessment": "At final entry",
                },
                "retest_filter": {
                    "setup": "Entry qualifying the control filters with its original breakout level",
                    "min_minutes_after_setup": 2, "max_minutes_after_setup": 12,
                    "level_band_pct": 0.20,
                    "confirmation": "Closed-bar low within the level band; close above original level",
                    "invalidation": "Close more than 0.20% below level or setup timeout",
                    "entry": "Existing candidate, two-minute buy confirmation, cost, cooldown, and risk checks",
                    "max_entry_signals_per_setup": 1,
                },
            },
        )
    print(f"ARTIFACTS {output}", flush=True)
    write_json(output / "plan.json", plan)
    fixture = run_day((market_dir, FIXTURE, {"baseline": {}}),
                      commit_batch_minutes=commit_batch_minutes)
    write_json(output / "fixture.json", fixture)
    if args.fixture_only:
        return
    if archived:
        check = check_control(market_dir, args.control_reference or reference,
                              day=control_day, archived_arm=archived_arm, replay_arm_name=control,
                              options=arms[control], trade_diagnostics=regime_quality,
                              commit_batch_minutes=commit_batch_minutes)
        write_json(output / "control-check.json", check)
    jobs = [(market_dir, day, arms) for days in blocks.values() for day in days]
    replay = partial(run_day, trade_diagnostics=trade_diagnostics,
                     commit_batch_minutes=commit_batch_minutes)
    if args.workers == 1:
        rows = list(map(replay, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=prohibit_network) as pool:
            rows = list(pool.map(replay, jobs))
    write_json(output / "results.json", {"windows": rows, "summary": summarize(rows, blocks, arms, control)})
    print(f"PASS {len(rows)} distinct windows, {len(rows) * len(arms)} paper ledgers", flush=True)


if __name__ == "__main__":
    main()
