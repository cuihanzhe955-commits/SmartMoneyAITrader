"""Observe one future BTC five-minute market with public GET only. Paper ledger only."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scripts.research_polymarket_directional import Bar, Model, Policy, simulate_entry, spot_features


GAMMA = "https://gamma-api.polymarket.com/markets"
BOOK = "https://clob.polymarket.com/book"
SPOT = "https://data-api.binance.vision/api/v3/klines"


def now_us() -> int:
    return time.time_ns() // 1000


def read_public(url, **parameters):
    request = Request(f"{url}?{urlencode(parameters)}", headers={"Cache-Control": "no-cache"})
    sent = now_us()
    with urlopen(request, timeout=5) as response:
        if response.geturl() != request.full_url:
            raise ValueError("Unexpected public data redirect")
        data = json.loads(response.read(4_000_000))
    return data, sent, now_us()


def identity(slug):
    rows, _, _ = read_public(GAMMA, slug=slug)
    if len(rows) != 1 or rows[0]["slug"] != slug:
        raise ValueError("Unverified market")
    market = rows[0]
    outcomes, tokens = map(json.loads, (market["outcomes"], market["clobTokenIds"]))
    if sorted(outcomes) != ["Down", "Up"] or len(set(tokens)) != 2 or len(tokens) != 2:
        raise ValueError("Expected distinct outcome token IDs")
    return market, dict(zip(outcomes, tokens))


def quote(token, condition):
    try:
        payload, sent, received = read_public(BOOK, token_id=token)
        if payload["asset_id"] != token or payload["market"] != condition:
            raise ValueError("CLOB returned an unrelated book")
        output = {"event_us": int(payload["timestamp"]) * 1000, "receive_us": received,
                  "request_us": sent, "valid": True}
        for side, reverse in (("bids", True), ("asks", False)):
            levels = sorted((Decimal(row["price"]), Decimal(row["size"]))
                            for row in payload[side])
            if reverse:
                levels.reverse()
            output[side] = [list(col) for col in zip(*levels)] if levels else [[], []]
        return output
    except HTTPError as error:
        return {"valid": False, "error": type(error).__name__, "http_status": error.code}
    except (URLError, ValueError, TimeoutError, KeyError) as error:
        return {"valid": False, "error": type(error).__name__}


def spot(start, target, lag):
    # Use public API as-at reception. Missing recent closes lead to a skipped window.
    end = target - lag
    rows, sent, received = read_public(SPOT, symbol="BTCUSDT", interval="1s",
                                       startTime=(end - 350) * 1000, endTime=end * 1000 - 1, limit=350)
    bars = {}
    for row in rows:
        opened = int(row[0]) // 1000
        if int(row[0]) != opened * 1000 or int(row[6]) != (opened + 1) * 1000 - 1:
            raise ValueError("Unexpected live kline clock")
        bars[opened] = Bar(float(row[4]), float(row[5]), float(row[9]))
    return spot_features(bars, start, target - start, lag), sent, received


def wait_until(target_us):
    delay = (target_us - now_us()) / 1_000_000
    if delay > 0:
        time.sleep(delay)


def snapshot(pool, tokens, market):
    jobs = {side: pool.submit(quote, token, market["conditionId"]) for side, token in tokens.items()}
    return {side: future.result() for side, future in jobs.items()}


def observe(root, start):
    settings = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    models = json.loads((root / "frozen-models.json").read_text(encoding="utf-8"))
    model = Model(**models[settings["primary"]])
    slug = f"btc-updown-5m-{start}"
    target = start + settings["entry_after_open_s"]
    t_us = target * 1_000_000
    output = {"mode": "public_quotes_paper_only", "slug": slug, "decision_us": t_us}
    if t_us - now_us() < 20_000_000:
        raise ValueError("Choose a window at least 20 seconds ahead")
    market, tokens = identity(slug)
    fee = market.get("feeSchedule") or {}
    if not market.get("acceptingOrders") or not market.get("feesEnabled") or fee.get("rate") is None:
        return output | {"status": "fee_or_market_unconfirmed"}
    output["public_fee_metadata"] = fee
    if str(fee.get("exponent")) not in ("1", "1.0") or Decimal(str(fee["rate"])) != Decimal(".05"):
        return output | {"status": "fee_formula_or_value_mismatch"}
    policy = Policy(settings["entry_latency_ms"], settings["book_max_age_ms"],
                    Decimal(settings["stake_shares"]), Decimal(str(fee["rate"])),
                    settings["slippage_bps"], Decimal(settings["min_probability_edge"]))
    lag = settings["spot_delay_s"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        wait_until(t_us - lag * 1_000_000)
        history = pool.submit(spot, start, target, lag)
        quotes = pool.submit(snapshot, pool, tokens, market)
        try:
            features, sent, received = history.result()
        except (URLError, ValueError, TimeoutError, KeyError, TypeError) as error:
            return output | {"status": "spot_read_failed", "error": type(error).__name__}
        output.update(spot_request_us=sent, spot_receive_us=received)
        first = quotes.result()
        output["decision_frames"] = first
        if not features or received > t_us:
            return output | {"status": "spot_unavailable_at_decision"}
        prob = model.predict(features)
        output["prob_up"] = prob
        wait_until(t_us)
        arrival = snapshot(pool, tokens, market)
        output["arrival_frames"] = arrival
        fill, status = simulate_entry({"0": first, str(policy.latency_ms): arrival}, t_us, prob, policy)
        output["status"] = status
        output["paper_fill"] = fill
    return output


def settlement(decision, market, received_us):
    fill = decision.get("paper_fill")
    if decision["status"] != "full_simulated" or not fill:
        return {"status": "no_paper_position", "decision_status": decision["status"]}
    slug = decision["slug"]
    if market["slug"] != slug:
        raise ValueError("Settlement market does not match the paper position")
    end = (int(slug.rsplit("-", 1)[1]) + 300) * 1_000_000
    if received_us < end or not market.get("closed") or market.get("umaResolutionStatus") != "resolved":
        return {"status": "settlement_pending"}
    outcomes = json.loads(market["outcomes"])
    prices = tuple(Decimal(price) for price in json.loads(market["outcomePrices"]))
    if sorted(outcomes) != ["Down", "Up"] or sorted(prices) != [0, 1]:
        raise ValueError("A final binary winner is required for this paper ledger")
    winning_side = outcomes[prices.index(Decimal(1))]
    shares = sum((Decimal(row[1]) for row in fill["levels"]), Decimal(0))
    payout = shares if winning_side == fill["side"] else Decimal(0)
    return {"status": "settled", "slug": slug, "resolved_by_capture_us": received_us,
            "winning_side": winning_side, "payout": payout, "net": payout - Decimal(fill["cost"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("--settle", action="store_true", help="Reconcile a saved paper observation later.")
    args = parser.parse_args()
    if args.start % 300:
        raise ValueError("Opening timestamp must align to a UTC five-minute boundary")
    file = args.directory / f"paper-forward-{args.start}.json"
    if args.settle:
        decision = json.loads(file.read_text(encoding="utf-8"))
        market = identity(decision["slug"])[0] if decision.get("paper_fill") else {}
        output = settlement(decision, market, now_us())
        if output["status"] == "settled":
            path = args.directory / f"paper-forward-{args.start}-settlement.json"
            with path.open("x", encoding="utf-8") as out:
                json.dump(output, out, default=str, indent=2)
                out.write("\n")
        print(json.dumps(output, default=str))
        return
    with file.open("x", encoding="utf-8") as out:
        try:
            output = observe(args.directory, args.start)
        except (URLError, ValueError, TimeoutError, KeyError, TypeError) as error:
            output = {"mode": "public_quotes_paper_only", "start": args.start,
                      "status": "aborted", "error": str(error)}
        json.dump(output, out, default=str, indent=2)
        out.write("\n")
    print(file, output["status"])


if __name__ == "__main__":
    main()
