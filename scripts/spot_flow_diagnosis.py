"""Replay the complete prior gate, then inspect only the already-seen DOGE observation."""

import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_regime_data as data
from scripts import spot_shadow_data as ds

ROOT = Path("artifacts/dec14-flow-v1")
PARENT = "d6e730bea6852f5cf2075e09a10719aa57400adffbed9aa8f5f92198659fb8e9"
check = ds.check


def funnel(v, which):
    old = v["old_flag"]
    new_mu = v["state_" + ("cal" if which == "regime" else "raw") + "_second"]
    new_sd = 2 * v[which + "_sd"] - v["old_sd"]
    new_up = 2 * v[which + "_up"] - v["old_up"]
    direction = old & (new_up > 0.5)
    price = direction & (tr.after_cost(new_mu - new_sd, tr.SLIP) > 0)
    margin = (
        price & (v[which + "_cost_estimate"] > 0) & (v[which + "_floor_net"] >= v[which + "_cost_estimate"])
    )
    stress = margin & (tr.after_cost(v[which + "_pred"] - v[which + "_sd"], 2 * tr.SLIP) > 0)
    check(np.array_equal(stress, v[which + "_flag"]), "reconstruction")
    return {"old": old, "direction": direction, "edge": price, "margin": margin, "stress": stress}


def group(mask, y):
    amounts = tr.after_cost(y[mask], tr.SLIP) * 25 / 10000
    return {
        "n": len(amounts),
        "net": float(amounts.sum()) if len(amounts) else None,
        "positive": int((amounts > 0).sum()),
    }


def tape(symbol, stamp, inventory):
    url = data.d.archive.archive_url(symbol, "2021-12")
    file = data.ROOT / "public" / url.rsplit("/", 1)[1]
    check(ds.digest(file) == inventory[url]["sha256"], "archive changed")
    with zipfile.ZipFile(file) as f, f.open(file.stem + ".csv") as src:
        a = np.loadtxt(src, delimiter=",", comments=None)
    s = np.searchsorted(a[:, 0], stamp)
    w = a[s - 1441 : s + 241]
    check(
        np.array_equal(w[:, 0], stamp + np.arange(-1441, 241) * 60000)
        and np.array_equal(w[:, 6], w[:, 0] + 59999),
        "discontinuous tape",
    )
    current = float(a[s - 1, 4])
    baseline = a[s - 1440 : s - 60, 7].reshape(-1, 60).sum(1)
    result = {}
    for n in (15, 60, 240, 480, 1440):
        past = a[s - n : s]
        result[str(n)] = {
            "move_pct": float((current / a[s - 1 - n, 4] - 1) * 100),
            "quote_volume": float(past[:, 7].sum()),
            "taker_buy_share": float(past[:, 10].sum() / past[:, 7].sum()),
        }
    path = a[s : s + 241, 4]
    return {
        "before": result,
        "current": current,
        "high_8h": float(a[s - 480 : s, 2].max()),
        "off_high_pct": float((current / a[s - 480 : s, 2].max() - 1) * 100),
        "volume_multiple": float(result["60"]["quote_volume"] / np.median(baseline)),
        "entry": float(path[0]),
        "exit": float(path[-1]),
        "after_pct": float((path[-1] / path[0] - 1) * 100),
        "worst_pct": float((path[1:].min() / path[0] - 1) * 100),
    }


def run():
    folder = data.ROOT / "holdout"
    check(ds.digest(folder / "result.json") == PARENT, "wrong prior result")
    r = data.d.d.load_json(folder / "result.json")
    check(ds.digest(folder / "predictions.npz") == r["signals"], "predictions changed")
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        v = dict(f)
    raw = funnel(v, "raw")
    cal = funnel(v, "regime")
    keep = cal["stress"]
    check(keep.sum() == 1 and not np.any(keep & ~raw["stress"]), "wrong selected rows")
    i = int(np.flatnonzero(keep)[0])
    stamp = int(v["timestamp"][i])
    check(data.d.ASSETS[i % 8] == "DOGEUSDT", "symbol")
    all_months = data.roster(data.archives.plan(), ds.digest(data.ROOT / "inventory.json"), True)
    details = {sym: tape(sym, stamp, all_months) for sym in data.d.ASSETS}
    check(abs(100 * details["DOGEUSDT"]["after_pct"] - v["truth"][i]) < 1e-6, "return path drift")
    for arm in ("raw", "regime"):
        prior = r["total"][arm]["books"]["signal"]["base"]
        check(abs(group(v[arm + "_flag"], v["truth"])["net"] - prior["net"]) < 1e-7, "ledger mismatch")
    result = {
        "prior": PARENT,
        "source": ds.digest(__file__),
        "timestamp": datetime.fromtimestamp(stamp / 1000, UTC).isoformat(),
        "raw": {k: group(m, v["truth"]) for k, m in raw.items()},
        "cal": {k: group(m, v["truth"]) for k, m in cal.items()},
        "removed": group(raw["stress"] & ~keep, v["truth"]),
        "tape": details,
        "doge": {
            k: float(v[k][i])
            for k in (
                "old_pred",
                "state_raw_second",
                "state_cal_second",
                "regime_loss",
                "regime_up",
                "regime_pred",
                "regime_sd",
                "regime_floor_net",
                "regime_cost_estimate",
                "market_state",
                "truth",
            )
        },
    }
    print(ds.save(ROOT / "diagnosis.json", result), result["raw"], result["cal"], result["removed"])


if __name__ == "__main__":
    run()
