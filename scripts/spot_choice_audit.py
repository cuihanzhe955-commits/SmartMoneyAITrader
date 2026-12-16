"""Verify previous 4h/12h/AI ledgers, mark paths, causal votes and entry attrition."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from math import fsum
from pathlib import Path

import numpy as np

from scripts import spot_exitguard_eval as before
from scripts import spot_model_store as store
from scripts import spot_quality_audit as price

ROOT = Path("artifacts/dec16-choice-v1")
SRC = Path("artifacts/dec16-exitguard-v1")
check = store.require


def decompose(regular, dynamic):
    effect = before.paired_detail(regular, dynamic)
    cuts = [
        (a, b)
        for a, b in zip(regular, dynamic, strict=True)
        if b["hold_minutes"] == 240
    ]
    # A trade that crosses zero is split exactly at zero rather than double-counted.
    terms = {"loss_saved": [], "new_loss": [], "profit_added": [], "profit_missed": []}
    for a, b in cuts:
        x, y = a["net"], b["net"]
        loss = min(0.0, y) - min(0.0, x)
        profit = max(0.0, y) - max(0.0, x)
        terms["loss_saved"].append(max(loss, 0.0))
        terms["new_loss"].append(max(-loss, 0.0))
        terms["profit_added"].append(max(profit, 0.0))
        terms["profit_missed"].append(max(-profit, 0.0))
    vals = {k: fsum(a) for k, a in terms.items()}
    price.near(effect["benefit"], vals["loss_saved"] + vals["profit_added"])
    price.near(effect["sacrifice"], vals["new_loss"] + vals["profit_missed"])
    effect.update(vals)
    effect["exits"] = [
        {"asset": z["asset"], "time": z["time"], "before": a["net"], "after": z["net"]}
        for a, z in cuts
    ]
    return effect


def verify_book(rows, prices, book, slip):
    cash = peak = 400.0
    dd = 0.0
    end = 0
    weeks = {}
    for z in rows:
        n = z["hold_minutes"]
        check(
            n in (240, 720)
            and z["entry_ms"] >= end
            and z["exit_ms"] == z["entry_ms"] + 60000 * n,
            "exit mismatch",
        )
        end = z["entry_ms"] + 720 * 60000
        d = datetime.fromtimestamp(z["time"] / 1000, UTC)
        left, month = prices[z["asset"], d.year, d.month]
        start = (z["time"] - left) // 60000
        seq = month[start : start + n + 1]
        check(
            start >= 0
            and len(seq) == n + 1
            and z["entry_ms"] == z["time"] + 60000
            and z["week"] == f"{d.isocalendar().year:04d}-W{d.isocalendar().week:02d}",
            "wrong path definition",
        )
        units = 25.0 / (seq[0] * 1.0015 * 1.001)
        paid = units * seq[0] * (1 + slip)
        sale = units * seq[-1] * (1 - slip)
        for field, amount in {
            "entry": seq[0],
            "exit": seq[-1],
            "spent": paid * 1.001,
            "units": units,
            "gross": units * (seq[-1] - seq[0]),
            "fee": (paid + sale) * 0.001,
            "slip": units * (seq[-1] + seq[0]) * slip,
            "net": sale * 0.999 - paid * 1.001,
        }.items():
            price.near(amount, z[field])
        cash -= paid * 1.001
        for close in seq:
            mark = cash + close * units * (1 - slip) * 0.999
            peak = max(peak, mark)
            dd = max(dd, 100 * (peak - mark) / peak)
        cash += sale * 0.999
        weeks.setdefault(z["week"], []).append(z["net"])
    totals = {k: fsum(v) for k, v in weeks.items()}
    best = max(sorted(totals), key=totals.get, default=None)
    check(
        book["tickets"] == len(rows)
        and totals == book["weekly"]
        and best == book["best_week"],
        "weekly mismatch",
    )
    price.near(cash - 400.0, book["net"])
    price.near(dd, book["drawdown_pct"])
    for field in ("fee", "slip", "gross", "net"):
        price.near(fsum(z[field] for z in rows), book[field])
    if len(totals) > 1:
        price.near(
            fsum(z["net"] for z in rows if z["week"] != best), book["without_best_week"]
        )
    else:
        check(book["without_best_week"] is None, "invalid exclusion")
    return {
        k: book[k]
        for k in (
            "tickets",
            "wins",
            "net",
            "gross",
            "fee",
            "slip",
            "drawdown_pct",
            "best_week",
            "without_best_week",
        )
    }


def diagnose():
    def read(n):
        return json.loads((SRC / n).read_bytes())

    def sha(n):
        return store.digest(SRC / n)

    folder = "runs/20261216T105132-43248/"
    receipt = read("verified.json")
    end = read(folder + "complete.json")
    check(
        end["primary"] == sha("verified.json")
        and receipt["verified"]
        and not receipt["promotion"]
        and end["execution"] == receipt["execution"] == "none"
        and receipt["report"] == sha("REPORT.md"),
        "receipt mismatch",
    )
    for stage in ("train", "monthly-history", "monthly-verification"):
        proof = read(folder + stage + "-end.json")
        check(
            proof["exit_code"] == 0
            and proof["scratch_removed"]
            and proof["log_sha256"] == sha(folder + stage + ".log"),
            "stage failed",
        )
    p = read("protocol.json")
    result = {
        "source": sha("result.json"),
        "boundary_hash": sha("boundary.json"),
        "execution": "none",
        "finished": end["end"],
        "exploratory": True,
    }
    for group, assets in p["groups"].items():
        for kind in ("result", "boundary"):
            stem = f"{group}-{kind}"
            check(
                sha(kind + ".json") == receipt[kind]
                and receipt["groups"][group][kind]
                == sha(stem + ".json")
                == read(kind + ".json")["groups"][group],
                "group drift",
            )
            r = read(stem + ".json")
            check(
                r["assets"] == assets
                and r["execution"] == "none"
                and not r["promotion"],
                "group assets",
            )
            for key, n in [
                ("plan", "protocol.json"),
                ("archive", "archives.json"),
                ("model", "models/model.json"),
                ("review_sha", stem + "-reviews.npz"),
                ("forecast_sha", stem + "-forecasts.npz"),
                ("choices_sha", stem + "-choices.jsonl"),
                ("tickets_sha", stem + "-tickets.jsonl"),
            ]:
                check(sha(n) == r[key], "artifact drift")
            raw = [
                json.loads(line)
                for line in (SRC / (stem + "-tickets.jsonl")).read_bytes().splitlines()
            ]
            rows = [
                z
                for z in raw
                if z["arm"] in (*before.policy.PARENTS, *before.policy.EXTRA)
            ]
            with np.load(SRC / (stem + "-reviews.npz"), allow_pickle=False) as data:
                times = data["entry_decision_ms"]
                check(
                    np.array_equal(times + 240 * 60000, data["review_ms"]),
                    "late review",
                )
                scores = data["members"]
            idx = {int(t): i for i, t in enumerate(times)}
            prices = price.history(SRC, rows, {**p, "assets": assets})
            out = {}
            for level, slip in price.LEVELS.items():
                out[level] = {}
                for name in before.policy.PARENTS:
                    arms = {}
                    verified = {}
                    for end_label, n in (("", 720), ("_four", 240), ("_guard", None)):
                        key = name + end_label
                        part = [
                            z for z in rows if z["level"] == level and z["arm"] == key
                        ]
                        for z in part:
                            vote = scores[:, idx[z["time"]], z["index"]]
                            if n is None:
                                check(
                                    vote.tolist() == z["continuation_bp"]
                                    and z["negative_votes"] == int((vote < 0).sum()),
                                    "wrong vote",
                                )
                            expected = n or (240 if (vote < 0).sum() >= 2 else 720)
                            check(
                                z.get("hold_minutes", 720) == expected,
                                "unexpected duration",
                            )
                        arms[key] = part
                        verified[key] = verify_book(
                            [
                                {**z, "hold_minutes": z.get("hold_minutes", 720)}
                                for z in part
                            ],
                            prices,
                            r["books"][key][level],
                            slip,
                        )
                    ef = decompose(arms[name], arms[name + "_guard"])
                    before.paired_detail(arms[name], arms[name + "_four"])
                    price.near(
                        ef["gain"],
                        verified[name + "_guard"]["net"] - verified[name]["net"],
                    )
                    for k, v in r["exit_effect"][name + "_guard"][level].items():
                        price.near(ef[k], v)
                    votes = [z["negative_votes"] for z in arms[name + "_guard"]]
                    out[level][name] = {
                        "books": verified,
                        "effect": ef,
                        "negative_votes": votes,
                    }
            result[stem] = out
    return result
