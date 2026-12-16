"""Research-only measurement of the value of updating weekly on already used dates.

The old weights are scored on the current features using their own old calibration.
No incoming archives, production runtime, pilot, selection or promotion.
"""
from datetime import date
import json
from statistics import mean

from scripts.research_weekly_spot import DAY, drawdown
from scripts.weekly_budget_book import START, near
from scripts.weekly_learning_cycle import history, offline
from scripts.weekly_learning_data import COUNT, D0, LOCK, ROOT, WEEK, development, mature, protocol
from scripts.weekly_learning_evaluation import assessment, read_assessment, verify
from scripts.weekly_learning_feedback import HEADS, observations, realized
from scripts.weekly_learning_policy import predict_days
from scripts.weekly_learning_progress import ARMS, TIERS, compact, project
from scripts.weekly_learning_store import Journal, digest, encode, exclusive
from scripts.weekly_learning_stream import _reference, _seal, settled
from scripts.weekly_retrain_stats import paired

STUDY = ROOT / "retrain-diagnostic"
PLAN = "4b579c2bf4d8fd1d8a7c088b34286f823b87b90886d0883a6cb24a98517996c1"
REPORT = "a21ba936f9c67cc5f667f9fb0b8145e2b8c990ad819d9dea8cebc59eabe28fd3"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plan():
    raw = (STUDY / "protocol.json").read_bytes()
    require(digest(raw) == PLAN, "Retrain diagnostic plan changed")
    spec = json.loads(raw)
    expected = [str(D0+WEEK), str(D0+(COUNT-1)*WEEK), COUNT-1]
    require(spec["window"] == expected and spec["parent_rule"] == LOCK, "Wrong sample")
    return spec


def historical_view(journal):
    """Display only the exact completed development comparison, never new incoming weeks."""
    path = STUDY / "result.json"
    if not path.is_file() or len(journal.versions) != COUNT:
        return None
    spec = plan()
    if journal.latest != spec["primary"]:
        return None
    raw = path.read_bytes()
    require(digest(raw) == REPORT, "历史重训比较的文件校验失败")
    payload = json.loads(raw)
    expected = [[k, v["decision"]] for k, v in journal.versions.items()][1:]
    require(payload["rule"] == PLAN and payload["development_only"] is True
            and payload["released"] is False and payload["primary"] == journal.latest
            and payload["versions"] == expected and len(payload["receipts"]) == COUNT-1,
            "历史重训比较与载入版本不一致")
    return expected, payload["receipts"]


def differences(new, old, labels):
    """Equal-weight instruments within the date, then equal-weight the eligible dates."""
    result = {}
    for h in HEADS:
        require(new[h].keys() == old[h].keys() == labels[h].keys(), "Changed forecast membership")
        if not labels[h]:
            continue
        errors = {}
        for name, rows, column in (("ai", new, 0), ("previous", old, 0), ("flat", new, 1)):
            residuals = [rows[h][s][column] - y for s, y in labels[h].items()]
            errors[name] = dict(mse=mean(x*x for x in residuals), mae=mean(map(abs, residuals)))
        result[h] = dict(n=len(labels[h]), errors=errors)
    return result


def target_pair(panel, old, current):
    """No realized labels are passed to either side of the decision."""
    d = date.fromisoformat(current["decision"])
    require(date.fromisoformat(old["decision"])+WEEK == d, "Non-adjacent versions")
    require(date.fromisoformat(old["calibration"]["last_observation"]) <= d-WEEK-9*DAY,
            "Previous calibration was unavailable")
    rescored = predict_days(panel, old["model"], [d], d-2*DAY)[0]
    baseline = _reference(old, panel, d)
    vote = "confident" if old["calibration"]["allowed"] else "half"
    frozen = []
    for now, prior, target in zip(current["forecasts"], rescored, baseline, strict=True):
        require(now["cutoff"] == prior["cutoff"] == str(d-2*DAY)
                and now["decision"] == prior["decision"] == str(d)
                and prior["targets"][vote] == target
                and prior["targets"]["half"] == now["targets"]["half"], "Incomparable decision")
        targets = dict(now["targets"], previous=target)
        require(len({sum(targets[k].values()) for k in ARMS}) == 1, "Unequal capital")
        frozen.append(dict(now, targets=targets))
    return (dict(current, forecasts=frozen), observations(current),
            observations(dict(model=old["model"], forecasts=rescored)))


def paired_week(panel, key, current, old_key, old, original, i):
    require(current["previous"] == old_key, "Mismatched prior weights")
    book, new, prior = target_pair(panel, old, current)
    d = date.fromisoformat(book["decision"])
    labels = realized(panel, {"decision": str(d), "values": new}, mature(d))
    receipt = settled(panel, book, key, mature(d), book["source"])
    small = compact(receipt)
    require(small["reconciled"], "Missing or invalid execution")
    for tier, group in receipt["cases"].items():
        for arm in ("ai", "half"):
            control = original["cases"][tier]["total"][arm]
            trial = group["totals"][arm]
            week = control["weeks"][i]
            for field in ("net", "cost", "capital"):
                near(trial["weeks"][0][field], week[field])
            marks = control["marks"][i*7:(i+1)*7]
            for a, b in zip(marks, trial["marks"], strict=True):
                require(a["day"] == b["day"], "Different daily trading path")
                for k in ("high", "low", "nav"):
                    near(a[k]-week["initial"], b[k]-START)
    changes = {k: sum(r["targets"]["ai"] != r["targets"][k] for r in book["forecasts"])
               for k in ("previous", "half")}
    return dict(receipt=receipt, previous=old_key, changes=changes, cutoff=str(d-2*DAY),
                forecasts={"ai": new, "previous": prior}, labels=labels,
                errors=differences(new, prior, labels)), small


def error_table(records):
    table = {}
    for h in HEADS:
        values = [w["errors"][h] for w in records if h in w["errors"]]
        if not values:
            table[h] = dict(dates=0, assets=0)
            continue
        table[h] = dict(dates=len(values), assets=sum(x["n"] for x in values))
        for name in ("ai", "previous", "flat"):
            table[h][name] = {k: mean(x["errors"][name][k] for x in values) for k in ("mae", "mse")}
    return table


def account(books):
    """Translate independently flat weeks onto one fixed-ticket equity path, never compound sizes."""
    values = {k: sum(b[k] for b in books) for k in ("net", "gross", "fee", "slippage", "fills")}
    near(values["net"], values["gross"] - values["fee"] - values["slippage"])
    shifted, carry = [], 0.
    for b in books:
        require(b["valid"] and len(b["marks"]) == 7, "Incomplete execution")
        shifted.extend((carry+x["high"], carry+x["low"]) for x in b["marks"])
        near(START+b["net"], b["marks"][-1]["nav"])
        carry += b["net"]
    return dict(**values, dd=drawdown(shifted, START))


def summarize(records, displays):
    result = dict(errors=error_table(records), cases={}, years={}, changes={})
    dates = [r["receipt"]["decision"] for r in records]
    for name in ("previous", "half"):
        changes = [r["changes"][name] for r in records]
        result["changes"][name] = dict(weeks=sum(x > 0 for x in changes), groups=sum(changes))
    for tier in TIERS:
        totals = [r["receipt"]["cases"][tier]["totals"] for r in records]
        cases = {arm: account([b[arm] for b in totals]) for arm in ARMS}
        for arm in ("previous", "half"):
            compare = paired([b["ai"]["net"] for b in totals], [b[arm]["net"] for b in totals])
            near(compare["mean"], displays[tier]["vs_"+arm])
            for field in ("best_index", "excess_index"):
                idx = compare[field]
                compare[field.replace("index", "decision")] = dates[idx] if idx is not None else None
            cases["versus_"+arm] = compare
        result["cases"][tier] = cases
    for year in sorted({d[:4] for d in dates}):
        sample = [r for r, d in zip(records, dates, strict=True) if d.startswith(year)]
        result["years"][year] = dict(weeks=len(sample), errors=error_table(sample), cases={
            t: {a: account([r["receipt"]["cases"][t]["totals"][a] for r in sample])
                for a in ARMS} for t in TIERS})
    return result


def run():
    spec = plan()
    frozen = protocol()
    folder = ROOT / "versions"
    journal = Journal(folder, LOCK)
    require(journal.latest == spec["primary"] and len(journal.versions) == COUNT, "Wrong study")
    original = read_assessment(journal)
    require(original and digest(assessment(folder, journal.latest).read_bytes()) == spec["assessment"],
            "Unverified reference report")
    panel = development()
    audit = verify(folder, panel=panel)
    require(audit["last"] == journal.latest and audit["versions"] == COUNT, "Changed study")
    versions, receipts, records, proofs = [], [], [], []
    models = history(journal, frozen)
    prev_key, prev = next(models)
    with exclusive(STUDY):
        evidence = STUDY / "weeks"
        evidence.mkdir(exist_ok=True)
        for i, (key, current) in enumerate(models, 1):
            record, small = paired_week(panel, key, current, prev_key, prev, original, i)
            versions.append((key, current["decision"]))
            receipts.append(small)
            records.append(record)
            proofs.append(digest(encode(record)))
            _seal(evidence / (current["decision"]+".json"), record)
            prev_key, prev = key, current
        require(len(versions) == COUNT-1 and set(p.stem for p in evidence.glob("*.json")) ==
                {d for _, d in versions}, "Diagnostic coverage mismatch")
        views = {t: project(versions, receipts, t) for t in TIERS}
        require(all(v["settled"] == COUNT-1 and v["invalid"] == v["pending"] == 0
                    for v in views.values()), "Unpaired result")
        summary = summarize(records, views)
        require(Journal(folder, LOCK).latest == journal.latest, "Version changed under evaluation")
        report = dict(rule=PLAN, primary=journal.latest, versions=versions, receipts=receipts,
                      proof=proofs, summary=summary, development_only=True, released=False)
        require(digest(encode(report)) == REPORT, "Frozen comparison did not reproduce")
        _seal(STUDY / "result.json", report)
        print(json.dumps(dict(weeks=len(records), sha=digest(encode(report)),
                              changed=summary["changes"], stress=summary["cases"]["stress"]),
                         allow_nan=False))


if __name__ == "__main__":
    offline()
    run()
