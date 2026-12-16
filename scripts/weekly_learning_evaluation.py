"""Separate outcome pass: only a complete immutable development sequence is scorable."""
from collections import Counter
from datetime import date
import json
from statistics import mean

from scripts.research_weekly_spot import DAY
from scripts.verify_weekly_budget import verify_book
from scripts.weekly_budget_book import near
from scripts.weekly_learning_cycle import history
from scripts.weekly_learning_data import COUNT, D0, LOCK, ROOT, WEEK, development, protocol, source
from scripts.weekly_learning_policy import calibrate, forecast
from scripts.weekly_learning_store import Journal, digest, encode, publish
from scripts.weekly_rank_books import concentration, labels, run_period, split_regimes

ARMS = ("ai", "half", "neural", "confident", "rank")
COST = {"base": [10, 5], "stress": [10, 15], "severe": [60, 15]}


def interrupt(cancelled):
    if cancelled():
        raise InterruptedError("Stopped between records")


def verify(root, *, cancelled=lambda: False, panel=None):
    """Replay all committed calibration windows and forecasts, including the refused calls."""
    spec = protocol()
    if panel is None:
        panel = development()
    journal = Journal(root, LOCK)
    if not journal.versions:
        raise ValueError("No forecasts")
    for _, pack in history(journal, spec):
        interrupt(cancelled)
        d = date.fromisoformat(pack["decision"])
        if (calibrate(panel, pack["model"], d) != pack["calibration"]
                or forecast(panel, pack, d) != pack["forecasts"]):
            raise ValueError(f"Calibration/forecast mismatch at {d}")
    return dict(versions=len(journal.versions), checked=True, last=journal.latest)


def group_rows(names, packets, d):
    return [dict(symbols=symbols, start=str(d), n=len(packets), weekly=[p[i] for p in packets])
            for i, symbols in enumerate(names)]


def measurements(panel, packets, dates, constants):
    errors, reasons = [], Counter()
    for d, rows, baseline in zip(dates, packets, constants, strict=True):
        obs = {s: y for s, _, y in panel.labeled(d, panel.end)}
        daily = []
        for row in rows:
            reasons[row["reason"]] += 1
            for s, pred in row["heads"].items():
                y = obs.pop(s)
                daily.append([(pred[j]-y[j])**2 for j in range(2)] +
                             [(baseline[j]-y[j])**2 for j in range(2)] +
                             [(pred[4]-y[4])**2, (.5-y[4])**2])
        if obs:
            raise ValueError("Missing eligible predictions")
        if daily:
            errors.append([mean(col) for col in zip(*daily, strict=True)])
    names = ("return", "dip", "flat_return", "flat_dip", "brier", "flat_brier")
    return dict(eligible_weeks=len(errors), reasons=dict(reasons),
                loss=dict(zip(names, [mean(col) for col in zip(*errors, strict=True)], strict=True)))


def collect(panel, journal, spec, cancelled):
    if len(journal.versions) != COUNT:
        raise ValueError("Partial history is not a complete development run")
    rows, constants, dates, reasons = [], [], [], Counter()
    alternate = [[] for _ in range(6)]
    for i, (_, pack) in enumerate(history(journal, spec)):
        interrupt(cancelled)
        d = D0+i*WEEK
        dates.append(d)
        rows.append(pack["forecasts"])
        constants.append(pack["model"]["y_mean"][:2])
        reasons[pack["calibration"]["reason"]] += 1
        if i+1 < COUNT:
            for offset, dest in enumerate(alternate, start=1):
                dest.append(forecast(panel, pack, d+offset*DAY))
    metrics = measurements(panel, rows, dates, constants)
    metrics["calibration"] = dict(reasons)
    primary = group_rows(panel.groups, rows, D0)
    # Read the old experiment only after all neural forecasts are frozen.
    raw = (source.ROOT / "results.json").read_bytes()
    if digest(raw) != spec["rank_sha"]:
        raise ValueError("Linear baseline changed")
    prior = json.loads(raw)
    for group, old in zip(primary, prior["groups"], strict=True):
        if group["symbols"] != old["symbols"]:
            raise ValueError("Linear comparison has different sleeves")
        for a, b in zip(group["weekly"], old["weekly"], strict=True):
            if a["decision"] != b["decision"] or a["targets"]["half"] != b["targets"]["half"]:
                raise ValueError("Linear comparison date or eligible universe mismatch")
            a["targets"]["rank"] = b["targets"]["ai"]
    return primary, alternate, metrics


def qualify(result):
    """This gate cannot grant real permissions or independent validation status."""
    scores, errors = result["metrics"], result["forecast"]["loss"]
    gates = dict(complete=all(g["n"] == COUNT for g in result["groups"])
                 and len(result["groups"]) == 4, coverage=scores["weeks"] >= 35)
    for k in ("base", "stress"):
        r = result["cases"][k]
        a, h, old = [r["summary"][arm] for arm in ("ai", "half", "rank")]
        p = r.get("pair")
        gates[k] = bool(p and old["valid"] and a["net"] > max(h["net"], old["net"], 0.)
                        and a["dd"] <= min(8., h["dd"]) and p["top_ai"]["ai"]["net"] > 0.
                        and p["top_excess"]["excess"] > 0.)
    stressed = result["cases"]["stress"]
    gates["paired_interval"] = bool(stressed.get("pair") and stressed["pair"]["interval"][0] > 0.)
    gates["breadth"] = sum(x["excess"] > 0. for x in stressed.get("by_group", [])) >= 3
    gates["no_coin_dependency"] = bool(result["contribution"] and
                                       min(result["contribution"]["without_coin"].values()) > 0.)
    for k in ("return", "dip"):
        gates["relative_"+k] = scores["mse"][k] < scores["mse"]["flat_"+k]
        gates["absolute_"+k] = errors[k] < errors["flat_"+k]
    moves = scores["rotations"]
    gates["spread"] = bool(moves and mean(m["realized"] for m in moves) > 0.)
    gates["adverse"] = bool(moves and mean(m["dip"] for m in moves) <= 0.)
    gates["calendar"] = sum(p.get("pair", {}).get("excess", 0.) > 0.
                            for p in result["phase"]) >= 4
    for kind in ("net", "daily", "lag"):
        a, h = [result["variants"]["summary"][arm+"_"+kind] for arm in ("ai", "half")]
        gates[kind] = bool(a["valid"] and h["valid"] and a["net"] > h["net"])
    return gates


def build(panel, journal, spec, cancelled):
    groups, alternatives, metrics = collect(panel, journal, spec, cancelled)
    t = panel.tape
    cases, phases = {}, []
    for key, rates in COST.items():
        interrupt(cancelled)
        cases[key] = run_period(t, groups, rates, (*ARMS, "hold"), primary=True)
    for j, rows in enumerate(alternatives, 1):
        interrupt(cancelled)
        phases.append(run_period(t, group_rows(panel.groups, rows, D0+j*DAY), COST["stress"],
                                 ("ai", "half")))
    interrupt(cancelled)
    variants = run_period(t, groups, COST["stress"],
                          [arm+"_"+k for k in ("net", "daily", "lag") for arm in ("ai", "half")])
    stress = cases["stress"]
    result = dict(protocol=LOCK, models=list(journal.versions), mode="replay_historical",
                  groups=groups, forecast=metrics, metrics=labels(t, groups),
                  cases=cases, phase=phases, variants=variants,
                  contribution=concentration(groups, stress) if "pair" in stress else None,
                  regimes=split_regimes(t, stress["total"]) if "pair" in stress else [])
    result["gates"] = qualify(result)
    result["development_screen"] = all(result["gates"].values())
    result["released"] = False
    return result


def reconcile(panel, result):
    """Reconstruct inventory from every primary fill, including diagnostic neural shadows."""
    counts = {}
    for k, rates in COST.items():
        case = result["cases"][k]
        checked = 0
        for g, group in zip(result["groups"], case["books"], strict=True):
            sub = {s: panel.tape[s] for s in g["symbols"]}
            for arm in ARMS:
                book = group[arm]
                if not book["valid"]:
                    raise ValueError(f"Unreconciled {k}/{arm}: {book['reason']}")
                # All these paths liquidate weekly, reuse ai's independent flatness assertions.
                adapted = dict(g, weekly=[dict(w, targets={"ai": w["targets"][arm]}) for w in g["weekly"]])
                checked += verify_book(sub, adapted, "ai", book, rates)
                for w, baseline in zip(book["weeks"], group["half"]["weeks"], strict=True):
                    near(w["capital"], baseline["capital"])
        counts[k] = checked
        for arm in ARMS:
            near(mean(b[arm]["net"] for b in case["books"]), case["summary"][arm]["net"])
    return counts


def assessment(root, key):
    return root / f"assessment-{key}.json"


def read_assessment(journal):
    path = assessment(journal.root, journal.latest)
    if not path.exists():
        return None
    raw = path.read_bytes()
    check = path.with_suffix(".sha256")
    if not check.is_file() or digest(raw) != check.read_text("ascii").strip():
        raise ValueError("Assessment digest missing or changed. Recheck all versions.")
    data = json.loads(raw)
    if (data["protocol"] != LOCK or data["models"] != list(journal.versions)
            or data["mode"] != "replay_historical" or data["released"]
            or qualify(data) != data["gates"] or data["development_screen"] != all(data["gates"].values())):
        raise ValueError("Inconsistent historical evidence")
    return data


def evaluate(root, *, cancelled=lambda: False, panel=None):
    spec = protocol()
    if panel is None:
        panel = development()
    journal = Journal(root, LOCK)
    result = build(panel, journal, spec, cancelled)
    interrupt(cancelled)
    result["checked_fills"] = reconcile(panel, result)
    interrupt(cancelled)
    target = assessment(root, journal.latest)
    raw = encode(result)
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("Existing assessment disagrees")
    else:
        publish(target, raw)
    check = target.with_suffix(".sha256")
    if not check.exists():
        publish(check, (digest(raw)+"\n").encode("ascii"))
    read_assessment(journal)
    return dict(sha256=digest(raw), checked_fills=result["checked_fills"],
                gates=result["gates"], screen=result["development_screen"], released=False)


def audit(root, *, cancelled=lambda: False, include_progress=False):
    panel = development()
    checked = verify(root, cancelled=cancelled, panel=panel)
    replay = evaluate(root, cancelled=cancelled, panel=panel)
    if root == ROOT/"versions":
        from scripts.weekly_learning_stream import verify_shadow
        from scripts.weekly_learning_feedback import FOLDER, rules, run
        primary = Journal(root, LOCK)
        extra = {"progress": {}} if include_progress else {}
        extended, shadow, scores = verify_shadow(panel, primary, cancelled=cancelled, **extra)
        if include_progress:
            replay["updates"] = extra["progress"]
        replay.update(shadow=len(shadow.versions), shadow_settled=scores)
        # The frozen study requires its evidence even when the summary is missing.
        # Keep unrelated replay lineages separate and reject mismatched records.
        summary = FOLDER/"historical.json"
        if primary.latest == rules()["dev_final"] or summary.exists():
            if not summary.is_file():
                raise ValueError("缺少历史纠偏汇总，请先检查学习记录并补齐后复核。")
            feedback = run(extended, primary, shadow, cancelled=cancelled, readonly=True)
            replay.update(feedback=feedback["issued"])
    if Journal(root, LOCK).latest != checked["last"]:
        raise ValueError("Journal advanced while checking")
    return dict(**checked, **replay)
