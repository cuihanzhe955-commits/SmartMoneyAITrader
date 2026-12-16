"""On new local development bars: fit shadow successors, then settle mature forecasts.

Every input in the inbox is development data. Nothing here may release to trading,
claim prospective evidence, or update the independent pilot.
"""
from datetime import date
import json

from scripts.research_weekly_spot import DAY
from scripts.verify_weekly_budget import verify_book
from scripts.weekly_learning_cycle import capacity, engine, history, trial, validate
from scripts.weekly_learning_data import COUNT, D0, LOCK, ROOT, WEEK, development, mature, protocol
from scripts.weekly_learning_evaluation import COST
from scripts.weekly_learning_feed import INBOX, intake
from scripts.weekly_learning_policy import predict_days
from scripts.weekly_learning_store import Journal, digest, encode, publish
from scripts.weekly_rank_books import run_arm, portfolio

FIRST = D0 + COUNT*WEEK
STREAM = ROOT / "shadow"


def _seal(path, value):
    raw = encode(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Earlier development evidence changed. Stop and review the original input.")
    else:
        publish(path, raw)


def check_feed(root, chain, evidence):
    """Earlier local archives cannot be revised, removed or replaced with another source."""
    for path in sorted(root.glob("*.json")):
        old = json.loads(path.read_bytes())
        if (digest(encode(old)) != path.stem.split("_")[-1]
                or chain.get(date.fromisoformat(old["through"])) != old["prefix"]
                or any(evidence.get(k) != v for k, v in old["archives"].items())):
            raise ValueError("Earlier training data was removed or revised")


def seal_feed(root, panel, chain, evidence):
    root.mkdir(exist_ok=True, parents=True)
    current = dict(through=str(panel.end), prefix=chain[panel.end], archives=evidence)
    key = digest(encode(current))
    _seal(root / f"{panel.end}_{key}.json", current)
    return key


def _prefix(chain, d):
    return chain[max(min(chain), d-2*DAY)]


def _reference(previous, panel, d):
    """Apply the preceding candidate to today's features only as a stale-model comparison."""
    rows = predict_days(panel, previous["model"], [d], d-2*DAY)[0]
    key = "confident" if previous["calibration"]["allowed"] else "half"
    return [row["targets"][key] for row in rows]


def settled(panel, pack, key, available, prefix):
    """Settle all three arms independently. No score for a missing execution."""
    d = date.fromisoformat(pack["decision"])
    if mature(d) > min(available, panel.end):
        raise ValueError("Cannot report an immature week")
    truth = {s: y for s, _, y in panel.labeled(d, available)}
    cases = {}
    for label, cost in COST.items():
        books = {arm: [] for arm in ("ai", "half", "previous")}
        for syms, prediction in zip(panel.groups, pack["forecasts"], strict=True):
            sub = {s: panel.tape[s] for s in syms}
            for arm in books:
                b = run_arm(sub, d+DAY, [prediction], arm, cost)
                if b["valid"]:
                    proxy = dict(start=str(d), n=1, weekly=[
                        {"targets": {"ai": prediction["targets"][arm]}}])
                    verify_book(sub, proxy, "ai", b, cost)
                books[arm].append(b)
        cases[label] = dict(books=books, totals={k: portfolio(v) for k, v in books.items()})
    valid = all(b["valid"] for c in cases.values() for b in c["totals"].values())
    return dict(version=key, decision=str(d), outcome_available=str(mature(d)), source=prefix,
                truth=truth, cases=cases, reconciled=valid, development_only=True)


def refresh(requested="auto", *, inbox=INBOX, root=STREAM, versions=ROOT/"versions",
            emit=lambda _event: None, cancelled=lambda: False, include_progress=False):
    """Local incremental research clock. No fetches, no order interfaces, no release action."""
    spec = protocol()
    base = development()
    panel, chain, evidence = intake(base, spec["data_sha"], root=inbox)
    primary = Journal(versions, LOCK)
    if len(primary.versions) != COUNT:
        raise ValueError("Complete the registered development history first")
    for parent_id, prev in history(primary, spec):
        if cancelled():
            raise InterruptedError("Stopped verifying models")
    result = ingest(panel, chain, evidence, root, FIRST, parent_id, prev, spec, requested,
                    emit, cancelled, include_progress=include_progress)
    if not result["cancelled"] and root == STREAM and versions == ROOT/"versions":
        from scripts.weekly_learning_feedback import run, rules
        if primary.latest == rules()["dev_final"]:
            feedback = run(panel, primary, Journal(root, LOCK), cancelled=cancelled)
            result["feedback_through"] = feedback["last"]
        else:
            result["feedback_through"] = None  # The frozen study is bound to the original GPU series.
    return result


def ingest(panel, chain, evidence, root, first, parent_id, prev, spec, requested, emit, cancelled,
           *, include_progress=False):
    """The caller supplies the last sealed model and exact availability, including in replay tests."""
    if date.fromisoformat(prev["decision"])+WEEK != first or max(chain) != panel.end:
        raise ValueError("Wrong training stream anchor")
    fingerprint = engine()
    created = realized = 0
    with Journal(root, LOCK).writer() as journal:
        check_feed(root/"sources", chain, evidence)
        sealed = False
        scores = root/"scores"
        scores.mkdir(exist_ok=True)
        for i, (key, pack) in enumerate(journal.verified()):
            d = first+i*WEEK
            validate(pack, d, _prefix(chain, d), fingerprint)
            if d > panel.end or pack["reference"] != parent_id:
                raise ValueError("Stale clock or changed comparison model")
            parent_id, prev = key, pack
        limit = panel.end
        # Historically caught-up versions stay labelled as replay, even if a timestamp is recent.
        while not cancelled():
            d = first+len(journal.versions)*WEEK
            if d > limit:
                break
            ready = capacity(requested, cancelled, emit)
            if ready is None:
                break
            device, room = ready
            source = _prefix(chain, d)
            pack, info = trial(panel, d, spec, journal.latest, device, source, fingerprint)
            if cancelled():
                break
            pack["reference"] = parent_id
            for row, old in zip(pack["forecasts"], _reference(prev, panel, d), strict=True):
                row["targets"]["previous"] = old
            validate(pack, d, source, fingerprint)
            info["capacity"] = room
            if not sealed:
                seal_feed(root/"sources", panel, chain, evidence)
                sealed = True
            parent_id = journal.record(pack, info)
            prev = pack
            created += 1
            emit(dict(shadow=str(d), key=parent_id, device=device))
        # Separate outcome pass. A crash before this point is repaired at the next run.
        evaluated, failed = 0, 0
        if include_progress:
            from scripts.weekly_learning_progress import compact
            receipts = []
        for key, pack in journal.verified():
            if cancelled():
                break
            d = date.fromisoformat(pack["decision"])
            if mature(d) > limit:
                break
            path = scores / (key+".json")
            is_new = not path.exists()
            result = settled(panel, pack, key, limit, chain[mature(d)])
            if is_new and not sealed:
                seal_feed(root/"sources", panel, chain, evidence)
                sealed = True
            _seal(path, result)
            if include_progress:
                receipts.append(compact(result))
            evaluated += 1
            failed += int(not result["reconciled"])
            realized += int(is_new)
        stats = dict(through=str(limit), new=created, versions=len(journal.versions),
                    matured=evaluated, failed_books=failed, new_scores=realized,
                    next_week=str(first+len(journal.versions)*WEEK),
                    next_label=str(mature(first+evaluated*WEEK)),
                    cancelled=cancelled(), reference="half", released=False, training_only=True)
        if include_progress and not stats["cancelled"]:
            stats["updates"] = dict(latest=journal.latest, receipts=receipts)
        return stats


def verify_shadow(panel, parent, *, root=STREAM, inbox=INBOX, cancelled=lambda: False,
                  progress=None):
    """Audit refuses missing receipts. It never backfills the votes or simulated ledger."""
    from scripts.weekly_learning_policy import calibrate, forecast
    spec = protocol()
    extended, chain, evidence = intake(panel, spec["data_sha"], root=inbox)
    check_feed(root/"sources", chain, evidence)
    prev_key, prev = parent.latest, parent.load(parent.latest)
    archive = Journal(root, LOCK)
    expected_scores = set()
    if progress is not None:
        from scripts.weekly_learning_progress import compact
        receipts = []
    for i, (key, p) in enumerate(archive.verified()):
        if cancelled():
            raise InterruptedError("Shadow check stopped")
        d = FIRST+i*WEEK
        validate(p, d, _prefix(chain, d), engine())
        if d > extended.end or p["reference"] != prev_key:
            raise ValueError("Missing archive date or changed predecessor")
        rows = forecast(extended, p, d)
        for row, old in zip(rows, _reference(prev, extended, d), strict=True):
            row["targets"]["previous"] = old
        if (rows != p["forecasts"]
                or calibrate(extended, p["model"], d) != p["calibration"]):
            raise ValueError("Shadow prediction or calibration mismatch")
        path = root/"scores"/(key+".json")
        if mature(d) <= extended.end:
            expected_scores.add(path)
            receipt = settled(extended, p, key, extended.end, chain[mature(d)])
            if not path.exists() or path.read_bytes() != encode(receipt):
                raise ValueError("Missing or inconsistent shadow outcome. Check incoming data first.")
            if progress is not None:
                receipts.append(compact(receipt))
        prev_key, prev = key, p
    if expected_scores != set((root/"scores").glob("*.json")):
        raise ValueError("Unmatched or premature outcome")
    if Journal(root, LOCK).latest != archive.latest:
        raise ValueError("Research series advanced, check again")
    if progress is not None:
        progress.update(latest=archive.latest, receipts=receipts)
    return extended, archive, len(expected_scores)
