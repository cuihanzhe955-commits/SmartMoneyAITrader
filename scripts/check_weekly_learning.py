"""Deep offline checks: all GPU/CPU decisions and real calendar prefix/restart equivalence."""
from collections import Counter
from datetime import date, datetime, timezone
import json
from pathlib import Path
import shutil
from statistics import median
import tempfile

from scripts.weekly_learning_cycle import history, offline
from scripts.weekly_learning_data import development, protocol, source, ROOT, LOCK, WEEK, Panel
from scripts.weekly_learning_evaluation import assessment
from scripts.weekly_learning_feed import intake, Incomplete
from scripts.weekly_learning_store import Journal, digest, encode, publish
from scripts.weekly_learning_stream import ingest, FIRST


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def parity(gpu, cpu, spec):
    import numpy as np
    worst, decisions, votes = 0., 0, 0
    for a, b in zip(history(gpu, spec), history(cpu, spec), strict=True):
        left, right = a[1], b[1]
        require(left["decision"] == right["decision"], "Different calendars")
        require(left["calibration"] == right["calibration"], "Calibrations disagree")
        for r, q in zip(left["forecasts"], right["forecasts"], strict=True):
            require(r["targets"] == q["targets"] and r["reason"] == q["reason"], "Targets changed")
            require(set(r["heads"]) == set(q["heads"]), "Coverage changed")
            for s, h in r["heads"].items():
                v = q["heads"][s]
                np.testing.assert_allclose(h, v, atol=1e-8, rtol=1e-7)
                worst = max(worst, float(np.max(np.abs(np.asarray(h)-v))))
            if r["confidence"] or q["confidence"]:
                require(r["confidence"]["votes"] == q["confidence"]["votes"], "Votes disagree")
                votes += 1
            decisions += 1
    stats = {}
    for j, label in ((cpu, "cpu"), (gpu, "cuda")):
        runs = [e["telemetry"] for e in j.versions.values()]
        require(len(runs) == 195 and all(v["device"] == label for v in runs), "Mixed training")
        stats[label] = dict(weeks=len(runs), median_seconds=median(r["seconds"] for r in runs),
                            total_train_seconds=sum(r["seconds"] for r in runs),
                            peak_bytes=max(r["peak_bytes"] for r in runs),
                            versions=dict(Counter(r["version"] for r in runs)))
    def study(j):
        item = json.loads(assessment(j.root, j.latest).read_bytes())
        require(item["models"] == list(j.versions), "Wrong study version list")
        return item
    x, y = study(gpu), study(cpu)
    for name in ("cases", "phase", "variants", "gates", "checked_fills"):
        require(x[name] == y[name], f"Replay mismatch: {name}")
    return dict(devices=stats, sleeve_decisions=decisions, confidence_comparisons=votes,
                worst_head_difference=worst, all_ledgers_equal=True)


def replay_arrival(spec, reference):
    """Hide the last existing month, import 15/16 then 16/16, restart, check all receipts."""
    from scripts.weekly_learning_progress import project
    full = development()
    before = date(2026, 9, 1)
    data = {s: {d: v for d, v in bars.items() if d <= before} for s, bars in full.tape.items()}
    short = Panel(data, full.groups)
    manifest = json.loads((source.ROOT/"manifest.json").read_bytes())
    sep = [r for r in manifest if r["month"] == "2026-09"]
    earlier = digest(encode([r for r in manifest if r["month"] < "2026-09"]))
    require(len(sep) == 16, "Incomplete September")
    start = FIRST - 4*WEEK
    ordered = list(reference.versions)
    key = ordered[-5]
    prev = reference.load(key)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="arrival-") as sandbox:
        inbox = Path(sandbox)/"training"
        root = Path(sandbox)/"journal"
        inbox.mkdir()

        def process():
            p, chain, evidence = intake(short, earlier, root=inbox, available=full.end)
            return ingest(p, chain, evidence, root, start, key, prev, spec, "cpu",
                          lambda _: None, lambda: False, include_progress=True)

        first = process()
        require((first["new"], first["matured"]) == (1, 0), "Premature label")
        require(first["updates"]["receipts"] == [], "Reported a future label")
        head = Journal(root, LOCK).head
        for i, r in enumerate(sep):
            if i == 15:
                try:
                    process()
                except Incomplete:
                    require(head == Journal(root, LOCK).head, "Partial arrival changed model")
                else:
                    raise ValueError("Missing symbol did not block intake")
            archive = Path(r["file"])
            require(digest(archive.read_bytes()) == r["sha256"], "Changed input")
            for path in (archive, archive.with_suffix(".zip.CHECKSUM")):
                shutil.copyfile(path, inbox/path.name)
        second = process()
        require((second["new"], second["new_scores"]) == (4, 4), "Missing update")
        before_restart = Journal(root, LOCK)
        third = process()
        after = Journal(root, LOCK)
        require(third["new"] == third["new_scores"] == 0 and after.head == before_restart.head,
                "Duplicate effect on restart")
        require(len(list((root/"scores").glob("*.json"))) == 4, "Wrong number of outcome records")
        require(second["updates"] == third["updates"] and
                third["updates"]["latest"] == after.latest, "Unstable update comparison")
        versions = [(k, e["decision"]) for k, e in after.versions.items()]
        views = {cost: project(versions, third["updates"]["receipts"], cost)
                 for cost in ("base", "stress", "severe")}
        for view in views.values():
            require((view["settled"], view["pending"], view["invalid"]) == (4, 1, 0)
                    and view["rows"][0]["state"] == "pending", "Missing or premature paired week")
        original = json.loads(assessment(reference.root, reference.latest).read_bytes())
        for (v, new), oldkey, i in zip(after.verified(), ordered[-4:]+[None], range(-4, 1), strict=True):
            if oldkey is None:
                require(not (root/"scores"/(v+".json")).exists(), "Future outcome was filled")
                continue
            old = reference.load(oldkey)
            require(new["model"] == old["model"], "Data arrival altered model")
            for a, b in zip(new["forecasts"], old["forecasts"], strict=True):
                require(a["heads"] == b["heads"] and a["targets"]["ai"] == b["targets"]["ai"],
                        "Different predictions")
            score = json.loads((root/"scores"/(v+".json")).read_bytes())
            require(score["reconciled"], "Invalid replay book")
            for case, r in score["cases"].items():
                shown = next(row for row in views[case]["rows"] if row["decision"] == new["decision"])
                for arm in ("ai", "half", "previous"):
                    for field in ("net", "fee", "slippage", "dd"):
                        require(shown[arm][field] == r["totals"][arm][field],
                                "Displayed week does not match the independently rechecked ledger")
                for arm in ("ai", "half"):
                    expected = original["cases"][case]["total"][arm]["weeks"][i]["net"]
                    require(abs(r["totals"][arm]["net"]-expected) < 1e-7, "Outcome mismatch")
        return dict(archives=len(sep), partial_rejected=True, duplicate_restart=False,
                    unobserved=1, matched_weeks=4, matched_net_checks=24,
                    presentation_fields=4*3*3*4, diagnostic_replay=views,
                    through=second["through"], waiting_for=third["next_label"])


if __name__ == "__main__":
    offline()
    settings = protocol()
    gpu_journal, cpu_journal = (Journal(ROOT/name, LOCK) for name in ("versions", "reference-cpu"))
    data = parity(gpu_journal, cpu_journal, settings)
    data["arrival"] = replay_arrival(settings, cpu_journal)
    data["gpu_latest"], data["cpu_latest"] = gpu_journal.latest, cpu_journal.latest
    path = ROOT / ("checks-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
    publish(path, encode(data))
    print(path, json.dumps(data, allow_nan=False))
