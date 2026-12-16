"""Reproducible learning clock. Historical snapshots are not forward observations."""
from datetime import date, datetime, timezone
from pathlib import Path
import platform
import sys
import time

from scripts.research_weekly_spot import DAY, no_network
from scripts.weekly_learning_data import COUNT, D0, LOCK, ROOT, WEEK, mature, protocol, schedule
from scripts.weekly_learning_model import device_for, fit, DeviceBusy
from scripts.weekly_learning_policy import calibrate, forecast
from scripts.weekly_learning_store import Journal, digest, encode


def offline():
    # PyTorch reads platform.machine(): cache the local OS name before banning socket operations.
    platform.uname()
    sys.addaudithook(no_network)


def engine():
    # No mixing a modified feature definition or control rule into an old lineage.
    parts = ("data", "model", "policy")
    return digest(encode({p: digest(Path(__file__).with_name(
        "weekly_learning_"+p+".py").read_bytes()) for p in parts}))


def trial(panel, d, spec, previous, device, source, fingerprint):
    fit_days = panel.fitting_rows(d)
    model, telemetry = fit(fit_days, spec["model"], device)
    gate = calibrate(panel, model, d)
    pack = dict(protocol=LOCK, mode="replay_historical", previous=previous, engine=fingerprint,
                source=source, decision=str(d), model=model, calibration=gate)
    pack["forecasts"] = forecast(panel, pack, d)
    telemetry["completed_utc"] = datetime.now(timezone.utc).isoformat()
    return pack, telemetry


def validate(pack, d, source, fingerprint):
    cal = pack["calibration"]
    model = pack["model"]
    _, dates = schedule(d)
    if (pack["decision"] != str(d) or pack["source"] != source or pack["engine"] != fingerprint
            or pack["mode"] != "replay_historical" or pack["protocol"] != LOCK
            or model["dates"] < 40
            or date.fromisoformat(model["latest_bar"]) > dates[0]-9*DAY
            or mature(date.fromisoformat(model["last_decision"])) != date.fromisoformat(model["latest_bar"])
            or cal["start"] != str(dates[0]) or cal["last_decision"] != str(dates[-1])
            or cal["last_observation"] != str(mature(dates[-1]))
            or mature(dates[-1]) > d-9*DAY):
        raise ValueError("Model lineage, embargo or calibration window mismatch")
    if len(pack["forecasts"]) != 4:
        raise ValueError("Missing research sleeves")
    for row in pack["forecasts"]:
        if row["decision"] != str(d) or row["cutoff"] != str(d-2*DAY):
            raise ValueError("Wrong forecast origin")
        targets = row["targets"]
        if ({sum(v.values()) for v in targets.values()} != {sum(targets["half"].values())}
                or (not cal["allowed"] and targets["ai"] != targets["half"])):
            raise ValueError("Exposure or fallback mismatch")


def history(journal, spec):
    """Stream and validate the entire chain. No trailing partial fold is accepted as complete."""
    fingerprint = engine()
    for i, (key, pack) in enumerate(journal.verified()):
        if i >= COUNT:
            raise ValueError("Unexpected extra scoring week")
        d = D0 + i*WEEK
        validate(pack, d, spec["data_sha"], fingerprint)
        yield key, pack


def capacity(requested, cancelled, emit, seconds=30.):
    """A previous batch can fill an entire telemetry interval. Defer before admitting another."""
    deadline = time.monotonic()+seconds
    delay = .25
    while not cancelled():
        try:
            return device_for(requested)
        except DeviceBusy as exc:
            left = deadline-time.monotonic()
            if left <= 0.:
                raise
            if delay == .25:
                emit(dict(waiting="cuda", capacity=str(exc)))
            time.sleep(min(delay, left))
            delay = min(delay*2, 1.)
    return None


def advance(panel, through, requested="auto", *, root=ROOT/"versions", limit=None,
            emit=lambda _event: None, cancelled=lambda: False):
    """Idempotent catch-up, one atomic model+forecast per date. No future outcome required."""
    if limit is not None and limit < 1:
        raise ValueError("Positive progress limit required")
    spec = protocol()
    if through > panel.end or through > date(2026, 10, 1):
        raise ValueError("Through date exceeds the registered archive")
    made = 0
    fingerprint = engine()
    with Journal(root, LOCK).writer() as journal:
        for _, old in history(journal, spec):
            if date.fromisoformat(old["decision"]) > through:
                raise ValueError("Cannot rewind the model clock. Use a read-only snapshot.")
        while len(journal.versions) < COUNT:
            d = D0 + len(journal.versions)*WEEK
            if d > through or cancelled() or (limit is not None and made >= limit):
                break
            ready = capacity(requested, cancelled, emit)
            if ready is None:
                break
            device, room = ready
            pack, stats = trial(panel, d, spec, journal.latest, device, spec["data_sha"], fingerprint)
            if cancelled():
                break
            stats["capacity"] = room
            validate(pack, d, spec["data_sha"], fingerprint)
            key = journal.record(pack, stats)
            made += 1
            emit(dict(weekly=len(journal.versions), key=key, decision=str(d), device=device,
                      seconds=stats["seconds"], observation_count=stats["observations"],
                      calibration=pack["calibration"]["reason"]))
        return dict(new=made, total=len(journal.versions), latest=journal.latest,
                    selected=journal.selected, stopped=cancelled(), mode="replay_historical")


def inspect(key=None, *, root=ROOT/"versions"):
    journal = Journal(root, LOCK)
    if key is None and not journal.selected:
        return None
    pack = journal.load(key or journal.selected)
    validate(pack, date.fromisoformat(pack["decision"]), protocol()["data_sha"], engine())
    return pack


def pin(key, *, root=ROOT/"versions"):
    with Journal(root, LOCK).writer() as journal:
        for _ in history(journal, protocol()):
            pass
        journal.select(key)
        return journal.selected
