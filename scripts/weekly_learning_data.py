"""Development-only weekly snapshots. Dates are UTC, bars indexed by END, never by arrival."""
from datetime import date, timedelta
import json
from pathlib import Path

from scripts.research_weekly_spot import DAY, sha
from scripts.weekly_blind_archive import json_bytes
from scripts.weekly_budget_risk import outcome
from scripts.weekly_rank_model import centered, describe, N
from scripts import weekly_rank_panel as source
from math import expm1, isfinite

ROOT = Path("artifacts/dec12-weekly-learning")
LOCK = "4932dc876ad92bc86c4e3fc10407f36456a9cd675ac0e0e95f70ff51f623eb36"
WEEK = timedelta(days=7)
FIRST = date(2021, 4, 4)
D0 = date(2023, 1, 1)
COUNT = 195


def protocol():
    raw = (ROOT / "protocol.json").read_bytes()
    if sha(raw) != LOCK:
        raise ValueError("Learning protocol changed")
    spec = json.loads(raw)
    if spec["prior"] != source.LOCK or spec["scoring"] != [str(D0), COUNT]:
        raise ValueError("Unexpected scope or scoring calendar")
    for path, digest in spec["pinned"].items():
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError(f"Research dependency changed: {path}")
    return spec


def development():
    spec, prior = protocol(), source.plan()
    tape, manifest = source.read(prior)
    if sha(json_bytes(manifest)) != spec["data_sha"]:
        raise ValueError("Archive checksum or coverage changed")
    if {max(bars) for bars in tape.values()} != {date(2026, 10, 1)}:
        raise ValueError("Refusing an unregistered development date")
    return Panel(tape, prior["groups"])


def schedule(d):
    """The first calibration cutoff follows every training bar by >=7 full days."""
    if d.weekday() != 6:
        raise ValueError("Expect Sunday UTC")
    calibration = [d - i * WEEK for i in range(28, 2, -1)]
    training = [FIRST + i * WEEK for i in range((calibration[0] - FIRST).days // 7 - 2)]
    if len(training) < 40:
        raise ValueError("Too few training weeks")
    return training, calibration


def mature(d):
    # D+8 open is in the archive keyed D+9. Do not use even its open until then.
    return d + 9 * DAY


class Panel:
    """Cached feature and label vectors are separate. Recheck the cutoff on every access."""

    def __init__(self, tape, groups):
        names = [s for group in groups for s in group]
        if len(names) != len(set(names)) or set(names) != set(tape):
            raise ValueError("Unexpected ticker membership")
        self.tape, self.groups = tape, groups
        self.starts = {s: min(b) for s, b in tape.items()}
        self.end = min(max(b) for b in tape.values())
        self._x, self._y = {}, {}

    def features(self, d, available):
        cutoff = d - 2 * DAY
        if cutoff > min(self.end, available):
            raise ValueError("Forecast input has not arrived")
        if d not in self._x:
            result = []
            for group in self.groups:
                active = {}
                for s in sorted(group):
                    if cutoff - 85 * DAY < self.starts[s]:
                        continue
                    ok, x, returns = describe(self.tape[s], cutoff)
                    if ok:
                        active[s] = (x, returns)
                contrasts = centered([v[0] for v in active.values()])
                result.append({s: (x + z, r)
                               for (s, (x, r)), z in zip(active.items(), contrasts, strict=True)})
            self._x[d] = result
        return self._x[d]

    def labeled(self, d, available):
        if mature(d) > min(available, self.end):
            raise ValueError("Label not yet mature")
        if d not in self._y:
            rows = []
            for active in self.features(d, available):
                targets = []
                for s in active:
                    gain, dip = outcome(self.tape[s], d)
                    targets.append([expm1(gain), dip])
                for (s, (x, _)), y, z in zip(active.items(), targets, centered(targets), strict=True):
                    target = y + z + [float(z[0] > 0) if z[0] else .5]
                    if len(x) != N*2 or not all(map(isfinite, x + target)):
                        raise ValueError("Nonfinite row or shape error")
                    rows.append((s, x, target))
            self._y[d] = rows
        return self._y[d]

    def fitting_rows(self, d):
        fit, calibration = schedule(d)
        allowed = calibration[0] - 9 * DAY
        days = []
        for t in fit:
            rows = self.labeled(t, allowed)
            if rows:
                days.append((t, rows))
        if len(days) < 40:
            raise ValueError("Too few eligible training dates")
        return days
