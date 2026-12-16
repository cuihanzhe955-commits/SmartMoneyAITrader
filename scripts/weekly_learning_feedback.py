"""Frozen delayed feedback for numeric forecasts only. No allocation or promotion API."""
from collections import Counter, deque
from datetime import date
import json
from math import isfinite
from statistics import mean

from scripts.research_weekly_spot import DAY
from scripts.weekly_learning_data import D0, COUNT, LOCK, ROOT, WEEK, mature
from scripts.weekly_learning_store import Journal, digest, encode, exclusive, publish

FOLDER = ROOT / "feedback"
RULE = "550abaaaf3cfa260fd8adcdd4b8a63247f594960446f3dfbad9561c036c20394"
HEADS = ("weekly_return", "adverse", "relative_return", "relative_adverse")


def rules():
    body = (FOLDER/"protocol.json").read_bytes()
    if digest(body) != RULE:
        raise ValueError("Feedback rule digest mismatch")
    spec = json.loads(body)
    if spec["base_protocol"] != LOCK or tuple(spec["heads"]) != HEADS:
        raise ValueError("Unknown feedback inputs")
    return spec


def numeric(xs):
    if not all(type(v) in (int, float) and isfinite(v) for v in xs):
        raise ValueError("Non-numeric feedback record")
    return list(xs)


def observations(pack):
    """Freeze the same membership and the actual comparator available at issue."""
    baseline = numeric(pack["model"]["y_mean"][:2])
    if len(baseline) != 2:
        raise ValueError("Missing training comparator")
    values = {head: {} for head in HEADS}
    for row in pack["forecasts"]:
        raw, contrasts = row["heads"], row["predictions"]["ai"]
        if set(raw) != set(contrasts):
            raise ValueError("Missing relative forecasts")
        for s in raw:
            if s in values[HEADS[0]]:
                raise ValueError("Duplicated asset")
            x = numeric(raw[s][:2]+contrasts[s])
            if len(x) != 4 or not 0 <= x[1] <= 1:
                raise ValueError("Malformed numeric forecast")
            for i, head in enumerate(HEADS):
                if i < 2 or len(raw) >= 2:
                    values[head][s] = [x[i], baseline[i] if i < 2 else 0.]
    return values


class Moments:
    def __init__(self):
        self.eligible = self.informative = 0
        self.u = self.v = 0.
        self.latest = None
        self.seen = None

    def learn(self, ended, points, spec):
        if self.seen and ended <= self.seen:
            raise ValueError("Duplicate or unordered feedback date")
        if not points:
            self.seen = ended
            return
        du, dv = [], []
        for row in points:
            raw, flat, observed = numeric(row)
            du.append((raw-flat)*(observed-flat))
            dv.append((raw-flat)*(raw-flat))
        u, v = mean(du), mean(dv)
        self.seen = ended
        self.eligible += 1
        if v >= spec["eps"]**2:
            self.u += u
            self.v += v
            self.latest = ended
            self.informative += 1

    def policy(self, cutoff, spec):
        if self.seen and self.seen > cutoff:
            raise ValueError("Future label")
        w = 0.
        if self.informative < spec["min_dates"]:
            why = "warmup"
        elif (cutoff-self.latest).days > spec["max_stale_days"]:
            why = "stale"
        elif not (isfinite(self.u) and isfinite(self.v) and self.v > 0):
            why = "invalid"
        else:
            w = min(1., max(0., self.u/(self.v+spec["ridge"])))
            why = "fitted"
        return dict(weight=w, eligible=self.eligible, informative=self.informative,
                    last=str(self.latest) if self.latest else None, status=why)


def realized(panel, issued, cutoff):
    d = date.fromisoformat(issued["decision"])
    if mature(d) > min(cutoff, panel.end):
        raise ValueError("Target date not yet known")
    labels = {}
    for s, _, y in panel.labeled(d, cutoff):
        if s in labels or len(y) < 4:
            raise ValueError("Duplicate or incomplete outcome")
        labels[s] = numeric(y[:4])
    if set(labels) != set(issued["values"][HEADS[0]]):
        raise ValueError("Changed outcome membership")
    return {head: {s: labels[s][j] for s in issued["values"][head]}
            for j, head in enumerate(HEADS)}


def issue(sequence, panel, spec, first=D0):
    """Release only eligible prior errors, then issue without access to current returns."""
    backlog, states = deque(), {h: Moments() for h in HEADS}
    parent = RULE
    for i, (key, pack) in enumerate(sequence):
        d = date.fromisoformat(pack["decision"])
        if d != first+i*WEEK or d > panel.end:
            raise ValueError("Missing, duplicated or future forecast week")
        cutoff = d-9*DAY
        released = []
        while backlog and mature(date.fromisoformat(backlog[0]["decision"])) <= cutoff:
            previous = backlog.popleft()
            actual = realized(panel, previous, cutoff)
            ended = mature(date.fromisoformat(previous["decision"]))
            released.append([previous["key"], str(ended), digest(encode(actual))])
            for h, state in states.items():
                points = [[*row[:2], actual[h][s]] for s, row in previous["values"][h].items()]
                state.learn(ended, points, spec)
        values = observations(pack)
        policy = {h: st.policy(cutoff, spec) for h, st in states.items()}
        for h, rows in values.items():
            w = policy[h]["weight"]
            for row in rows.values():
                raw, flat = row
                row.append(flat+w*(raw-flat))
        forecast = dict(key=key, rule=RULE, parent=parent, decision=str(d), cutoff=str(cutoff),
                        released=released, policy=policy, values=values)
        parent = digest(encode(forecast))
        backlog.append(forecast)
        yield forecast


def errors(forecast, actual, h):
    rows = forecast["values"][h]
    if not rows:
        return None
    result = {}
    for j, name in enumerate(("raw", "flat", "mixed")):
        diff = [row[j]-actual[h][s] for s, row in rows.items()]
        result[name] = dict(mse=mean(x*x for x in diff), mae=mean(abs(x) for x in diff))
        if h == "adverse":
            result[name].update(shortfall=mean(max(0., -x) for x in diff),
                                under_rate=mean(x < 0 for x in diff))
    return result


def summarize(rows):
    data = [v for v in rows if v is not None]
    if not data:
        return {"weeks": 0}
    return dict(weeks=len(data), **{k: {m: mean(row[k][m] for row in data)
                                       for m in data[0][k]} for k in data[0]})


def score(forecasts, panel):
    # This separate scoring pass cannot supply the weight calculator with any information.
    data = {h: [] for h in HEADS}
    for f in forecasts:
        truth = realized(panel, f, panel.end)
        for h in HEADS:
            data[h].append(errors(f, truth, h))
    out = {}
    for h, rows in data.items():
        modes = [r["policy"][h]["status"] for r in forecasts]
        out[h] = dict(all=summarize(rows), modes=dict(Counter(modes)),
                      fitted=summarize([v for v, m in zip(rows, modes, strict=True) if m == "fitted"]),
                      blocks=[summarize(rows[j:j+52]) for j in range(0, len(rows), 52)])
    return out


def append_or_verify(path, data, readonly=False):
    raw = encode(data)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Feedback changed for an existing forecast")
    elif readonly:
        raise ValueError("Missing forecast evidence")
    else:
        publish(path, raw)
    return digest(raw)


def run(panel, primary, shadow, *, folder=FOLDER, cancelled=lambda: False, readonly=False):
    """The feedback folder is the only write target. All learned weights are diagnostic."""
    from itertools import chain
    spec = rules()
    if (primary.latest != spec["dev_final"] or len(primary.versions) != COUNT
            or digest((primary.root/f"assessment-{primary.latest}.json").read_bytes()) != spec["assessment"]):
        raise ValueError("Expected frozen challenge and complete development study")
    with exclusive(folder):
        issued = folder/"issued"
        if not readonly:
            issued.mkdir(exist_ok=True)
        records = []
        for f in issue(chain(primary.verified(), shadow.verified()), panel, spec):
            if cancelled():
                raise InterruptedError("Feedback update cancelled")
            append_or_verify(issued/(f["decision"]+".json"), f, readonly)
            records.append(f)
        if {p.stem for p in issued.glob("*.json")} != {r["decision"] for r in records}:
            raise ValueError("Orphaned feedback date, inspect lineage")
        totals = dict(rule=RULE, mode="diagnostic_only", n=COUNT, primary=primary.latest,
                      last=digest(encode(records[COUNT-1])), heads=score(records[:COUNT], panel))
        key = append_or_verify(folder/"historical.json", totals, readonly)
    return dict(historical=key, issued=len(records), last=records[-1]["decision"],
                latest=records[-1]["policy"], released_to_trading=False)


def refresh_feedback(cancelled=lambda: False):
    from scripts.weekly_learning_data import development, protocol
    from scripts.weekly_learning_stream import verify_shadow
    from scripts.weekly_learning_cycle import history
    base, sets = development(), protocol()
    primary = Journal(ROOT/"versions", LOCK)
    for _ in history(primary, sets):
        if cancelled():
            raise InterruptedError("Feedback update cancelled")
    panel, shadow, _ = verify_shadow(base, primary, cancelled=cancelled)
    return run(panel, primary, shadow, cancelled=cancelled)


if __name__ == "__main__":
    from scripts.weekly_learning_cycle import offline
    offline()
    print(json.dumps(refresh_feedback(), allow_nan=False))
