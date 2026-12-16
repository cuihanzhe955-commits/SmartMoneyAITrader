"""Optional read-only model explanation. It cannot observe, trade, alter gates or backfill."""
import json
import math
import sys

from scripts import observe_weekly_spot as observer
from scripts.research_weekly_spot import COSTS, no_network, sha, simulate
from scripts.weekly_pilot_cycle import audit_now
from scripts.weekly_signal_attribution import (
    LOCK, ORIGINAL, account, compare, inputs, label_rows, score, training_control,
)


def explain(tape, plan, model, control, cases):
    start, end = observer.limits(plan)
    output = {}
    for cost in COSTS:
        rows = {}
        for arm in ("rules", "local_ml"):
            row = simulate(tape, plan, model, start, end, arm, cost)
            if row != cases[arm][cost]:
                raise ValueError("Forward arithmetic differs from archived case")
            rows[arm] = [row]
        for k, pct in (("half", 2.), ("training_weight", control["target_pct"])):
            fixed = dict(plan, target_pct_per_asset=pct)
            rows[k] = [simulate(tape, fixed, model, start, end, "rules", cost)]
        initial = plan["initial_usdt"]
        exposures = {a:account(r, initial) for a,r in rows.items()}
        if exposures["local_ml"]["quote_days"] > exposures["rules"]["quote_days"]:
            output[cost] = dict(accounts=exposures, timing=None, unavailable="match_would_need_borrowing")
        else:
            output[cost] = compare(rows, initial)
    observations = list(label_rows(tape, cases["local_ml"]["stress"]["decisions"], end))
    return dict(cases=output, score=score(observations, control["prior"]))


def inspect():
    evidence = audit_now(ORIGINAL)
    status = evidence["status"]
    if status != "VERIFIED":
        return dict(status=status, observed=evidence["observed"], required=evidence["required"],
                    next_utc=evidence["next_utc"], attribution=None)
    if evidence["observed"] != evidence["required"] or evidence["required"] != 6:
        raise ValueError("Missing scheduled observation")
    path = ORIGINAL / "forward/final.json"
    raw = path.read_bytes()
    final = json.loads(raw)
    if final["last_decision_sha256"] != evidence["chain"]:
        raise ValueError("Decision head changed")
    training, plan, model, _ = inputs()
    control = training_control(training, plan, model)
    tape, _ = observer.read_daily(ORIGINAL / "forward/market", plan, observer.limits(plan)[1])
    supplement = explain(tape, plan, model, control, final["cases"])
    # Acceptance belongs to the frozen verifier, never to these retrospective controls.
    for arm in ("rules", "local_ml"):
        for cost in COSTS:
            actual = supplement["cases"][cost]["accounts"][arm]["net_usdt"]
            if not math.isclose(evidence["cases"][arm][cost]["net_usdt"], actual, abs_tol=1e-7):
                raise ValueError("Audited net changed")
    if path.read_bytes() != raw or audit_now(ORIGINAL) != evidence:
        raise ValueError("Evidence changed during read-back")
    return dict(status=status, final_sha256=sha(raw), attribution_protocol=LOCK,
                official_primary_passed=evidence["primary_passed"],
                official_model_increment=evidence["model_increment"],
                retrospective_controls_only=True, attribution=supplement)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    print(json.dumps(inspect(), indent=2, allow_nan=False))
