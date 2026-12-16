"""A failed strict replay must remain failed. A diagnostic can only reproduce one time prefix."""

import copy
import json

import pytest

from scripts import spot_shadow_data as ds, spot_shadow_watch as w, spot_shadow_reconcile as rc


def test_single_prefix_rule_never_searches_by_price_or_score():
    rows = [("Z", -0.30, 4997), ("A", 1.3, 4000), ("G", -0.13, 3270)]
    early, late = rc.prefix(rows, 2, 5000, 5220)
    assert early == [rows[2], rows[1]] and late == [rows[0]]
    alternative = [(k, -v, t) for k, v, t in rows]
    assert [x[0] for x in rc.prefix(alternative, 2, 5000, 5220)[0]] == ["G", "A"]
    assert rc.prefix(rows, 3, 5000, 7001)[1] == []


@pytest.mark.parametrize(
    "rows,n,cut,read",
    [
        ([("A", 1, 10), ("B", 3, 10)], 1, 100, 160),
        ([("A", 1, 10), ("A", 2, 20)], 1, 100, 160),
        ([("A", 2, 10)], 2, 100, 160),
        ([("A", 2, 100)], 1, 100, 160),
        ([("A", 2, 100)], 0, 150, 2101),
        ([], 0, 100, 100),
        ([], False, 100, 110),
    ],
)
def test_inconsistent_missing_ambiguous_or_tardy_labels_fail(rows, n, cut, read):
    with pytest.raises(ValueError):
        rc.prefix(rows, n, cut, read)


def test_live_read_and_final_database_have_different_visibility(monkeypatch):
    p = {"future_from": 60000}
    cfg = {"block_minutes": 6, "finalize_ms": 340000, "min_group": 2, "loss_bp": 25, "temperature": 2}
    mentor = w.Mentor(p, cfg)
    for sym in ("A", "B", "C"):
        mentor.register(dict(slot=1, symbol=sym, source_time=60203, sealed_at=62000, tcn=0.0001, raw=0.0008))
    actual = [("A", 0.001, 379000), ("B", -0.0003, 391000), ("C", 0.0009, 399812)]
    live = copy.deepcopy(mentor)
    updates = live.settle(400621, lambda k, t: actual[:2])
    event = dict(read=400621, updates=updates, weights=w.mix(live.loss))
    after = copy.deepcopy(mentor)
    assert after.settle(event["read"], lambda k, t: actual) != updates
    monkeypatch.setattr(w, "matured", lambda k, t: actual)
    log = []
    verified = copy.deepcopy(mentor)
    assert rc.feedback_block(verified, event, log) == updates
    assert log[0]["n"] == 2 and log[0]["afterward"] == 3
    assert log[0]["omitted"] == [dict(symbol="C", label_time=399812, observed_delta=809)]
    assert w.mix(verified.loss) == event["weights"]
    invalid = copy.deepcopy(event)
    invalid["weights"][0] += 0.00001
    with pytest.raises(ValueError, match="weights differ"):
        rc.feedback_block(copy.deepcopy(mentor), invalid, [])
    wrong = copy.deepcopy(event)
    wrong["updates"][0]["n"] = 1
    with pytest.raises(ValueError):
        rc.feedback_block(copy.deepcopy(mentor), wrong, [])


def test_misleading_prefix_or_discarded_first_failure_are_not_accepted(monkeypatch, tmp_path):
    chain = tmp_path / "predictions.jsonl"
    with chain.open("xb") as f:
        head = w.seal(f, "", dict(type="lock", at=100))
        w.seal(f, head, dict(type="forecast", at=110))
    lock = ds.save(tmp_path / "evaluation-locked.json", {})
    first = tmp_path / "observer-replay-first-failure.txt"
    first.write_text("strict error", encoding="utf8")
    ss = dict(records=1, chain=head, original=lock, exception=ds.digest(first))
    key = ds.save(tmp_path / "supplement-protocol.json", ss)
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    monkeypatch.setattr(rc, "LOCK", key)
    rc.initial_lock(chain)
    item = json.loads(chain.read_bytes().splitlines()[0])
    item["record"]["at"] += 1
    chain.write_bytes(ds.encode(item) + b"\n")
    with pytest.raises(ValueError, match="incident history changed"):
        rc.initial_lock(chain)
    first.write_text("replaced", encoding="utf8")
    with pytest.raises(ValueError, match="lost original"):
        rc.initial_lock(chain)


def test_reconciliation_does_not_bypass_different_strict_errors(monkeypatch):
    monkeypatch.setattr(ds, "plan", lambda: {})
    monkeypatch.setattr(rc.original, "replay", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="original verifier"):
        rc.score()

    def missing(*args, **kwargs):
        raise ValueError("different forecast")

    monkeypatch.setattr(rc.original, "replay", missing)
    with pytest.raises(ValueError, match="different forecast"):
        rc.score()


def test_series_disagreement_never_replaces_demo_targets():
    r = dict(
        symbol="BTCUSDT",
        slot=10,
        source_time=600000,
        seen=601000,
        sealed_at=602000,
        demo_mid=100,
        actual=-0.01,
        raw=0.01,
        tcn=-0.01,
        adaptive=0,
        calibrated=0.002,
    )
    source = dict(
        status="scored",
        time=600000,
        at=901200,
        future_event=900500,
        actual=0.01,
        mid=100,
        future_ask=102,
        future_bid=100,
    )
    d = rc.price_diagnostics([r], {("BTCUSDT", 10): source})
    assert d["n"] == d["sign_conflicts"] == 1 and d["target_gap_mae_bp"] == pytest.approx(200)
    assert r["actual"] == -0.01 and d["public_mae_bp"]["raw"] == 0.0
    assert rc.price_diagnostics([r], {("BTCUSDT", 10): dict(source, status="pending")}) == {"n": 0}
