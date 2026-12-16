"""Offline acceptance checks for the daily spot research forecast and its scores."""

from datetime import date
import json
from types import SimpleNamespace

import pytest

from scripts import spot_demo_model as learner
from scripts.spot_demo_market import GROUPS
from scripts.weekly_learning_store import digest, encode

DAY = learner.DAY
DECISION = date(2020, 1, 5)  # Sunday
WEEKLY = str(DECISION)
GROUPS_USDT = tuple(tuple(f"{symbol}USDT" for symbol in group) for group in GROUPS)
ACTIVE = {"NEARUSDT", "BTCUSDT", "ETHUSDT"}
PAIR = {"BTCUSDT", "ETHUSDT"}


def daily_inputs(day=DECISION):
    week = {
        "decision": WEEKLY,
        "model": {"latest_bar": str(DECISION - 9 * DAY), "y_mean": [0.0, 0.2]},
        "calibration": {
            "reason": "synthetic",
            "allowed": False,
            "last_observation": str(DECISION - 9 * DAY),
        },
    }
    journal = SimpleNamespace(
        latest="weekly-key",
        load={"weekly-key": week}.__getitem__,
        versions={"weekly-key": {"telemetry": {"device": "cpu"}}},
    )
    feedback = {
        "key": journal.latest,
        "decision": WEEKLY,
        "policy": {head: {"weight": 0.5} for head in learner.HEADS},
    }
    return SimpleNamespace(end=day, groups=GROUPS_USDT), journal, feedback


def synthetic_forecasts(day):
    rows = []
    for group in GROUPS_USDT:
        eligible = ACTIVE.intersection(group)
        half = {symbol: 200.0 if symbol in eligible else 0.0 for symbol in group}
        ai = dict(half)
        if PAIR.issubset(eligible):
            ai.update(BTCUSDT=300.0, ETHUSDT=100.0)
        rows.append(
            {
                "cutoff": str(day - 2 * DAY),
                "heads": {symbol: [0.08, 0.1] for symbol in eligible},
                "predictions": {"ai": {symbol: [0.0, 0.0] for symbol in eligible}},
                "targets": {"half": half, "ai": ai},
                "reason": "synthetic",
            }
        )
    return rows


@pytest.fixture
def signal(monkeypatch):
    monkeypatch.setattr(learner, "forecast", lambda panel, pack, day: synthetic_forecasts(day))
    return learner.daily(*daily_inputs(), "daily-source", DECISION)


def save_forecast(folder, signal):
    forecasts = folder / "forecasts"
    forecasts.mkdir(exist_ok=True)
    raw = encode(signal)
    path = forecasts / f"{signal['decision']}_{digest(raw)}.json"
    assert learner.seal(path, signal) == digest(raw)
    return path


@pytest.mark.parametrize(("offset", "expected"), [(-1, -7), (0, 0), (6, 0), (7, 7)])
def test_sunday_boundary(offset, expected):
    assert learner.sunday(DECISION + offset * DAY) == DECISION + expected * DAY


@pytest.mark.parametrize("offset", [0, 6])
def test_daily_uses_real_policy_with_prior_only_feature_availability(offset):
    day = DECISION + offset * DAY
    panel, journal, feedback = daily_inputs(day)
    calls = []

    def features(decision, available):
        calls.append((decision, available))
        return [{} for _ in GROUPS_USDT]

    panel.features = features
    signal = learner.daily(panel, journal, feedback, "daily-source", day)
    assert calls == [(day, day - 2 * DAY)]
    assert signal["weekly"] == WEEKLY
    assert signal["cutoff"] == str(day - 2 * DAY)
    assert signal["outcome"] == str(day + 9 * DAY)
    assert signal["source"] == "daily-source"
    assert learner.verify_signal(signal, day) is signal


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("next-week", "模型或收盘日线已过期"),
        ("stale-panel", "模型或收盘日线已过期"),
        ("foreign-key", "纠偏模型错位"),
        ("wrong-cutoff", "预测特征截止日错误"),
    ],
)
def test_daily_rejects_invalid_boundary(monkeypatch, problem, message):
    day = DECISION + 7 * DAY if problem == "next-week" else DECISION
    panel, journal, feedback = daily_inputs(day)
    if problem == "stale-panel":
        panel.end -= DAY
    if problem == "foreign-key":
        feedback["key"] = "another-weekly-key"
    rows = synthetic_forecasts(day)
    rows[0]["cutoff"] = str(day - DAY)
    monkeypatch.setattr(learner, "forecast", lambda panel, pack, day: rows)

    with pytest.raises(ValueError, match=message):
        learner.daily(panel, journal, feedback, "daily-source", day)


def test_daily_scales_sleeves_and_keeps_eligible_membership(signal):
    assert learner.verify_signal(signal, DECISION) is signal
    assert set(signal["targets"]) == set(learner.SYMBOLS)
    assert {symbol for symbol, amount in signal["half"].items() if amount} == ACTIVE
    assert {symbol: signal["targets"][symbol] for symbol in ACTIVE} == {
        "BTCUSDT": 75.0,
        "ETHUSDT": 25.0,
        "NEARUSDT": 50.0,
    }
    assert sum(signal["targets"].values()) == sum(signal["half"].values()) == 150.0
    assert signal["reasons"]["LTCUSDT"] == "inactive"
    for head in learner.HEADS[:2]:
        assert signal["values"][head].keys() == ACTIVE
    for head in learner.HEADS[2:]:
        assert signal["values"][head].keys() == PAIR
    assert signal["values"]["weekly_return"]["BTCUSDT"] == pytest.approx([0.08, 0.0, 0.04])


@pytest.mark.parametrize(
    ("field", "key", "value", "message"),
    [
        ("targets", "BTCUSDT", None, "预测币种不完整"),
        ("reasons", "FAKEUSDT", "unknown", "预测币种不完整"),
        ("targets", "BTCUSDT", 70.0, "目标仓位无效"),
        ("targets", "BTCUSDT", float("nan"), "目标仓位无效"),
        ("targets", "BTCUSDT", 50.0, "持仓预算不匹配"),
        ("half", "BTCUSDT", True, "目标仓位无效"),
        ("weekly_return", "BTCUSDT", None, "预测资格不符"),
        ("relative_return", "LTCUSDT", [0.0, 0.0, 0.0], "预测资格不符"),
        ("weekly_return", "BTCUSDT", [0.0, 0.0, float("nan")], "非有限预测"),
        ("weekly_return", "BTCUSDT", [0.0, 0.0, float("inf")], "非有限预测"),
    ],
)
def test_verify_signal_rejects_bad_tickers_numbers_and_capital(signal, field, key, value, message):
    table = signal["values"][field] if field in learner.HEADS else signal[field]
    if value is None:
        del table[key]
    else:
        table[key] = value
    with pytest.raises(ValueError, match=message):
        learner.verify_signal(signal, DECISION)


@pytest.mark.parametrize("field", ["decision", "weekly", "cutoff", "outcome", "scope", "released"])
def test_verify_signal_rejects_wrong_identity_dates_or_release(signal, field):
    signal[field] = "2020-01-06"
    with pytest.raises(ValueError, match="今日模型尚未核验"):
        learner.verify_signal(signal, DECISION)


def test_seal_and_load_signal_are_content_addressed(tmp_path, signal):
    path = save_forecast(tmp_path, signal)
    original = path.read_bytes()
    key = digest(original)
    assert learner.seal(path, signal) == key
    assert learner.load_signal(DECISION, folder=tmp_path) == (signal, key)
    changed = dict(signal, source="different-source")
    with pytest.raises(ValueError, match="历史预测或纠偏记录已变化"):
        learner.seal(path, changed)
    assert path.read_bytes() == original

    path.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="预测文件校验失败"):
        learner.load_signal(DECISION, folder=tmp_path)


def test_load_signal_and_settle_require_unique_forecast_for_each_date(tmp_path, signal):
    with pytest.raises(ValueError, match="缺少唯一的当日预测"):
        learner.load_signal(DECISION, folder=tmp_path)
    save_forecast(tmp_path, signal)
    save_forecast(tmp_path, dict(signal, source="different-source"))
    with pytest.raises(ValueError, match="缺少唯一的当日预测"):
        learner.load_signal(DECISION, folder=tmp_path)
    with pytest.raises(ValueError, match="滚动预测文件重复或已改变"):
        learner.settle(tmp_path, SimpleNamespace(end=DECISION))


def test_settle_waits_for_d_plus_nine_and_reuses_immutable_score(tmp_path, signal):
    path = save_forecast(tmp_path, signal)
    calls = []

    def labeled(decision, cutoff):
        calls.append((decision, cutoff))
        return [(symbol, [], [0.125, 0.25, 0.0, 0.0]) for symbol in sorted(ACTIVE)]

    panel = SimpleNamespace(end=DECISION + 8 * DAY, labeled=labeled)
    score = tmp_path / "realized" / path.name
    assert learner.settle(tmp_path, panel) == 0
    assert calls == []
    assert not score.exists()

    panel.end += DAY
    assert learner.settle(tmp_path, panel) == 1
    assert calls == [(DECISION, DECISION + 9 * DAY)]
    raw = score.read_bytes()
    report = json.loads(raw)
    assert report["key"] == digest(path.read_bytes())
    assert report["available"] == str(DECISION + 9 * DAY)
    assert report["decision"] == str(DECISION)
    assert report["values"]["weekly_return"] == dict.fromkeys(ACTIVE, 0.125)
    assert report["error"]["weekly_return"]["mixed"]["mae"] == pytest.approx(0.085)
    assert learner.settle(tmp_path, panel) == 1
    assert score.read_bytes() == raw
    assert list(score.parent.glob("*.json")) == [score]

    score.write_bytes(b"{}")
    with pytest.raises(ValueError, match="历史预测或纠偏记录已变化"):
        learner.settle(tmp_path, panel)
    assert score.read_bytes() == b"{}"


@pytest.mark.parametrize(
    ("premature", "message"),
    [(True, "不允许提前评分"), (False, "存在无法配对的评分")],
)
def test_settle_rejects_premature_or_unmatched_score(tmp_path, signal, premature, message):
    forecast = save_forecast(tmp_path, signal)
    scores = tmp_path / "realized"
    scores.mkdir()
    (scores / (forecast.name if premature else "orphan.json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match=message):
        learner.settle(tmp_path, SimpleNamespace(end=DECISION + 8 * DAY))


def test_settle_rejects_forecast_whose_bytes_changed(tmp_path, signal):
    forecast = save_forecast(tmp_path, signal)
    forecast.write_bytes(encode(dict(signal, source="different-source")))
    with pytest.raises(ValueError, match="滚动预测文件重复或已改变"):
        learner.settle(tmp_path, SimpleNamespace(end=DECISION))
