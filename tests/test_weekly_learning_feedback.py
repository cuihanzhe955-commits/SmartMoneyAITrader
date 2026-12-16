"""weekly_learning_feedback 模块的纯离线合成单测。"""
from datetime import timedelta
import pytest

from scripts.weekly_learning_data import D0, WEEK
from scripts.weekly_learning_feedback import Moments, issue, observations, realized
from scripts.weekly_learning_store import digest, encode

SPEC = {"min_dates": 26, "eps": 0.0001, "ridge": 0.0025, "max_stale_days": 56}


class _FakePanel:
    """仅提供延迟成熟标签的最小内存 Panel 替身。"""

    def __init__(self, labels, end):
        self._labels, self.end, self.calls = labels, end, []

    def labeled(self, d, available):
        assert d + timedelta(days=9) <= min(available, self.end)
        self.calls.append((d, available))
        return [(s, None, y) for s, y in self._labels[d].items()]


def _pack(d, groups, y_mean=(0.01, 0.2)):
    return {"decision": str(d), "model": {"y_mean": list(y_mean)},
            "forecasts": [{"heads": h, "predictions": {"ai": ai}} for h, ai in groups]}


def _train(points_seq, start=D0, step=WEEK):
    m = Moments()
    for i, pts in enumerate(points_seq):
        m.learn(start + i * step, pts, SPEC)
    return m


def test_moments_warmup_closed_form_and_staleness():
    m = Moments()
    assert m.policy(D0, SPEC) == {"weight": 0.0, "eligible": 0, "informative": 0, "last": None, "status": "warmup"}
    pts = [[0.12, 0.02, 0.07], [0.12, 0.02, 0.07]]
    m = _train([pts] * 25)
    d25, d26 = D0 + 24 * WEEK, D0 + 25 * WEEK
    assert m.policy(d25, SPEC) == {"weight": 0.0, "eligible": 25, "informative": 25, "last": str(d25), "status": "warmup"}

    m.learn(d26, pts, SPEC)
    fitted = m.policy(d26, SPEC)
    assert fitted["status"] == "fitted" and fitted["last"] == str(d26)
    assert fitted["weight"] == pytest.approx((26 * 0.005) / (26 * 0.01 + SPEC["ridge"]))

    # 恰在 56 天仍有效，第 57 天进入 stale
    assert m.policy(d26 + timedelta(days=56), SPEC)["status"] == "fitted"
    assert m.policy(d26 + timedelta(days=57), SPEC) == {"weight": 0.0, "eligible": 26, "informative": 26, "last": str(d26), "status": "stale"}

    # 负协方差截断至 0，强正协方差截断至 1
    p_zero = _train([[[0.1, 0.0, -0.05]]] * 26).policy(d26, SPEC)
    p_clip = _train([[[0.1, 0.0, 0.2]]] * 26).policy(d26, SPEC)
    assert p_zero["status"] == "fitted" and p_zero["weight"] == 0.0
    assert p_clip["status"] == "fitted" and p_clip["weight"] == 1.0


def test_moments_near_flat_and_rejections():
    m = _train([[[0.00009, 0.0, 0.5]]] * 26)
    m.learn(D0 + 26 * WEEK, [], SPEC)
    assert m.policy(D0 + 26 * WEEK, SPEC) == {"weight": 0.0, "eligible": 26, "informative": 0, "last": None, "status": "warmup"}

    m_edge = _train([[[0.0001, 0.0, 0.0001]]] * 26)
    d26 = D0 + 25 * WEEK
    assert m_edge.policy(d26, SPEC)["status"] == "fitted"
    assert m_edge.policy(d26, SPEC)["weight"] == pytest.approx(26e-8 / (26e-8 + SPEC["ridge"]))
    # 近平坦更新不推进 latest，仍按第 26 个信息日起算过期
    m_edge.learn(D0 + 30 * WEEK, [[0.00005, 0.0, 1.0]], SPEC)
    assert m_edge.policy(d26 + timedelta(days=57), SPEC)["status"] == "stale"

    for bad_d, match in ((D0 + 30 * WEEK, "Duplicate or unordered"), (D0 + 29 * WEEK, "Duplicate or unordered")):
        with pytest.raises(ValueError, match=match):
            m_edge.learn(bad_d, [[0.1, 0.0, 0.1]], SPEC)
    with pytest.raises(ValueError, match="Future label"):
        m_edge.policy(D0 + 29 * WEEK, SPEC)
    for bad in ([[float("nan"), 0.0, 0.0]], [[True, 0.0, 0.0]], [["0.1", 0.0, 0.0]], [[0.1, 0.0]]):
        before = vars(m_edge).copy()
        with pytest.raises(ValueError):
            m_edge.learn(D0 + 31 * WEEK, bad, SPEC)
        assert vars(m_edge) == before
    m_edge.learn(D0 + 31 * WEEK, [[0.01, 0.0, 0.02]], SPEC)
    assert m_edge.latest == D0 + 31 * WEEK


def test_issue_no_early_target_and_future_label_invariance():
    groups = [({"A": [0.11, 0.3], "B": [-0.09, 0.1]}, {"A": [0.05, 0.04], "B": [-0.05, -0.04]})]
    seq = [(f"k{i}", _pack(D0 + i * WEEK, groups)) for i in range(5)]
    base = {"A": [0.06, 0.1, 0.02, 0.01], "B": [-0.04, 0.2, -0.02, -0.01]}
    alt = {"A": [-0.5, 0.9, -0.3, -0.2], "B": [0.5, 0.0, 0.3, 0.2]}
    labels_a = {D0 + i * WEEK: base for i in range(5)}
    labels_b = {D0 + i * WEEK: (alt if i else base) for i in range(5)}

    panel_a = _FakePanel(labels_a, D0 + 4 * WEEK)
    gen_a = issue(seq, panel_a, SPEC)
    forecasts_a = [next(gen_a) for _ in range(3)]
    assert panel_a.calls == []
    forecasts_a.append(next(gen_a))
    assert panel_a.calls == [(D0, D0 + timedelta(days=12))]
    forecasts_a.append(next(gen_a))

    forecasts_b = list(issue(seq, _FakePanel(labels_b, D0 + 4 * WEEK), SPEC))
    assert forecasts_a[:4] == forecasts_b[:4]
    assert [digest(encode(f)) for f in forecasts_a[:4]] == [digest(encode(f)) for f in forecasts_b[:4]]
    assert forecasts_a[4]["parent"] == forecasts_b[4]["parent"] and forecasts_a[4] != forecasts_b[4]


def test_issue_singleton_excluded_and_fallback_not_skill():
    groups = [({"A": [0.11, 0.2], "B": [-0.09, 0.2]}, {"A": [0.05, 0.0], "B": [-0.05, 0.0]}),
              ({"C": [0.06, 0.2]}, {"C": [0.03, 0.01]})]
    row = {"A": [0.06, 0.2, 0.0, 0.0], "B": [-0.04, 0.2, 0.0, 0.0], "C": [0.035, 0.2, 0.9, 0.9]}
    labels = {D0 + i * WEEK: row for i in range(29)}
    f28 = list(issue([(f"k{i}", _pack(D0 + i * WEEK, groups)) for i in range(29)], _FakePanel(labels, D0 + 28 * WEEK), SPEC))[28]

    assert set(f28["values"]["weekly_return"]) == set(f28["values"]["adverse"]) == {"A", "B", "C"}
    assert set(f28["values"]["relative_return"]) == set(f28["values"]["relative_adverse"]) == {"A", "B"}

    w_wr = (26 * 0.00375) / (26 * 0.0075 + SPEC["ridge"])
    wr_pol = f28["policy"]["weekly_return"]
    assert wr_pol["status"] == "fitted" and wr_pol["informative"] == 26 and wr_pol["weight"] == pytest.approx(w_wr)
    assert f28["values"]["weekly_return"]["A"][2] == pytest.approx(0.01 + w_wr * 0.10)

    for h in ("adverse", "relative_adverse"):
        assert f28["policy"][h] == {"weight": 0.0, "eligible": 26, "informative": 0, "last": None, "status": "warmup"}
    assert f28["policy"]["relative_return"] == {"weight": 0.0, "eligible": 26, "informative": 26, "last": str(D0 + 25 * WEEK + timedelta(days=9)), "status": "fitted"}
    assert f28["values"]["relative_return"]["A"][2] == 0.0

    single_obs = observations(_pack(D0, [({"C": [0.06, 0.2]}, {"C": [0.03, 0.01]})]))
    assert single_obs["relative_return"] == {} and single_obs["relative_adverse"] == {}


def test_bad_dates_and_incomplete_correspondences():
    groups = [({"A": [0.1, 0.2], "B": [0.0, 0.2]}, {"A": [0.05, 0.0], "B": [-0.05, 0.0]})]
    labels = {D0 + i * WEEK: {"A": [0.0, 0.2, 0.0, 0.0], "B": [0.0, 0.2, 0.0, 0.0]} for i in range(4)}
    panel = _FakePanel(labels, D0 + 3 * WEEK)

    for bad_dates in ([D0, D0 + 2 * WEEK], [D0, D0]):
        with pytest.raises(ValueError, match="Missing, duplicated or future"):
            list(issue([(f"k{i}", _pack(d, groups)) for i, d in enumerate(bad_dates)], panel, SPEC))
    with pytest.raises(ValueError, match="Missing, duplicated or future"):
        list(issue([("k0", _pack(D0, groups))], _FakePanel(labels, D0 - timedelta(days=1)), SPEC))

    for bad_pack, msg in (
        (_pack(D0, [({"A": [0.1, 0.2], "B": [0.0, 0.2]}, {"A": [0.05, 0.0]})]), "Missing relative forecasts"),
        (_pack(D0, [({"A": [0.1, 0.2]}, {"A": [0.0, 0.0]}), ({"A": [0.1, 0.2]}, {"A": [0.0, 0.0]})]), "Duplicated asset"),
        (_pack(D0, groups, y_mean=[0.01]), "Missing training comparator"),
        (_pack(D0, [({"A": [0.1, 1.5]}, {"A": [0.0, 0.0]})]), "Malformed numeric forecast"),
    ):
        with pytest.raises(ValueError, match=msg):
            observations(bad_pack)

    bad_labels = {**labels, D0: {"A": [0.0, 0.2, 0.0, 0.0]}}
    seq = [(f"k{i}", _pack(D0 + i * WEEK, groups)) for i in range(4)]
    with pytest.raises(ValueError, match="Changed outcome membership"):
        list(issue(seq, _FakePanel(bad_labels, D0 + 3 * WEEK), SPEC))
    with pytest.raises(ValueError, match="Target date not yet known"):
        realized(panel, next(issue(seq[:1], panel, SPEC)), D0 + timedelta(days=8))
