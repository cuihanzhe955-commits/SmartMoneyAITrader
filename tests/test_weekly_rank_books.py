"""针对 weekly_rank_books 与 weekly_rank_development 的合成确定性单测。"""
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import mean

import pytest

from scripts.research_weekly_spot import drawdown
from scripts.weekly_budget_book import START, replay
from scripts.weekly_rank_books import portfolio, run_period
from scripts.weekly_rank_development import qualify

DAY = timedelta(days=1)


@dataclass(frozen=True)
class _Bar:
    """合成日线柱体，仅提供回放所需的 OHLC 与成交额字段。"""

    opening: float
    high: float
    low: float
    close: float
    quote: float = 10_000_000.0


def _make_series(start: date, prices: list[float]) -> dict[date, _Bar]:
    """根据起始日期与价格序列生成连续的合成行情字典。"""
    return {
        start + i * DAY: _Bar(opening=p, high=p, low=p, close=p)
        for i, p in enumerate(prices)
    }


def _two_books_data():
    """构造两本最佳周收益位于不同周的合成账本及其公共起始日期。"""
    d0 = date(2026, 1, 5)
    # 账本 A：第 0 周上涨 (+2000)，第 1 周回撤 (-1000)
    prices_a = [
        100.0, 100.0,
        108.0, 116.0, 124.0, 132.0, 140.0, 140.0, 140.0,
        136.0, 132.0, 128.0, 124.0, 120.0, 120.0, 120.0, 120.0,
    ]
    # 账本 B：第 0 周下跌 (-1000)，第 1 周上涨 (+2000)
    prices_b = [
        100.0, 100.0,
        96.0, 92.0, 88.0, 84.0, 80.0, 80.0, 80.0,
        88.0, 96.0, 104.0, 112.0, 120.0, 120.0, 120.0, 120.0,
    ]
    book_a = replay(
        {"AAA": _make_series(d0, prices_a)},
        d0,
        [{"AAA": 5_000.0}, {"AAA": 7_000.0}],
        (0, 0),
        mode="weekly",
    )
    book_b = replay(
        {"BBB": _make_series(d0, prices_b)},
        d0,
        [{"BBB": 5_000.0}, {"BBB": 4_000.0}],
        (0, 0),
        mode="weekly",
    )
    return d0, prices_b, book_a, book_b


def test_run_period_sensitivity_only_omits_pair():
    """仅传入 ai_net/half_net 敏感性组时应输出 summary 且跳过 pair 计算。"""
    d0 = date(2026, 1, 5)
    up = [100.0 + i for i in range(20)]
    flat = [100.0] * 20
    tape = {
        "AAA": _make_series(d0, up),
        "BBB": _make_series(d0, flat),
        "CCC": _make_series(d0, up),
        "DDD": _make_series(d0, flat),
    }
    groups = [
        {
            "symbols": ["AAA", "BBB"],
            "start": str(d0),
            "weekly": [
                {"targets": {"ai": {"AAA": 1000.0, "BBB": 500.0}, "half": {"AAA": 500.0, "BBB": 500.0}}},
                {"targets": {"ai": {"AAA": 1000.0, "BBB": 500.0}, "half": {"AAA": 500.0, "BBB": 500.0}}},
            ],
        },
        {
            "symbols": ["CCC", "DDD"],
            "start": str(d0),
            "weekly": [
                {"targets": {"ai": {"CCC": 1000.0, "DDD": 500.0}, "half": {"CCC": 500.0, "DDD": 500.0}}},
                {"targets": {"ai": {"CCC": 1000.0, "DDD": 500.0}, "half": {"CCC": 500.0, "DDD": 500.0}}},
            ],
        },
    ]

    result = run_period(tape, groups, (10, 5), ("ai_net", "half_net"))

    assert result["invalid"] == []
    assert set(result["summary"]) == {"ai_net", "half_net"}
    assert result["summary"]["ai_net"]["valid"] is True
    assert result["summary"]["half_net"]["valid"] is True
    assert result["summary"]["ai_net"]["net"] > result["summary"]["half_net"]["net"] > 0.0
    assert "pair" not in result
    assert "by_group" not in result
    assert "books" not in result
    assert "total" not in result


def test_portfolio_recomputes_synchronized_average_dd():
    """两本错峰盈利账本合并时应按同步均线重算 DD，而非简单平均各账本 DD。"""
    _, _, book_a, book_b = _two_books_data()

    assert book_a["weeks"][0]["net"] > book_a["weeks"][1]["net"]
    assert book_b["weeks"][1]["net"] > book_b["weeks"][0]["net"]

    combined = portfolio([book_a, book_b])
    expected_dd = drawdown(((m["high"], m["low"]) for m in combined["marks"]), START)

    assert combined["valid"] is True
    assert combined["net"] == pytest.approx(1_000.0)
    assert combined["weeks"][0]["net"] == pytest.approx(500.0)
    assert combined["weeks"][1]["net"] == pytest.approx(500.0)
    assert combined["dd"] == pytest.approx(expected_dd)
    assert 0.0 < combined["dd"] < min(book_a["dd"], book_b["dd"])
    assert combined["dd"] < mean([book_a["dd"], book_b["dd"]])


def test_portfolio_refuses_invalid_or_misaligned_books():
    """空列表、无效账本或日期/长度不一致的账本均应被拒绝而不得静默合并。"""
    d0, prices_b, book_a, _ = _two_books_data()

    assert portfolio([]) == {"valid": False}
    assert portfolio([book_a, {"valid": False, "reason": "no fill"}]) == {"valid": False}

    shifted = replay(
        {"BBB": _make_series(d0 + DAY, prices_b)},
        d0 + DAY,
        [{"BBB": 5_000.0}, {"BBB": 4_000.0}],
        (0, 0),
        mode="weekly",
    )
    with pytest.raises(ValueError, match="Misaligned independent sleeve"):
        portfolio([book_a, shifted])

    shorter = replay(
        {"BBB": _make_series(d0, prices_b)},
        d0,
        [{"BBB": 5_000.0}],
        (0, 0),
        mode="weekly",
    )
    with pytest.raises(ValueError):
        portfolio([book_a, shorter])


def _passing_qualify_inputs():
    """构造所有风控与质量门控均通过且 PnL 为正的 qualify 基准输入。"""
    metrics = {
        "weeks": 35,
        "rotations": [{"realized": 0.02, "dip": -0.01}],
        "mse": {"return": 0.01, "flat_return": 0.02, "dip": 0.01, "flat_dip": 0.02},
    }

    def make_case():
        return {
            "summary": {
                "ai": {"valid": True, "net": 500.0, "dd": 4.0},
                "half": {"valid": True, "net": 200.0, "dd": 5.0},
                "shuffled": {"valid": True, "net": 100.0, "dd": 6.0},
            },
            "pair": {
                "excess": 300.0,
                "top_ai": {"ai": {"net": 350.0}},
                "top_excess": {"excess": 150.0},
                "interval": [50.0, 550.0],
            },
            "by_group": [{"excess": 75.0} for _ in range(4)],
        }

    cases = {"base": make_case(), "stress": make_case()}
    variants = {
        "summary": {
            f"{kind}_{mode}": {
                "valid": True,
                "net": 400.0 if kind == "ai" else 200.0,
            }
            for mode in ("net", "daily", "lag")
            for kind in ("ai", "half")
        }
    }
    phase = [
        {"offset": j, "pair": {"excess": 40.0 if j <= 4 else -10.0}}
        for j in range(1, 7)
    ]
    contrib = {"without_coin": {"BTC": 100.0, "ETH": 120.0}}
    return metrics, cases, variants, phase, contrib


def test_qualify_passes_when_all_controls_hold():
    """所有指标均满足阈值时 qualify 应全部返回 True。"""
    gates = qualify(*_passing_qualify_inputs())
    assert all(gates.values()) is True


@pytest.mark.parametrize(
    ("mutator", "expected_false"),
    [
        (lambda m, c, v, p, cb: v["summary"]["ai_lag"].__setitem__("valid", False), "lag"),
        (lambda m, c, v, p, cb: v["summary"]["ai_lag"].__setitem__("net", 150.0), "lag"),
        (
            lambda m, c, v, p, cb: p.__setitem__(
                slice(None),
                [{"offset": j, "pair": {"excess": 40.0 if j <= 3 else -10.0}} for j in range(1, 7)],
            ),
            "calendar",
        ),
        (lambda m, c, v, p, cb: c["stress"].pop("pair"), "stress"),
        (lambda m, c, v, p, cb: c["stress"]["pair"]["top_excess"].__setitem__("excess", -10.0), "stress"),
        (lambda m, c, v, p, cb: cb["without_coin"].__setitem__("BTC", -5.0), "no_coin_dependency"),
        (lambda m, c, v, p, cb: cb.clear(), "no_coin_dependency"),
        (lambda m, c, v, p, cb: m["mse"].clear(), "return_error"),
        (lambda m, c, v, p, cb: m["rotations"][0].__setitem__("dip", 0.01), "realized_downside"),
        (lambda m, c, v, p, cb: c["stress"]["pair"].__setitem__("interval", [-5.0, 550.0]), "paired_interval"),
        (
            lambda m, c, v, p, cb: c["stress"].__setitem__(
                "by_group",
                [{"excess": 75.0}, {"excess": 75.0}, {"excess": -10.0}, {"excess": -10.0}],
            ),
            "breadth",
        ),
    ],
)
def test_qualify_rejects_negative_or_missing_metric_despite_positive_pnl(mutator, expected_false):
    """即便主策略 PnL 为正，缺失或负向的关键风控/敏感性/日历指标仍须被 qualify 拒绝。"""
    metrics, cases, variants, phase, contrib = _passing_qualify_inputs()
    mutator(metrics, cases, variants, phase, contrib)

    gates = qualify(metrics, cases, variants, phase, contrib)

    assert cases["base"]["summary"]["ai"]["net"] > 0.0
    assert cases["stress"]["summary"]["ai"]["net"] > 0.0
    assert gates[expected_false] is False
    assert all(gates.values()) is False
