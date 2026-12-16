"""针对 scripts.spot_demo_ledger 的离线确定性单元测试（仅使用 tmp_path 与合成数据）。"""

from datetime import date
from decimal import Decimal
import json
import sqlite3
from types import SimpleNamespace

import pytest

from scripts import spot_demo_ledger as ledger_mod
from scripts import spot_demo_model as learner
from scripts.spot_demo_ledger import Ledger, owner, paper
from scripts.spot_demo_market import DAY, GROUPS, SYMBOLS, midnight
from scripts.spot_demo_wire import DemoError
from scripts.weekly_learning_store import digest, encode

DAY0 = date(2026, 10, 4)  # 周日固定 UTC 日期
DAY7 = DAY0 + 7 * DAY
TS0 = midnight(DAY0) + 60_000
TS7 = TS0 + ledger_mod.STEP
GROUPS_USDT = tuple(tuple(f"{symbol}USDT" for symbol in group) for group in GROUPS)
ACTIVE = {"BTCUSDT", "ETHUSDT", "NEARUSDT"}
PAIR = {"BTCUSDT", "ETHUSDT"}


def _daily_inputs(day):
    """构造仅内存态的合成日频信号输入，不访问磁盘与外部账户。"""
    weekly = str(learner.sunday(day))
    week = {
        "decision": weekly,
        "model": {"latest_bar": str(day - 9 * DAY), "y_mean": [0.0, 0.2]},
        "calibration": {
            "reason": "synthetic",
            "allowed": False,
            "last_observation": str(day - 9 * DAY),
        },
    }
    journal = SimpleNamespace(
        latest="weekly-key",
        load={"weekly-key": week}.__getitem__,
        versions={"weekly-key": {"telemetry": {"device": "cpu"}}},
    )
    feedback = {
        "key": "weekly-key",
        "decision": weekly,
        "policy": {head: {"weight": 0.5} for head in learner.HEADS},
    }
    return SimpleNamespace(end=day, groups=GROUPS_USDT), journal, feedback


def _synthetic_forecasts(day):
    """生成涵盖 BTC/ETH/NEAR 的合成组别预测（分组缩放到 75/25/50 与 half 50）。"""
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


def make_signal(
    monkeypatch,
    day,
    *,
    weekly_overrides=None,
    adverse_overrides=None,
    source="synthetic",
):
    """构建并通过 verify_signal 校验的合成信号及其内容摘要。"""
    monkeypatch.setattr(learner, "forecast", lambda panel, pack, d: _synthetic_forecasts(d))
    signal = learner.daily(*_daily_inputs(day), source, day)
    for symbol in ACTIVE:
        signal["values"]["weekly_return"][symbol] = [0.08, 0.04, 0.06]
        signal["values"]["adverse"][symbol] = [0.05, 0.05, 0.05]
    if weekly_overrides:
        for symbol, row in weekly_overrides.items():
            signal["values"]["weekly_return"][symbol] = list(row)
    if adverse_overrides:
        for symbol, row in adverse_overrides.items():
            signal["values"]["adverse"][symbol] = list(row)
    learner.verify_signal(signal, day)
    return signal, digest(encode(signal))


def make_quotes(ts, overrides=None):
    """生成全币种合成盘口报价。"""
    quotes = {
        symbol: {
            "symbol": symbol,
            "ts": ts,
            "bid": "100.00",
            "ask": "100.10",
            "quote_volume": "2000000",
            "bid_qty": "10",
            "ask_qty": "10",
        }
        for symbol in SYMBOLS
    }
    if overrides:
        for symbol, patch in overrides.items():
            quotes[symbol] = dict(quotes[symbol], **patch)
    return quotes


def test_ledger_sqlite_pragmas_wal_full_and_integrity(tmp_path):
    """验证账本启用 WAL、synchronous=FULL(2) 及 PRAGMA integrity_check=ok。"""
    ledger = Ledger(tmp_path)
    try:
        assert (tmp_path / "simulated.sqlite3").is_file()
        assert ledger.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert ledger.db.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert ledger.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        ledger.close()


def test_paper_half_vs_ai_and_negative_admission_vs_half(monkeypatch, tmp_path):
    """对比 paper.ai 与 paper.half：负预测与高下探风险仅拒 AI，不拒 half。"""
    signal, key = make_signal(
        monkeypatch,
        DAY0,
        weekly_overrides={"BTCUSDT": [-0.02, -0.02, -0.02]},
        adverse_overrides={"NEARUSDT": [0.25, 0.25, 0.25]},
    )
    quotes = make_quotes(TS0)
    ledger = Ledger(tmp_path)
    try:
        ai_summary = paper(ledger, "paper.ai", signal, key, quotes, TS0)
        half_summary = paper(ledger, "paper.half", signal, key, quotes, TS0)

        assert set(ai_summary["inventory"]) == {"ETHUSDT"}
        assert ai_summary["reasons"] == {
            "BTCUSDT": "预测未覆盖双边成本与价差",
            "NEARUSDT": "预计单币下探损失超过 10 USDT",
        }
        assert ai_summary["count"] == 1

        assert set(half_summary["inventory"]) == ACTIVE
        assert half_summary["reasons"] == {}
        assert half_summary["count"] == 3

        with pytest.raises(DemoError, match="本地模拟标识无效"):
            paper(ledger, "demo.invalid", signal, key, quotes, TS0)
    finally:
        ledger.close()


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"ts": TS0 - 6001}, "行情过期或缺失"),
        ({"ts": TS0 + 2001}, "行情过期或缺失"),
        ({"bid": "100.00", "ask": "100.50"}, "盘口价差过大"),
        ({"bid": "100.10", "ask": "100.00"}, "盘口价差过大"),
        ({"quote_volume": "999999.99"}, "24 小时成交额不足"),
    ],
)
def test_fresh_rejects_stale_spread_and_volume(patch, message):
    """验证行情过期、未来时间偏移、价差过大、倒挂盘口与成交额不足均被拒绝。"""
    quotes = make_quotes(TS0, {"BTCUSDT": patch})
    with pytest.raises(DemoError, match=message):
        ledger_mod.fresh(quotes["BTCUSDT"], "BTCUSDT", TS0)


def test_candidates_rejects_negative_and_out_of_range_adverse_dip(monkeypatch):
    """验证预测为负未覆盖成本或下探比例异常时 AI 候选集被剔除。"""
    signal, _ = make_signal(
        monkeypatch,
        DAY0,
        weekly_overrides={"BTCUSDT": [0.002, 0.002, -0.01]},
        adverse_overrides={"ETHUSDT": [-0.01, 0.0, -0.01], "NEARUSDT": [1.2, 1.2, 1.2]},
    )
    targets, reasons = ledger_mod.candidates(signal, make_quotes(TS0), TS0, half=False)
    assert targets == {}
    assert reasons == {
        "BTCUSDT": "预测未覆盖双边成本与价差",
        "ETHUSDT": "预计单币下探损失超过 10 USDT",
        "NEARUSDT": "预计单币下探损失超过 10 USDT",
    }


def test_paper_exact_decimal_fee_slip_once_no_early_sell_and_7d_roll(monkeypatch, tmp_path):
    """验证滑点与手续费按 Decimal 精确记账一次、未到期禁止卖出、7 日后按新鲜报价换仓。"""
    signal0, key0 = make_signal(monkeypatch, DAY0)
    quotes0 = make_quotes(TS0)
    signal7, key7 = make_signal(monkeypatch, DAY7, source="synthetic-7d")
    quotes7 = make_quotes(TS7, {s: {"bid": "104.00", "ask": "104.10"} for s in ACTIVE})

    nominals = {"BTCUSDT": Decimal("75"), "ETHUSDT": Decimal("25"), "NEARUSDT": Decimal("50")}
    ask0 = Decimal("100.10")
    px_buy0 = ask0 * (Decimal("1") + ledger_mod.SLIP)
    bid7 = Decimal("104.00")
    px_sell7 = bid7 * (Decimal("1") - ledger_mod.SLIP)
    ask7 = Decimal("104.10")
    px_buy7 = ask7 * (Decimal("1") + ledger_mod.SLIP)

    ledger = Ledger(tmp_path)
    try:
        summary0 = paper(ledger, "paper.ai", signal0, key0, quotes0, TS0)
        expected_inv0 = {s: nom / px_buy0 for s, nom in nominals.items()}
        expected_quote_buy0 = sum(q * px_buy0 for q in expected_inv0.values())
        expected_fee_buy0 = sum(ledger_mod.FEE * q * px_buy0 for q in expected_inv0.values())
        expected_cash0 = Decimal("10000") - expected_quote_buy0 - expected_fee_buy0

        cash0, inv0, fee0, other0 = ledger.allocation("paper.ai")
        assert cash0 == expected_cash0
        assert inv0 == expected_inv0
        assert fee0 == expected_fee_buy0
        assert other0 == {}
        assert Decimal(summary0["cash"]) == expected_cash0
        assert Decimal(summary0["fee"]) == expected_fee_buy0
        for row in ledger.rows("paper.ai"):
            receipt = json.loads(row["evidence"])
            qty = Decimal(receipt["qty"])
            assert Decimal(receipt["fees"]["USDT"]) == ledger_mod.FEE * qty * px_buy0
            assert Decimal(receipt["slippage"]) == abs(px_buy0 - ask0) * qty

        # 到期前 1ms 禁止卖出且不重复下单
        cycle0 = ledger.latest("paper.ai")
        with pytest.raises(DemoError, match="仅可到期卖出本实验持仓"):
            ledger.record("paper.ai", cycle0, "BTCUSDT", "SELL", TS7 - 1, inv0["BTCUSDT"], bid7)
        hold_summary = paper(ledger, "paper.ai", signal0, key0, make_quotes(TS7 - 1), TS7 - 1)
        assert hold_summary["count"] == 3
        assert ledger.allocation("paper.ai")[1] == expected_inv0

        # 7 天到期后以新鲜报价平仓旧仓并买入新一轮目标
        summary7 = paper(ledger, "paper.ai", signal7, key7, quotes7, TS7)
        expected_quote_sell7 = sum(q * px_sell7 for q in expected_inv0.values())
        expected_fee_sell7 = sum(ledger_mod.FEE * q * px_sell7 for q in expected_inv0.values())
        expected_inv7 = {s: nom / px_buy7 for s, nom in nominals.items()}
        expected_quote_buy7 = sum(q * px_buy7 for q in expected_inv7.values())
        expected_fee_buy7 = sum(ledger_mod.FEE * q * px_buy7 for q in expected_inv7.values())

        cash7, inv7, fee7, _ = ledger.allocation("paper.ai")
        assert cash7 == (
            expected_cash0
            + expected_quote_sell7
            - expected_fee_sell7
            - expected_quote_buy7
            - expected_fee_buy7
        )
        assert fee7 == expected_fee_buy0 + expected_fee_sell7 + expected_fee_buy7
        assert inv7 == expected_inv7
        assert summary7["count"] == 9
        assert summary7["deadline"] == TS7 + ledger_mod.STEP
        assert Decimal(summary7["cash"]) == cash7
        assert Decimal(summary7["fee"]) == fee7
    finally:
        ledger.close()


def test_idempotent_minute_marks_and_restart_no_duplicate(monkeypatch, tmp_path):
    """验证同分钟估值幂等与重启账本后不重复下单。"""
    signal, key = make_signal(monkeypatch, DAY0)
    quotes = make_quotes(TS0)

    ledger = Ledger(tmp_path)
    try:
        first = paper(ledger, "paper.ai", signal, key, quotes, TS0)
        same_min_quotes = make_quotes(TS0 + 10_000, {"BTCUSDT": {"bid": "100.20", "ask": "100.30"}})
        ledger.summary("paper.ai", same_min_quotes, TS0 + 10_000)
        marks_same = ledger.db.execute(
            "SELECT minute, ts, nav FROM marks WHERE owner=? ORDER BY minute",
            ("paper.ai",),
        ).fetchall()
        assert len(marks_same) == 1
        assert marks_same[0]["ts"] == TS0
        assert marks_same[0]["nav"] == first["nav"]

        next_min_quotes = make_quotes(TS0 + 60_000)
        ledger.summary("paper.ai", next_min_quotes, TS0 + 60_000)
        marks_next = ledger.db.execute(
            "SELECT minute, ts FROM marks WHERE owner=? ORDER BY minute",
            ("paper.ai",),
        ).fetchall()
        assert len(marks_next) == 2
    finally:
        ledger.close()

    restarted = Ledger(tmp_path)
    try:
        after_restart = paper(restarted, "paper.ai", signal, key, make_quotes(TS0 + 60_000), TS0 + 60_000)
        assert after_restart["count"] == 3
        assert after_restart["cash"] == first["cash"]
        assert after_restart["inventory"] == first["inventory"]
        with pytest.raises(DemoError, match="上一轮还有仓位或未结束"):
            restarted.begin("paper.ai", signal, key, TS0 + 60_000, make_quotes(TS0 + 60_000))
    finally:
        restarted.close()


def test_rejected_duplicate_intent_unknown_blocking_and_other_account(monkeypatch, tmp_path):
    """验证未对账/UNKNOWN 阻塞、拒绝回执、重复意图拦截与跨账户身份隔离。"""
    for bad_uid in (0, -5, "101", True):
        with pytest.raises(DemoError, match="模拟账户缺少稳定身份，拒绝自动执行"):
            owner(bad_uid)

    acct1, acct2 = owner(101), owner(102)
    assert acct1.startswith("demo.") and acct2.startswith("demo.") and acct1 != acct2

    signal, key = make_signal(monkeypatch, DAY0)
    quotes = make_quotes(TS0)
    ledger = Ledger(tmp_path)
    try:
        cycle1 = ledger.begin(acct1, signal, key, TS0, quotes)
        row = ledger.record(acct1, cycle1, "BTCUSDT", "BUY", TS0 + 1000, Decimal("0.5"), Decimal("100.10"))
        assert row["status"] == "INTENT" and row["evidence"] is None
        assert len(ledger.uncertain(acct1)) == 1
        assert len(ledger.uncertain()) == 1

        # 待对账状态阻塞新委托、新周期与净值确认
        with pytest.raises(DemoError, match="时序异常或尚待对账"):
            ledger.record(acct1, cycle1, "ETHUSDT", "BUY", TS0 + 2000, Decimal("0.2"), Decimal("100.10"))
        signal7, key7 = make_signal(monkeypatch, DAY7, source="synthetic-7d")
        with pytest.raises(DemoError, match="有待对账订单"):
            ledger.begin(acct1, signal7, key7, TS7, make_quotes(TS7))
        blocked_summary = ledger.summary(acct1, quotes, TS0 + 1000)
        assert blocked_summary["uncertain"] == 1
        assert blocked_summary["nav"] is None

        # UNKNOWN 无证明仍处于阻塞态，状态转换受约束
        ledger.reconcile(row, "UNKNOWN")
        assert len(ledger.uncertain(acct1)) == 1
        with pytest.raises(DemoError, match="不能把未完成的委托记为成交"):
            ledger.reconcile(row, "NEW", {"qty": "0", "quote": "0", "fees": {}})
        with pytest.raises(DemoError, match="订单状态未知"):
            ledger.reconcile(row, "FILLED")

        # 记为 REJECTED 后解除阻塞，资金与持仓不受影响，且不允许重复对账或重复下单
        ledger.reconcile(row, "REJECTED", {"qty": "0", "quote": "0", "fees": {}})
        assert ledger.uncertain(acct1) == []
        assert ledger.uncertain() == []
        assert ledger.allocation(acct1) == (Decimal("10000"), {}, Decimal(0), {})

        with pytest.raises(DemoError, match="订单已对账，不允许重复记账"):
            ledger.reconcile(row, "CANCELED", {"qty": "0", "quote": "0", "fees": {}})
        with pytest.raises(sqlite3.IntegrityError):
            ledger.record(acct1, cycle1, "BTCUSDT", "BUY", TS0 + 3000, Decimal("0.5"), Decimal("100.10"))
        assert len(ledger.rows(acct1)) == 1

        # 跨账户越权记录与越权对账均被拒绝
        with pytest.raises(DemoError, match="模拟委托归属不符"):
            ledger.record(acct2, cycle1, "BTCUSDT", "BUY", TS0 + 3000, Decimal("0.5"), Decimal("100.10"))
        with pytest.raises(DemoError, match="订单已对账，不允许重复记账"):
            ledger.reconcile(
                {"owner": acct2, "id": row["id"]}, "CANCELED", {"qty": "0", "quote": "0", "fees": {}}
            )
    finally:
        ledger.close()


def test_cross_lane_isolation(monkeypatch, tmp_path):
    """验证 paper.ai、paper.half 与不同 demo.* 账户在同库下状态与阻塞互不干扰。"""
    signal, key = make_signal(monkeypatch, DAY0)
    quotes = make_quotes(TS0)
    acct1, acct2 = owner(101), owner(102)

    ledger = Ledger(tmp_path)
    try:
        c1 = ledger.begin(acct1, signal, key, TS0, quotes)
        ledger.record(acct1, c1, "BTCUSDT", "BUY", TS0 + 1000, Decimal("0.5"), Decimal("100.10"))

        ai_summary = paper(ledger, "paper.ai", signal, key, quotes, TS0)
        half_summary = paper(ledger, "paper.half", signal, key, quotes, TS0)
        c2 = ledger.begin(acct2, signal, key, TS0, quotes)
        r2 = ledger.record(acct2, c2, "ETHUSDT", "BUY", TS0 + 1000, Decimal("0.2"), Decimal("100.10"))
        ledger.reconcile(r2, "FILLED", {"qty": "0.2", "quote": "20.02", "fees": {"USDT": "0.02002"}})

        assert [r["owner"] for r in ledger.uncertain()] == [acct1]
        assert ai_summary["uncertain"] == 0 and ai_summary["count"] == 3
        assert half_summary["uncertain"] == 0 and half_summary["count"] == 3
        assert ledger.allocation(acct2)[1] == {"ETHUSDT": Decimal("0.2")}
        assert ledger.allocation(acct1)[1] == {}
    finally:
        ledger.close()


def test_atomic_rollback_on_injected_reconcile_failure(monkeypatch, tmp_path):
    """验证 reconcile 阶段注入异常时整个原子事务（cycles 与 intents）完整回滚且数据库完好。"""
    signal, key = make_signal(monkeypatch, DAY0)
    quotes = make_quotes(TS0)
    ledger = Ledger(tmp_path)
    try:
        orig_reconcile = ledger.reconcile
        calls = 0

        def fail_on_second(row, status, proof=None):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected reconcile failure")
            return orig_reconcile(row, status, proof)

        monkeypatch.setattr(ledger, "reconcile", fail_on_second)
        with pytest.raises(RuntimeError, match="injected reconcile failure"):
            paper(ledger, "paper.ai", signal, key, quotes, TS0)

        assert ledger.latest("paper.ai") is None
        assert ledger.rows("paper.ai") == []
        assert ledger.uncertain("paper.ai") == []
        assert ledger.allocation("paper.ai") == (Decimal("10000"), {}, Decimal(0), {})
        assert not ledger.db.in_transaction
        assert ledger.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

        # 恢复正常后同一账户可重新执行并成功入账
        monkeypatch.setattr(ledger, "reconcile", orig_reconcile)
        recovered = paper(ledger, "paper.ai", signal, key, quotes, TS0)
        assert recovered["count"] == 3
    finally:
        ledger.close()
