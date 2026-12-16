"""针对 scripts/spot_demo_market.py 的公开 UTC 日线摄取、时钟与防重定向测试。"""

import io
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from scripts import spot_demo_market as market
from scripts.weekly_learning_store import digest, encode, publish


def _make_row(day, symbol_idx=0, overrides=None):
    """构造单日标准 12 字段 Binance K 线记录。"""
    open_ms = market.midnight(day)
    close_ms = open_ms + market.SPAN - 1
    base = 100.0 + symbol_idx
    row = [
        open_ms,
        f"{base:.2f}",
        f"{base + 8.0:.2f}",
        f"{base - 5.0:.2f}",
        f"{base + 3.0:.2f}",
        f"{1000.0 + symbol_idx:.2f}",
        close_ms,
        f"{(base + 1.5) * (1000.0 + symbol_idx):.2f}",
        50 + symbol_idx,
        f"{400.0 + symbol_idx:.2f}",
        f"{(base + 1.0) * (400.0 + symbol_idx):.2f}",
        "0",
    ]
    for key, val in (overrides or {}).items():
        row[int(key)] = val
    return row


def _make_fake_fetch(now_ms_fn, *, symbol_overrides=None, fail_symbols=None, on_klines=None):
    """构造线程安全的伪造 fetch：校验 _range 的 startTime/endTime/limit 并按交易对生成日线。"""
    symbol_overrides = symbol_overrides or {}
    fail_symbols = set(fail_symbols or ())
    lock = threading.Lock()
    kline_calls = []
    time_calls = []

    def fake_fetch(endpoint, **params):
        if endpoint == "time":
            with lock:
                time_calls.append(dict(params))
            return {"serverTime": now_ms_fn()}
        if endpoint != "klines":
            raise AssertionError(f"意外的公开路径调用: {endpoint}")

        symbol = params["symbol"]
        assert params["interval"] == "1d"
        assert symbol in market.SYMBOLS
        start_ms = params["startTime"]
        end_ms = params["endTime"]
        limit = params["limit"]
        assert start_ms % market.SPAN == 0
        assert limit >= 1
        assert end_ms == start_ms + limit * market.SPAN - 1

        with lock:
            kline_calls.append((symbol, start_ms, end_ms, limit))
            if on_klines is not None:
                on_klines(symbol, start_ms, end_ms, limit, len(kline_calls))

        if symbol in fail_symbols:
            raise market.FeedError(f"模拟缺失交易对: {symbol}")
        if symbol in symbol_overrides:
            return symbol_overrides[symbol](start_ms, end_ms, limit)

        sym_idx = market.SYMBOLS.index(symbol)
        start_day = market.utc_day(start_ms)
        rows = []
        for offset in range(limit):
            day = start_day + offset * market.DAY
            assert market.midnight(day) <= end_ms
            rows.append(_make_row(day, sym_idx))
        return rows

    fake_fetch.kline_calls = kline_calls
    fake_fetch.time_calls = time_calls
    return fake_fetch


def _utc_ms(day, hours=12, minutes=0, seconds=0, millis=0):
    return market.midnight(day) + ((hours * 3600 + minutes * 60 + seconds) * 1000) + millis


def test_sync_all_16_complete_closure_and_idempotent_prefix(tmp_path):
    """验证 16 个交易对完整 UTC 收盘日线归档与同日幂等前缀重跑。"""
    folder = tmp_path / "market"
    current_ms = _utc_ms(market.ANCHOR + 3 * market.DAY, hours=12)
    fetch = _make_fake_fetch(lambda: current_ms)

    first = market.sync(folder, fetch=fetch, now=lambda: current_ms)
    assert first["end"] == str(market.ANCHOR + 3 * market.DAY)
    assert first["added"] == 3
    assert first["days"] == 3
    assert first["symbols"] == 16
    assert first["verified_ms"] == current_ms
    assert len(fetch.kline_calls) == 16

    archived_rows = list(market.archived(folder))
    assert [d for d, _, _ in archived_rows] == [
        market.ANCHOR,
        market.ANCHOR + market.DAY,
        market.ANCHOR + 2 * market.DAY,
    ]
    for _, day_data, _ in archived_rows:
        assert set(day_data.keys()) == set(market.SYMBOLS)
    assert archived_rows[-1][2] == first["sha"]

    before_files = {p.name: p.read_bytes() for p in sorted((folder / "days").glob("*.json"))}
    assert len(before_files) == 3

    # 同一 UTC 日内晚些时刻重复同步应保持幂等，不新增日线且不请求 klines
    current_ms = _utc_ms(market.ANCHOR + 3 * market.DAY, hours=23, minutes=59)
    fetch_again = _make_fake_fetch(lambda: current_ms)
    second = market.sync(folder, fetch=fetch_again, now=lambda: current_ms)
    assert second["added"] == 0
    assert second["days"] == 3
    assert second["sha"] == first["sha"]
    assert fetch_again.kline_calls == []

    after_files = {p.name: p.read_bytes() for p in sorted((folder / "days").glob("*.json"))}
    assert after_files == before_files


def test_sync_utc_midnight_closure_uses_min_of_server_and_local(tmp_path):
    """服务器跨零点而本地仍在昨日时，end 取 min 从而不提前收盘当天。"""
    folder = tmp_path / "market"
    day2 = market.ANCHOR + market.DAY
    local_ms = _utc_ms(day2, hours=23, minutes=59, seconds=59, millis=500)
    server_ms = _utc_ms(day2 + market.DAY, hours=0, minutes=0, seconds=0, millis=500)

    fetch = _make_fake_fetch(lambda: server_ms)
    res = market.sync(folder, fetch=fetch, now=lambda: local_ms)
    assert res["end"] == str(day2)
    assert res["added"] == 1
    assert res["days"] == 1
    assert [d for d, _, _ in market.archived(folder)] == [market.ANCHOR]


def test_sync_restart_continuation_and_ignores_pending(tmp_path):
    """验证中断残留 .pending 不影响前缀校验，重启后仅补齐后续已收盘日线。"""
    folder = tmp_path / "market"
    day_stop = market.ANCHOR + 2 * market.DAY
    now_ms = _utc_ms(day_stop, hours=8)
    fetch1 = _make_fake_fetch(lambda: now_ms)
    first = market.sync(folder, fetch=fetch1, now=lambda: now_ms)
    assert first["days"] == 2

    prefix_files = {p.name: p.read_bytes() for p in sorted((folder / "days").glob("*.json"))}
    pending = folder / "days" / ".aborted-write.pending"
    pending.write_bytes(b"partial-uncommitted")

    day_end = market.ANCHOR + 4 * market.DAY
    now_ms_2 = _utc_ms(day_end, hours=6)
    fetch2 = _make_fake_fetch(lambda: now_ms_2)
    second = market.sync(folder, fetch=fetch2, now=lambda: now_ms_2)

    assert second["added"] == 2
    assert second["days"] == 4
    assert second["end"] == str(day_end)
    assert len(fetch2.kline_calls) == 16
    for _, start_ms, end_ms, limit in fetch2.kline_calls:
        assert start_ms == market.midnight(day_stop)
        assert end_ms == market.midnight(day_end) - 1
        assert limit == 2

    current_files = {p.name: p.read_bytes() for p in sorted((folder / "days").glob("*.json"))}
    for name, content in prefix_files.items():
        assert current_files[name] == content
    full = list(market.archived(folder, through=day_end))
    assert len(full) == 4
    assert full[-1][2] == second["sha"]


def test_sync_missing_single_symbol_publishes_no_partial_day(tmp_path):
    """单个交易对拉取失败或返回空时，整体 fail-closed 且不发布部分日线。"""
    folder = tmp_path / "market"
    day1_now = _utc_ms(market.ANCHOR + market.DAY, hours=10)
    market.sync(folder, fetch=_make_fake_fetch(lambda: day1_now), now=lambda: day1_now)
    before = sorted(p.name for p in (folder / "days").glob("*.json"))
    assert len(before) == 1

    day2_now = _utc_ms(market.ANCHOR + 2 * market.DAY, hours=10)
    fetch_missing = _make_fake_fetch(
        lambda: day2_now,
        symbol_overrides={"ATOMUSDT": lambda s, e, lim: []},
    )
    with pytest.raises(market.FeedError):
        market.sync(folder, fetch=fetch_missing, now=lambda: day2_now)

    after = sorted(p.name for p in (folder / "days").glob("*.json"))
    assert after == before

    # 显式抛错也应同样禁止部分发布
    fetch_err = _make_fake_fetch(lambda: day2_now, fail_symbols={"BTCUSDT"})
    with pytest.raises(market.FeedError):
        market.sync(folder, fetch=fetch_err, now=lambda: day2_now)
    assert sorted(p.name for p in (folder / "days").glob("*.json")) == before


def test_check_row_and_sync_reject_wrong_day_length_nan_and_bad_low(tmp_path):
    """验证字段数、日线时长、NaN/Inf、非字符串数字与最低价边界校验。"""
    day = market.ANCHOR
    valid = _make_row(day)
    assert market.check_row(valid, day) == valid

    bad_rows = [
        valid[:-1],  # 字段数不足
        _make_row(day, overrides={6: market.midnight(day) + market.SPAN - 2}),  # 收盘时间少 1ms
        _make_row(day, overrides={6: market.midnight(day) + market.SPAN}),  # 收盘时间越界
        _make_row(day, overrides={0: market.midnight(day + market.DAY)}),  # 开盘日不匹配
        _make_row(day, overrides={4: "NaN"}),  # NaN
        _make_row(day, overrides={2: "inf"}),  # Inf
        _make_row(day, overrides={1: "not-a-number"}),  # 非法数字文本
        _make_row(day, overrides={1: 100.0}),  # 价格字段必须为 str
        _make_row(day, overrides={3: "0.0"}),  # 最低价 <= 0
        _make_row(day, overrides={3: "-1.0"}),  # 负最低价
        _make_row(
            day, overrides={1: "100.0", 2: "110.0", 3: "101.0", 4: "105.0"}
        ),  # low > min(open, close)
        _make_row(
            day, overrides={1: "100.0", 2: "104.0", 3: "95.0", 4: "105.0"}
        ),  # high < max(open, close)
        _make_row(day, overrides={8: 0}),  # 成交笔数 <= 0
        _make_row(day, overrides={5: "100.0", 9: "101.0"}),  # 主动买入量大于总成交量
    ]
    for bad in bad_rows:
        with pytest.raises(market.FeedError):
            market.check_row(bad, day)

    # sync 层面：请求 2 天但某交易对仅返回 1 天或返回 3 天，必须拒绝且不落盘
    now_ms = _utc_ms(market.ANCHOR + 2 * market.DAY, hours=5)
    for returned_days in (1, 3):
        folder = tmp_path / f"len_{returned_days}"
        fetch = _make_fake_fetch(
            lambda: now_ms,
            symbol_overrides={
                "ETHUSDT": lambda s, e, lim, n=returned_days: [
                    _make_row(market.utc_day(s) + i * market.DAY, 9) for i in range(n)
                ]
            },
        )
        with pytest.raises(market.FeedError):
            market.sync(folder, fetch=fetch, now=lambda: now_ms)
        assert list((folder / "days").glob("*.json")) == []


def test_clock_and_sync_reject_stale_skewed_and_malformed_clocks(tmp_path):
    """验证 clock 与 sync 对陈旧时钟、超前时钟、超时及畸形响应的拦截。"""
    t0 = _utc_ms(market.ANCHOR + 2 * market.DAY, hours=12)

    def _seq_now(*values):
        it = iter(values)
        last = values[-1]

        def _fn():
            nonlocal last
            last = next(it, last)
            return last

        return _fn

    assert market.clock(fetch=lambda ep: {"serverTime": t0 + 10}, now=_seq_now(t0, t0 + 20)) == t0 + 10

    bad_payloads = [None, [], {}, {"serverTime": "123"}, {"serverTime": True}, {"serverTime": float(t0)}]
    for payload in bad_payloads:
        with pytest.raises(market.FeedError):
            market.clock(fetch=lambda ep, p=payload: p, now=_seq_now(t0, t0 + 10))

    # 服务器时间落后 start 超过 2000ms
    with pytest.raises(market.FeedError):
        market.clock(fetch=lambda ep: {"serverTime": t0 - 2001}, now=_seq_now(t0, t0 + 10))
    # 服务器时间超前 end 超过 2000ms
    with pytest.raises(market.FeedError):
        market.clock(fetch=lambda ep: {"serverTime": t0 + 2011}, now=_seq_now(t0, t0 + 10))
    # 请求耗时超过 18000ms
    with pytest.raises(market.FeedError):
        market.clock(fetch=lambda ep: {"serverTime": t0 + 18001}, now=_seq_now(t0, t0 + 18001))
    # end 与 stamp 差值超过 18000ms（end-start=18000 且 stamp=t0-1）
    with pytest.raises(market.FeedError):
        market.clock(fetch=lambda ep: {"serverTime": t0 - 1}, now=_seq_now(t0, t0 + 18000))
    # 本地时钟倒退 (end < start)
    with pytest.raises(market.FeedError):
        market.clock(fetch=lambda ep: {"serverTime": t0}, now=_seq_now(t0 + 50, t0))

    # 本地已归档到 day+2，若服务器时钟回退/陈旧到更早日期，sync 必须拒绝
    folder = tmp_path / "stale_sync"
    day2_ms = _utc_ms(market.ANCHOR + 2 * market.DAY, hours=10)
    market.sync(folder, fetch=_make_fake_fetch(lambda: day2_ms), now=lambda: day2_ms)

    stale_ms = _utc_ms(market.ANCHOR + market.DAY, hours=10)
    with pytest.raises(market.FeedError):
        market.sync(folder, fetch=_make_fake_fetch(lambda: stale_ms), now=lambda: stale_ms)


def test_archived_detects_corruption_duplicate_missing_and_premature_verify(tmp_path):
    """验证归档层对字节篡改、重算哈希但字段违规、超大文件、缺日、重日与提前收盘的拦截。"""

    def _build_3day_store(name):
        folder = tmp_path / name
        now_ms = _utc_ms(market.ANCHOR + 3 * market.DAY, hours=12)
        market.sync(folder, fetch=_make_fake_fetch(lambda: now_ms), now=lambda: now_ms)
        files = sorted((folder / "days").glob("*.json"))
        assert len(files) == 3
        return folder, files

    # 1. 字节篡改导致文件名 sha 不匹配
    f1, files1 = _build_3day_store("corrupt_bytes")
    raw = bytearray(files1[1].read_bytes())
    raw[-3] = ord("X")
    files1[1].write_bytes(bytes(raw))
    with pytest.raises(market.FeedError):
        list(market.archived(f1))

    # 2. 重算文件名 sha，但破坏 source / previous / verified_ms / 缺失单个交易对
    f2, files2 = _build_3day_store("tamper_fields")
    obj0 = json.loads(files2[0].read_bytes())
    for mutate in (
        lambda o: o.update(source="https://evil.example/klines"),
        lambda o: o.update(previous="wrong-prev"),
        lambda o: o.update(verified_ms=market.midnight(market.ANCHOR + market.DAY) - 1),
        lambda o: o["data"].pop("BTCUSDT"),
    ):
        bad_obj = json.loads(json.dumps(obj0))
        mutate(bad_obj)
        bad_raw = encode(bad_obj)
        files2[0].unlink()
        tampered = f2 / "days" / f"{market.ANCHOR}_{digest(bad_raw)}.json"
        publish(tampered, bad_raw)
        with pytest.raises(market.FeedError):
            list(market.archived(f2))
        tampered.unlink()
        publish(files2[0], encode(obj0))

    # 3. 超大归档文件 (> 64000 bytes)
    f3, files3 = _build_3day_store("oversize")
    big_raw = encode(obj0) + b" " * 64000
    files3[0].unlink()
    big_path = f3 / "days" / f"{market.ANCHOR}_{digest(big_raw)}.json"
    publish(big_path, big_raw)
    with pytest.raises(market.FeedError):
        list(market.archived(f3))

    # 4. 缺日：删除中间日线 & through 超出已归档范围
    f4, files4 = _build_3day_store("missing_day")
    files4[1].unlink()
    with pytest.raises(market.FeedError):
        list(market.archived(f4))
    with pytest.raises(market.FeedError):
        list(market.archived(f1, through=market.ANCHOR + 5 * market.DAY))

    # 5. 重日：同一天存在两个日线文件，archived 与 sync 均必须在拉取前 fail-closed
    f5, files5 = _build_3day_store("duplicate_day")
    dup_obj = json.loads(files5[0].read_bytes())
    dup_obj["verified_ms"] = dup_obj["verified_ms"] + 1
    dup_raw = encode(dup_obj)
    publish(f5 / "days" / f"{market.ANCHOR}_{digest(dup_raw)}.json", dup_raw)
    with pytest.raises(market.FeedError):
        list(market.archived(f5))

    later_ms = _utc_ms(market.ANCHOR + 4 * market.DAY, hours=12)
    fetch_no_call = _make_fake_fetch(lambda: later_ms)
    with pytest.raises(market.FeedError):
        market.sync(f5, fetch=fetch_no_call, now=lambda: later_ms)
    assert fetch_no_call.kline_calls == []


def test_sync_cancellation_stops_cleanly_and_allows_continuation(tmp_path):
    """验证启动前、并行拉取中与逐日发布中三种取消点均安全中止并支持后续续传。"""
    day2_ms = _utc_ms(market.ANCHOR + 2 * market.DAY, hours=10)

    # 1. 进入批处理前即取消
    f_before = tmp_path / "cancel_before"
    fetch_before = _make_fake_fetch(lambda: day2_ms)
    with pytest.raises(InterruptedError):
        market.sync(f_before, fetch=fetch_before, now=lambda: day2_ms, stopped=lambda: True)
    assert fetch_before.kline_calls == []
    assert list((f_before / "days").glob("*.json")) == []

    # 2. 并行拉取过程中取消
    f_pool = tmp_path / "cancel_pool"
    stop_flag = threading.Event()
    fetch_pool = _make_fake_fetch(
        lambda: day2_ms,
        on_klines=lambda _s, _st, _en, _lim, count: stop_flag.set() if count >= 2 else None,
    )
    with pytest.raises(InterruptedError):
        market.sync(f_pool, fetch=fetch_pool, now=lambda: day2_ms, stopped=stop_flag.is_set)
    assert list((f_pool / "days").glob("*.json")) == []

    # 3. 逐日发布循环中取消：第一天落盘后停止，第二天不落盘；重启后补齐第二天
    f_pub = tmp_path / "cancel_publish"

    def stop_on_second_day_publish():
        return len(list((f_pub / "days").glob("*.json"))) >= 1

    fetch_pub = _make_fake_fetch(lambda: day2_ms)
    with pytest.raises(InterruptedError):
        market.sync(f_pub, fetch=fetch_pub, now=lambda: day2_ms, stopped=stop_on_second_day_publish)

    partial = list(market.archived(f_pub))
    assert [d for d, _, _ in partial] == [market.ANCHOR]

    resumed = market.sync(f_pub, fetch=_make_fake_fetch(lambda: day2_ms), now=lambda: day2_ms)
    assert resumed["added"] == 1
    assert resumed["days"] == 2
    assert [d for d, _, _ in market.archived(f_pub)] == [market.ANCHOR, market.ANCHOR + market.DAY]


def test_public_denies_nonmarket_paths_and_cross_host_redirects(monkeypatch):
    """验证 public 拒绝非行情路径、安装 NoRedirect 并拦截跨主机重定向。"""

    def forbid_network(*args, **kwargs):
        raise AssertionError("非行情路径不得触发网络构造")

    monkeypatch.setattr(market, "build_opener", forbid_network)
    for bad_path in ("account", "order", "myTrades", "../sapi/v1/capital/config/getall", ""):
        with pytest.raises(ValueError) as exc_info:
            market.public(bad_path)
        assert type(exc_info.value) is ValueError

    # NoRedirect 直接拒绝重定向请求
    redirect_handler = market.NoRedirect()
    req = Request(market.PUBLIC + "time")
    assert (
        redirect_handler.redirect_request(
            req, None, 302, "Found", {"Location": "https://evil.example/"}, "https://evil.example/"
        )
        is None
    )

    class _FakeResp:
        def __init__(self, status, url, body):
            self.status = status
            self._url = url
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def geturl(self):
            return self._url

        def read(self, size=-1):
            return self._body[:size] if size >= 0 else self._body

    # 1. Opener 因 NoRedirect 抛出 302 HTTPError -> FeedError
    def opener_redirect(*handlers):
        assert any(isinstance(h, market.NoRedirect) for h in handlers)

        class _Opener:
            def open(self, request, timeout=15):
                raise HTTPError(
                    request.full_url,
                    302,
                    "Found",
                    {"Location": "https://evil.example/api/v3/time"},
                    io.BytesIO(b""),
                )

        return _Opener()

    monkeypatch.setattr(market, "build_opener", opener_redirect)
    with pytest.raises(market.FeedError):
        market.public("time")

    # 2. 响应 URL 被跨主机改写 -> FeedError
    def opener_cross_host(*handlers):
        assert any(isinstance(h, market.NoRedirect) for h in handlers)

        class _Opener:
            def open(self, request, timeout=15):
                return _FakeResp(200, "https://evil.example/api/v3/time", b'{"serverTime": 1000}')

        return _Opener()

    monkeypatch.setattr(market, "build_opener", opener_cross_host)
    with pytest.raises(market.FeedError):
        market.public("time")

    # 3. 非 200 状态码 -> FeedError
    def opener_non_200(*handlers):
        class _Opener:
            def open(self, request, timeout=15):
                return _FakeResp(301, request.full_url, b'{"serverTime": 1000}')

        return _Opener()

    monkeypatch.setattr(market, "build_opener", opener_non_200)
    with pytest.raises(market.FeedError):
        market.public("time")

    # 4. 正常 200 且同源同 URL 响应 -> 返回解析后的 JSON
    def opener_ok(*handlers):
        class _Opener:
            def open(self, request, timeout=15):
                return _FakeResp(200, request.full_url, json.dumps({"serverTime": 1790899200000}).encode())

        return _Opener()

    monkeypatch.setattr(market, "build_opener", opener_ok)
    assert market.public("time") == {"serverTime": 1790899200000}
