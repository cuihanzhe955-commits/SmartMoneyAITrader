"""Run the bundled spot desk against a synthetic Qt bridge, without a server."""

import json
import unittest
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

BUNDLE = Path(__file__).resolve().parents[1] / "frontend" / "spot-dist"
NOW = 1_700_000_000_000
PRIVATE_VALUES = ("87,654.32", "76,543.21", "65,432.10", "54,321.1234", "0.98765432")


def quote(last, age):
    return {
        "last": last,
        "bid": last - 1,
        "ask": last + 1,
        "bid_qty": 2,
        "ask_qty": 3,
        "ts": NOW - age,
        "quote_volume": 400_000,
        "change_pct": 2.5,
    }


def snapshot():
    return {
        "now": NOW,
        "symbols": ["BTCUSDT", "ETHUSDT"],
        "selected": "BTCUSDT",
        "ticks": 17,
        "feed": "WebSocket",
        "loading": False,
        "learning": "合成观察夹具",
        "quotes": {"BTCUSDT": quote(42000, 1000), "ETHUSDT": quote(2200, 9000)},
        "sources": {"BTCUSDT": "WebSocket", "ETHUSDT": "WebSocket"},
        "clock": {"enabled": True, "verified": True, "offset": 0, "at": NOW},
        "tape": {"totals": {}, "evaluation": {}, "rows": {}},
        "tape_note": "合成数据",
        "weekly": {"weekly": "2023-W46", "device": "cpu", "decision": "合成评分", "targets": {}},
        "learned": {},
        "local": {"paper.ai": {"nav": 10001}, "paper.half": {"nav": 9998}},
        "local_note": {},
        "book": {"nav": 76543.21, "cash": "65432.10", "fee": "0.98765", "inventory": {}},
        "trades": {
            "demo": [
                {
                    "ts": NOW - 5000,
                    "sym": "BTCUSDT",
                    "side": "BUY",
                    "status": "FILLED",
                    "px": "54321.1234",
                    "qty": "1",
                    "amount": "54321.1234",
                    "fees": {"USDT": "0.98765432"},
                }
            ]
        },
        "account": {
            "connected": True,
            "ready": True,
            "tested": False,
            "free": "87654.32",
            "open": 0,
            "unresolved": 0,
        },
        "checked_at": NOW,
        "busy": False,
        "armed": False,
        "demo_service": {"phase": "idle", "last_step": None, "read_retries": 0},
        "demo_note": "合成账户状态",
        "messages": [],
        "history": {
            "points": [[NOW - 60000, 42000], [NOW, 42001]],
            "daily": [[NOW - 172800000, 41000], [NOW - 86400000, 42000], [NOW, 42100]],
            "evaluated": 0,
            "missing": 0,
            "trained": 0,
            "breaks": 0,
        },
    }


BRIDGE = """
    window.fixture = {snapshot: SNAPSHOT, actions: [], reads: [], failure: false};
    window.qt = {webChannelTransport: {}};
    window.QWebChannel = function (transport, ready) {
        if (transport !== window.qt.webChannelTransport) throw new Error('Unknown transport');
        const state = window.fixture;
        ready({objects: {desk: {
            read(symbol, done) {
                state.reads.push(symbol);
                const data = {...state.snapshot, selected: symbol};
                if (symbol !== 'BTCUSDT') delete data.history;
                setTimeout(() => done(state.failure ? '{' : JSON.stringify(data)), 0);
            },
            act(action, done) {
                state.actions.push(action);
                setTimeout(() => done('合成回执 · ' + action), 0);
            },
        }}});
    };
"""


@contextmanager
def desk_page(browser, width, height, *, mock_bridge=True):
    context = browser.new_context(
        viewport={"width": width, "height": height}, service_workers="block", offline=True
    )
    requests = []
    errors = []

    def block_external(route):
        url = route.request.url
        if url.startswith(("about:", "data:")):
            route.continue_()
        else:
            route.abort()

    def block_socket(socket):
        requests.append(socket.url)
        socket.close()

    def observe_request(request):
        if not request.url.startswith(("about:", "data:")):
            requests.append(request.url)

    context.route("**/*", block_external)
    context.route_web_socket("**/*", block_socket)
    page = context.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    context.on("request", observe_request)
    try:
        page.set_content('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><div id="root"></div>')
        page.add_style_tag(path=str(BUNDLE / "desk.css"))
        if mock_bridge:
            page.add_script_tag(content=BRIDGE.replace("SNAPSHOT", json.dumps(snapshot())))
        page.add_script_tag(path=str(BUNDLE / "desk.js"))
        yield page
    finally:
        context.close()
        if requests or errors:
            raise AssertionError(f"Unexpected requests: {requests}; page errors: {errors}")


class SpotDeskBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = cls.enterClassContext(sync_playwright())
        cls.browser = playwright.chromium.launch(channel="chrome", headless=True)
        cls.addClassCleanup(cls.browser.close)

    def check_bounds(self, page):
        overflow = page.evaluate("""() => {
            const width = document.documentElement.clientWidth;
            const elements = document.querySelectorAll(
                'html, body, .desktop, .bar, .desk-content, .layout, .stage, .panel, .foot');
            return [...elements].flatMap(el => {
                const bounds = el.getBoundingClientRect();
                return el.scrollWidth > el.clientWidth + 1 || bounds.left < -1 || bounds.right > width + 1
                    ? [`${el.className || el.tagName}: ${el.scrollWidth}/${el.clientWidth}, ${bounds.left}:${bounds.right}`]
                    : [];
            });
        }""")
        self.assertEqual(overflow, [])

    def go(self, page, title):
        button = page.get_by_role("navigation", name="工作台导航").get_by_role("button", name=title)
        button.click()
        expect(button).to_have_attribute("aria-current", "page")
        if title == "市场总览":
            expect(page.get_by_role("heading", name="现货市场")).to_be_visible()
        else:
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()

    def check_private(self, page):
        dom = page.locator("#root").inner_html()
        for value in PRIVATE_VALUES:
            self.assertNotIn(value, dom)
            self.assertNotIn(value.replace(",", ""), dom)

    def test_viewports_navigation_and_no_automatic_actions(self):
        for width, height in (
            (1920, 1080),
            (1366, 768),
            (1024, 680),
            (854, 648),
            (746, 600),
            (650, 560),
            (560, 480),
        ):
            with (
                self.subTest(viewport=f"{width}x{height}"),
                desk_page(self.browser, width, height) as page,
            ):
                expect(page.get_by_role("heading", name="现货市场")).to_be_visible()
                self.check_bounds(page)
                expect(page.locator(".private-funds")).to_have_text("••••••")
                page.get_by_role("button", name="查看委托详情").click()
                expect(page.locator(".trade-detail")).to_contain_text("金额已隐藏")
                self.check_private(page)
                self.go(page, "资产与成交")
                demo = page.get_by_role("button", name="币安 Demo", exact=False)
                demo.click()
                expect(demo).to_have_attribute("aria-pressed", "true")
                self.check_bounds(page)
                self.check_private(page)
                self.go(page, "模型学习")
                self.check_bounds(page)
                self.go(page, "模拟账户")
                expect(page.locator(".balance strong")).to_have_text("••••••")
                self.check_bounds(page)
                self.check_private(page)
                self.go(page, "市场总览")
                self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_quote_feedback_is_observational_and_has_no_money_or_action(self):
        for width, height in ((1366, 768), (560, 480)):
            with self.subTest(width=width), desk_page(self.browser, width, height) as page:
                self.go(page, "模型学习")
                panel = page.locator(".study")
                expect(panel).to_have_count(0)
                page.evaluate("""() => {
                    const s = fixture.snapshot;
                    s.feedback = {phase:'collecting', start:s.now-10000, ts:s.now, scored:0, issued:2,
                        trained:0, pending:2, missed:0, signals:0, capable:0, profitable:0,
                        raw:null, calibrated:null, flat:null};
                }""")
                expect(panel).to_contain_text("还没有到期")
                expect(panel).to_contain_text("采集中")
                page.evaluate("""() => Object.assign(fixture.snapshot.feedback, {phase:'complete',
                    scored:2, trained:1, pending:0, raw:.002, calibrated:.0015, flat:.001, capable:1})""")
                expect(panel).to_contain_text("已结束")
                expect(panel.locator(".study-bar strong")).to_have_text(["20.00 bp", "15.00 bp", "10.00 bp"])
                expect(panel).to_contain_text("暂未覆盖双边成本")
                expect(panel.locator("button")).to_have_count(0)
                self.check_bounds(page)
                self.check_private(page)
                page.evaluate("() => fixture.snapshot.feedback.phase = 'stale'")
                expect(panel).to_contain_text("更新中断")
                self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_demo_wallet_uses_free_spot_balance_and_excludes_resets_from_pnl(self):
        with desk_page(self.browser, 1366, 768) as page:
            self.go(page, "资产与成交")
            page.evaluate("""() => {
                const s = fixture.snapshot;
                s.account.free = "100.00";
                s.book.nav = 10001.2345;
                s.book.cash = "9987.65";
            }""")
            card = page.locator(".ledger-choices button").last
            card.click()
            expect(card).to_contain_text("现货可用")
            expect(page.locator(".demo-wallet .balance strong")).to_have_text("••••••")
            expect(page.locator(".ledger-layout")).not_to_contain_text("初始 10,000")
            page.get_by_role("button", name="显示金额", exact=True).click()
            panel = page.locator(".demo-wallet .balance strong")
            expect(panel).to_have_text("100.00")
            expect(card.locator(".ledger-amount")).to_have_text("100.00 USDT")
            page.evaluate("fixture.snapshot.account.free='5000.00'")
            expect(panel).to_have_text("5,000.00")
            expect(card.locator(".ledger-amount")).to_have_text("5,000.00 USDT")
            layout = page.locator(".ledger-layout")
            expect(layout).to_contain_text("+1.2345")
            expect(layout).not_to_contain_text("9,987.65")
            expect(card).not_to_contain_text("10,001.23")
            page.evaluate("fixture.snapshot.account.unresolved = 1")
            expect(panel).to_have_text("—")
            expect(card).to_contain_text("请重新核对")
            page.evaluate("fixture.snapshot.account.connected = false; fixture.snapshot.account.unresolved = 0")
            expect(page.locator(".demo-wallet")).to_contain_text("连接币安 Demo 后查看")
            expect(card).not_to_contain_text("5,000.00")
            page.locator(".ledger-choices button").first.click()
            expect(layout).to_contain_text("初始 10,000 USDT")
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_period_symbol_and_empty_state(self):
        with desk_page(self.browser, 1366, 768) as page:
            chart = page.locator(".market-chart")
            expect(chart.get_by_role("img", name="3 个采样点，0 处中断")).to_be_visible()
            page.get_by_role("button", name="30m", exact=True).click()
            expect(page.get_by_role("button", name="30m", exact=True)).to_have_attribute(
                "aria-pressed", "true"
            )
            expect(chart.get_by_role("img", name="2 个采样点，0 处中断")).to_be_visible()
            query = page.get_by_role("textbox", name="搜索币种")
            query.fill("none")
            expect(page.get_by_text("未找到对应交易对")).to_be_visible()
            query.fill("ETH/USDT")
            eth = page.locator(".watch-row", has_text="ETH")
            eth.click()
            expect(eth).to_have_attribute("aria-pressed", "true")
            expect(chart.get_by_role("heading", name="ETH / USDT")).to_be_visible()
            expect(chart.get_by_text("报价已过期", exact=True)).to_be_visible()
            expect(chart.get_by_text("等待有效采样记录")).to_be_visible()
            self.assertEqual(page.evaluate("fixture.reads.at(-1)"), "ETHUSDT")
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_balance_toggle_and_mocked_controls(self):
        with desk_page(self.browser, 1366, 768) as page:
            self.go(page, "模拟账户")
            toggle = page.get_by_role("button", name="显示或隐藏模拟余额")
            toggle.click()
            expect(page.locator(".balance strong")).to_have_text(PRIVATE_VALUES[0])
            toggle.click()
            expect(page.locator(".balance strong")).to_have_text("••••••")
            self.check_private(page)
            cases = (
                ("核对账户", "sync"),
                ("验证委托 · 不成交", "test"),
                ("官方模拟密钥管理", "manage"),
                ("断开连接", "disconnect"),
            )
            for label, action in cases:
                page.get_by_role("button", name=label, exact=True).click()
                expect(page.get_by_role("alert")).to_contain_text(f"合成回执 · {action}")
                page.get_by_role("button", name="关闭提示").click()
            page.evaluate("fixture.snapshot.account.tested = true")
            expect(page.get_by_role("button", name="启动官方模拟", exact=True)).to_be_enabled()
            self.assertEqual(page.evaluate("fixture.actions"), [action for _, action in cases])
            page.evaluate("fixture.snapshot.account.connected = false")
            page.get_by_role("button", name="连接模拟账户", exact=True).click()
            expect(page.get_by_role("alert")).to_contain_text("合成回执 · connect")
            self.assertEqual(
                page.evaluate("fixture.actions"), [action for _, action in cases] + ["connect"]
            )

    def test_small_screen_symbol_selector_keyboard_and_running_status(self):
        with desk_page(self.browser, 560, 480) as page:
            selector = page.get_by_role("combobox", name="切换图表交易对")
            selector.select_option("ETHUSDT")
            expect(page.get_by_text("报价已过期", exact=True)).to_be_visible()
            selector.select_option("BTCUSDT")
            expect(page.locator(".market-chart .plot svg")).to_be_visible()
            page.evaluate("""() => {
                fixture.snapshot.armed = true;
                fixture.snapshot.demo_service = {phase:"running", last_step:fixture.snapshot.now};
                fixture.snapshot.account.tested = true;
            }""")
            pause = page.locator("header .stop-shortcut")
            expect(pause).to_have_text("暂停模拟")
            expect(page.locator(".account-link")).to_contain_text("模拟运行中")
            selector.blur()
            for pos, label in enumerate(("市场总览", "资产与成交", "模型学习", "模拟账户"), 1):
                page.keyboard.press(f"Control+{pos}")
                expect(page.locator("nav button[aria-current]")).to_have_text(label)
                page.locator(".desk-content").evaluate("el => el.scrollTop = el.scrollHeight")
                expect(pause).to_be_in_viewport(ratio=1)
                self.check_bounds(page)
                self.check_private(page)
            self.assertEqual(page.evaluate("fixture.actions"), [])
            pause.click()
            expect(page.get_by_role("alert")).to_contain_text("合成回执 · pause")
            self.assertEqual(page.evaluate("fixture.actions"), ["pause"])

    def test_tray_masks_balances_and_does_not_change_execution(self):
        with desk_page(self.browser, 870, 620) as page:
            self.go(page, "模拟账户")
            page.get_by_role("button", name="显示或隐藏模拟余额").click()
            expect(page.locator(".balance strong")).to_have_text(PRIVATE_VALUES[0])
            page.get_by_role("button", name="收至系统托盘").click()
            expect(page.locator(".balance strong")).to_have_text("••••••")
            self.check_private(page)
            page.evaluate(
                "fixture.snapshot.armed = true; fixture.snapshot.demo_service.phase = 'running'"
            )
            expect(page.locator(".stop-shortcut")).to_be_visible()
            self.check_bounds(page)
            self.go(page, "资产与成交")
            selected = page.locator(".ledger-choice[aria-pressed='true']")
            expect(selected).to_contain_text("币安 Demo")
            self.go(page, "市场总览")
            page.locator(".metric-number").first.click()
            expect(selected).to_contain_text("AI 策略")
            self.go(page, "市场总览")
            page.get_by_title("查看固定半仓账本").click()
            expect(selected).to_contain_text("固定半仓")
            self.assertEqual(page.evaluate("fixture.actions"), ["tray"])

    def test_hidden_renderer_stops_polling_and_restores_fresh_masked_state(self):
        with desk_page(self.browser, 1366, 768) as page:
            self.go(page, "模拟账户")
            page.get_by_role("button", name="显示或隐藏模拟余额").click()
            expect(page.locator(".balance strong")).to_have_text(PRIVATE_VALUES[0])
            page.evaluate("""() => {
                window.fixtureVisible = value => {
                    Object.defineProperty(document, 'hidden', {value: !value, configurable: true});
                    document.dispatchEvent(new Event('visibilitychange'));
                };
                fixtureVisible(false);
            }""")
            expect(page.locator(".desktop")).to_have_count(0)
            self.check_private(page)
            reads = page.evaluate("fixture.reads.length")
            page.wait_for_timeout(1100)  # Longer than one 800 ms refresh period.
            self.assertEqual(page.evaluate("fixture.reads.length"), reads)
            page.evaluate(
                "fixture.snapshot.armed = true; fixture.snapshot.demo_service.phase = 'running'; fixtureVisible(true)"
            )
            expect(page.locator(".balance strong")).to_have_text("••••••")
            expect(page.locator(".account-link")).to_contain_text("模拟运行中")
            self.check_private(page)
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_fresh_public_feed_cannot_hide_stale_or_paused_execution(self):
        with desk_page(self.browser, 560, 480) as page:
            expect(page.locator(".desktop")).to_be_visible()
            page.evaluate("""() => {
                const s = fixture.snapshot;
                s.armed = s.account.tested = true;
                s.demo_service = {phase: "starting", last_step: null};
            }""")
            status = page.locator(".account-link")
            expect(status).to_contain_text("启动核验中")
            page.evaluate("fixture.snapshot.demo_service.phase = 'unconfirmed'")
            expect(page.get_by_role("status")).to_contain_text("官方模拟执行状态待核验")
            expect(status).to_contain_text("状态待核验")
            expect(page.locator(".account-link.active")).to_have_count(0)
            expect(page.locator(".stop-shortcut")).to_be_in_viewport(ratio=1)
            status.click()
            expect(page.get_by_text("最近执行检查", exact=True)).to_be_visible()
            self.check_bounds(page)
            page.evaluate("""() => {
                const s = fixture.snapshot;
                s.armed = false;
                s.demo_service.phase = "paused";
                s.demo_note = "定期对账失败，模拟已暂停";
            }""")
            expect(status).to_contain_text("模拟已暂停")
            expect(page.locator(".info-box")).to_contain_text("定期对账失败")
            expect(page.locator(".stop-shortcut")).to_have_count(0)
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_funding_hint_is_separate_from_order_test_and_never_exposes_balance(self):
        with desk_page(self.browser, 560, 480) as page:
            expect(page.locator(".desktop")).to_be_visible()
            page.evaluate("""() => {
                const s = fixture.snapshot;
                s.weekly.targets = {BTCUSDT: 50};
                s.account.free = '2.718281828';
                s.account.tested = true;
                s.armed = true;
                s.demo_service.phase = "running";
            }""")
            status = page.get_by_role("status")
            expect(status).to_contain_text("策略最小档 25 USDT")
            expect(page.locator(".stop-shortcut")).to_be_in_viewport(ratio=1)
            status.get_by_role("button", name="查看状态").click()
            expect(page.locator(".funding-note")).to_contain_text("无需存入真钱")
            expect(page.locator(".balance strong")).to_have_text("••••••")
            self.assertNotIn("2.718", page.locator("#root").inner_html())
            self.check_bounds(page)
            page.evaluate("fixture.snapshot.account.free = '38.17'")
            expect(status).to_contain_text("今日最小目标 50 USDT")
            page.evaluate("fixture.snapshot.account.unresolved = 1")
            expect(status).to_contain_text("存在未确认的模拟委托")
            expect(page.locator(".funding-note")).to_have_count(0)
            page.evaluate(
                "fixture.snapshot.account.unresolved = 0; fixture.snapshot.account.free = null"
            )
            expect(status).to_have_count(0)
            page.evaluate("fixture.snapshot.account.free = '0'")
            expect(status).to_contain_text("买入资金不足")
            page.evaluate("fixture.snapshot.account.free = '100'")
            expect(status).to_have_count(0)
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_cost_hint_uses_lower_prediction_and_expires_with_quote(self):
        with desk_page(self.browser, 1512, 946) as page:
            expect(page.locator(".desktop")).to_be_visible()
            page.evaluate("""() => {
                const s = fixture.snapshot;
                s.weekly.targets = {BTCUSDT: 50};
                s.weekly.values = {weekly_return: {BTCUSDT: [0.007, 0.009, 0.0045]}};
                s.indicative_cost = {BTCUSDT: 0.006};
                s.local["paper.ai"].reasons = {BTCUSDT: "预测未覆盖双边成本与价差"};
                s.armed = true;
                s.account.tested = true;
                s.demo_service.phase = "running";
            }""")
            card = page.locator(".edge-check")
            expect(card).to_be_visible()
            expect(card).to_contain_text("0.450%")
            expect(card).to_contain_text("0.600%")
            self.assertEqual(card.locator("i").evaluate("el => parseFloat(el.style.width)"), 75)
            self.check_bounds(page)
            card.click()
            expect(page.locator(".edge-value")).to_have_text("-15.00 bp")
            page.evaluate("fixture.snapshot.quotes.BTCUSDT.ts -= 20000")
            expect(page.locator(".edge-value")).to_have_text("—")
            self.go(page, "市场总览")
            expect(card).to_have_count(0)
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_ohlcv_chart_is_backed_by_closed_bars_only(self):
        with desk_page(self.browser, 1024, 680) as page:
            chart = page.locator(".market-chart")
            expect(chart.get_by_role("img")).to_be_visible()
            expect(chart.locator(".candle")).to_have_count(0)
            page.evaluate("""() => {
                const h = fixture.snapshot.history;
                h.candles = h.daily.map(([ts, c], i) =>
                    [ts, c+(i===0 ? 50 : -100), c+200, c-150, c, (i+1)*50000]);
            }""")
            expect(chart.locator(".candle")).to_have_count(3)
            expect(chart.locator(".candle").first).to_have_attribute("fill", "var(--red)")
            expect(chart.locator(".candle").last).to_have_attribute("fill", "var(--mint)")
            self.assertEqual(chart.locator(".grid-line.v").count(), 3)
            amounts = chart.locator(".candle rect:last-child").evaluate_all(
                "els => els.map(el => Number(el.getAttribute('height')))"
            )
            self.assertGreater(amounts[2], amounts[1])
            self.assertGreater(amounts[1], amounts[0])
            chart.locator(".plot").press("ArrowLeft")
            expect(chart.locator(".candle-value")).to_have_count(5)
            expect(chart.locator(".candle-value").nth(3)).to_contain_text("42,000")
            chart.get_by_role("button", name="查看日收盘折线").click()
            expect(chart.locator(".candle")).to_have_count(0)
            chart.get_by_role("button", name="查看日 K 线和成交额").click()
            expect(chart.locator(".candle")).to_have_count(3)
            self.check_bounds(page)
            chart.get_by_role("button", name="30m").click()
            expect(chart.locator(".candle")).to_have_count(0)
            expect(chart.locator(".kind-switch")).to_have_count(0)
            page.evaluate("fixture.snapshot.history.candles[0][4] += 10")
            chart.get_by_role("button", name="30d").click()
            expect(chart.locator(".kind-switch")).to_have_count(0)
            expect(chart.get_by_text("日线收盘价")).to_be_visible()
            self.assertEqual(page.evaluate("fixture.actions"), [])

    def test_offline_and_bridge_failure(self):
        with desk_page(self.browser, 1024, 680, mock_bridge=False) as page:
            expect(page.get_by_text("桌面数据通道中断，请重新打开工作台。")).to_be_visible()
            expect(page.locator("[data-action]")).to_have_count(0)
        with desk_page(self.browser, 1024, 680) as page:
            expect(page.get_by_role("heading", name="现货市场")).to_be_visible()
            page.evaluate("""() => {
                fixture.snapshot.clock.verified = false;
                fixture.snapshot.quotes = {};
            }""")
            expect(page.get_by_role("status")).to_contain_text("模拟账户请求已暂停")
            expect(page.get_by_text("等待行情", exact=True)).to_be_visible()
            expect(page.locator("[data-action]")).to_be_disabled()
            self.go(page, "模拟账户")
            expect(page.get_by_role("button", name="核对账户", exact=True)).to_be_disabled()
            page.evaluate("fixture.failure = true")
            expect(page.get_by_text("桌面数据通道中断，请重新打开工作台。")).to_be_visible()
            expect(page.locator("[data-action]")).to_have_count(0)
            self.assertEqual(page.evaluate("fixture.actions"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
