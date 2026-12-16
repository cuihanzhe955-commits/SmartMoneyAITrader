"""Desktop panel for real spot quotes, isolated local paper books and Binance Spot Demo."""

from datetime import datetime
import os
import tkinter as tk
from tkinter import ttk, messagebox
import webbrowser

from scripts.spot_demo_market import SYMBOLS, millis
from scripts.spot_demo_runner import Controller, PROJECT
from scripts.spot_demo_wire import KEY

BG, CARD, RAISED, LINE = "#0d141e", "#151f2d", "#1d2b3d", "#2b3c51"
INK, GRAY, TEAL, SKY, AMBER, ROSE = "#eaf1f9", "#9fadc0", "#52ddbc", "#85b8ff", "#f4c576", "#ff9f93"
FONT = "Microsoft YaHei UI"
DEMO_URL = "https://demo.binance.com/en/my/settings/api-management"
LABELS = {"paper.ai": "本地 AI", "paper.half": "固定半仓", "demo": "官方 Demo"}
STATE = {
    "FILLED": "已成交",
    "EXPIRED": "已到期",
    "CANCELED": "已撤销",
    "REJECTED": "已拒绝",
    "INTENT": "待确认",
    "PARTIALLY_FILLED": "部分成交",
    "UNKNOWN": "待核对",
    "NEW": "已受理",
    "EXPIRED_IN_MATCH": "自成交防护",
    "PENDING_NEW": "待受理",
    "PENDING_CANCEL": "待撤",
}


def box(parent, color=CARD, **kw):
    return tk.Frame(parent, bg=color, bd=0, **kw)


def label(parent, text="", fg=INK, size=14, bold=False, **kw):
    return tk.Label(
        parent,
        text=text,
        fg=fg,
        bg=parent["bg"],
        anchor="w",
        bd=0,
        font=(FONT, -size, "bold" if bold else "normal"),
        **kw,
    )


def button(parent, text, action, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=action,
        relief="flat",
        bd=0,
        padx=13,
        pady=7,
        cursor="hand2",
        bg=TEAL if primary else LINE,
        fg=BG if primary else INK,
        activebackground="#60e6ca" if primary else "#3b526e",
        activeforeground=BG if primary else INK,
        disabledforeground="#74879f",
        font=(FONT, -14, "bold" if primary else "normal"),
    )


def time_text(stamp, fmt="%H:%M:%S"):
    return datetime.fromtimestamp(stamp / 1000).strftime(fmt) if stamp else "—"


def price(value):
    if value is None:
        return "—"
    v = float(value)
    return f"{v:,.2f}" if v >= 100 else f"{v:.6f}".rstrip("0").rstrip(".")


def pct(x, digits=2):
    return f"{x:+.{digits}%}" if x is not None else "—"


def amount(x):
    return "—" if x is None else f"{float(x):,.2f}"


def fee_text(values):
    return "  ".join(f"{float(n):.7g} {k}" for k, n in (values or {}).items() if float(n)) or "—"


class SpotWindow:
    def __init__(self, root, session):
        self.root, self.session, self.closing = root, session, False
        self.login = None
        self.mode = "quotes"
        self.previous = None
        root.title("Smart Money AI Trader  ·  实时预测与模拟")
        w, h = min(1270, root.winfo_screenwidth() - 36), min(822, root.winfo_screenheight() - 78)
        root.geometry(f"{max(1040, w)}x{max(650, h)}")
        root.minsize(1040, 650)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "Spot.Treeview",
            background=CARD,
            fieldbackground=CARD,
            foreground=INK,
            rowheight=25,
            borderwidth=0,
            font=(FONT, -13),
        )
        style.configure(
            "Spot.Treeview.Heading",
            background=RAISED,
            foreground=GRAY,
            relief="flat",
            font=(FONT, -13),
            padding=(4, 7),
            borderwidth=0,
        )
        style.map("Spot.Treeview", background=[("selected", "#254765")], foreground=[("selected", INK)])
        style.map("Spot.Treeview.Heading", background=[("active", RAISED)])
        style.configure(
            "Spot.Vertical.TScrollbar",
            background=LINE,
            troughcolor=CARD,
            bordercolor=CARD,
            arrowcolor=GRAY,
            lightcolor=LINE,
            darkcolor=LINE,
        )
        body = box(root, BG)
        body.pack(fill="both", expand=True, padx=20, pady=14)
        header = box(body, BG)
        header.pack(fill="x", pady=(0, 12))
        label(header, "SMAT", TEAL, 22, True).pack(side="left")
        label(header, "实时预测与模拟", INK, 21, True).pack(side="left", padx=(15, 10))
        label(header, "币安现货  /  无实盘通道", AMBER, 13).pack(side="left")
        button(header, "使用说明", self.guide).pack(side="right")
        self.clock = label(header, "", GRAY, 13)
        self.clock.pack(side="right", padx=16)
        cards = box(body, BG)
        cards.pack(fill="x")
        self.stats = []
        for i, heading in enumerate(
            ("币安公开行情", "未来 5 分钟  ·  仅观察", "周模型  ·  每日预测", "官方现货模拟账户")
        ):
            cards.grid_columnconfigure(i, weight=1, uniform="metric")
            card = box(cards)
            card.grid(row=0, column=i, padx=(0 if i == 0 else 8, 0), sticky="nsew")
            label(card, heading, GRAY, 13).pack(anchor="w", padx=14, pady=(10, 0))
            title, note = label(card, "准备中", INK, 18, True), label(card, "", GRAY, 12)
            title.pack(fill="x", padx=14, pady=(2, 0))
            note.pack(fill="x", padx=14, pady=(1, 10))
            self.stats.append((title, note))

        footer = box(body)
        footer.pack(side="bottom", fill="x", pady=(10, 0))
        bar = box(footer)
        bar.pack(fill="x", padx=12, pady=(10, 5))
        self.buttons = {}
        for name, title in (
            ("connect", "连接模拟账户"),
            ("test", "测试委托"),
            ("arm", "启动官方模拟"),
            ("pause", "暂停模拟"),
            ("sync", "重新对账"),
            ("disconnect", "断开"),
        ):
            btn = button(bar, title, lambda n=name: self.action(n), name == "connect")
            self.buttons[name] = btn
            btn.pack(side="left", padx=(0, 7))
        button(bar, "安全退出", self.close).pack(side="right")
        self.info = label(footer, "", GRAY, 13)
        self.info.pack(fill="x", padx=14, pady=(0, 10))

        mid = box(body, BG)
        mid.pack(fill="both", expand=True, pady=(10, 0))
        right = box(mid, width=300)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
        self.right = right
        self.make_detail()
        left = box(mid)
        left.pack(side="left", fill="both", expand=True)
        tabs = box(left)
        tabs.pack(fill="x", pady=9, padx=10)
        self.tabs = {}
        for key, title in (("quotes", "实时盘口"), ("trades", "模拟成交"), ("logs", "模型与日志")):
            b = button(tabs, title, lambda i=key: self.switch(i))
            b.pack(side="left", padx=(0, 6))
            self.tabs[key] = b
        self.counts = label(tabs, "", GRAY, 12)
        self.counts.pack(side="right")
        self.deck = box(left)
        self.deck.pack(fill="both", expand=True)
        self.quotes = self.table(
            ("交易对", "买一", "卖一", "5 分钟", "周收益", "周内下探", "报价延迟"),
            (107, 91, 91, 81, 82, 85, 81),
        )
        self.trades = self.table(
            ("时间", "账本", "标的", "方向", "数量", "金额 / U", "费用", "状态"),
            (118, 78, 86, 51, 86, 91, 104, 86),
        )
        self.log = tk.Text(
            self.deck,
            wrap="word",
            bg=CARD,
            fg=INK,
            insertbackground=INK,
            bd=0,
            font=(FONT, -14),
            padx=15,
            pady=8,
            spacing3=7,
            relief="flat",
        )
        self.log.configure(state="disabled")
        self.switch("quotes")
        self.poll()

    def table(self, headings, widths):
        pane = box(self.deck)
        t = ttk.Treeview(pane, columns=headings, show="headings", style="Spot.Treeview", height=7)
        scroll = ttk.Scrollbar(pane, command=t.yview, style="Spot.Vertical.TScrollbar")
        t.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        t.pack(side="left", expand=True, fill="both")
        for i, (name, width) in enumerate(zip(headings, widths)):
            a = "w" if i == 0 else "center"
            t.heading(name, text=name, anchor=a)
            t.column(name, width=width, minwidth=45, stretch=True, anchor=a)
        t.tag_configure("dim", foreground="#8c9bb0")
        t.tag_configure("highlight", background="#1b3541", foreground=TEAL)
        t.tag_configure("other", background="#192637")
        t.tag_configure("pending", foreground=AMBER)
        t.bind("<Double-1>", self.details)
        return t

    def switch(self, mode):
        self.mode, self.previous = mode, None
        for k, b in self.tabs.items():
            b.configure(fg=TEAL if k == mode else GRAY, bg=RAISED if k == mode else CARD)
        for child in self.deck.winfo_children():
            child.pack_forget()
        {"quotes": self.quotes.master, "trades": self.trades.master, "logs": self.log}[mode].pack(
            fill="both", expand=True
        )
        self.render(self.session.snapshot())

    def make_detail(self):
        frame = box(self.right)
        frame.pack(fill="both", expand=True, padx=14, pady=12)
        label(frame, "模拟组合", INK, 16, True).pack(fill="x")
        label(frame, "本地各 10,000 USDT  ·  按买一估值", GRAY, 12).pack(fill="x", pady=(2, 5))
        self.books = {}
        for who in ("paper.ai", "paper.half", "demo"):
            row = box(frame)
            row.pack(fill="x", pady=(6, 0))
            label(row, LABELS[who] if who != "demo" else "Demo 策略损益", INK, 14, True).pack(side="left")
            nav = label(row, "—", TEAL, 16, True)
            nav.pack(side="right")
            note = label(frame, "", GRAY, 12, justify="left", wraplength=270)
            note.pack(fill="x", pady=(1, 4))
            self.books[who] = nav, note
        box(frame, LINE, height=1).pack(fill="x", pady=9)
        label(frame, "本轮判断", INK, 15, True).pack(fill="x", pady=(0, 3))
        self.decision = label(frame, "", GRAY, 13, justify="left", wraplength=268)
        self.decision.pack(fill="x")
        self.extra = label(frame, "", AMBER, 12, justify="left", wraplength=268)
        self.extra.pack(fill="x", pady=(6, 0))
        self.progress = label(frame, "", SKY, 13, justify="left", wraplength=268)
        self.progress.pack(fill="x", pady=(8, 0))

    def _brief(self, ix, main, desc, color=INK):
        title, note = self.stats[ix]
        title.config(text=main, fg=color)
        note.config(text=desc)

    def render(self, s):
        now = millis()
        quotes, weekly, tape, a = s["quotes"], s["weekly"], s["tape"], s["account"]
        n = sum(-2000 <= now - q["ts"] <= 6000 for q in quotes.values())
        totals = tape.get("totals", {})
        scored, pending, missed = (totals.get(k, 0) for k in ("scored", "pending", "missed"))
        self.clock.configure(text=time_text(now, "%m 月 %d 日   %H:%M:%S"))
        source = s["feed"] if s["feed"] in ("WebSocket", "REST") else "等待连接"
        self._brief(
            0,
            f"{n} / 16  ·  {source}" if n else "等待新报价",
            f"{s['ticks']:,} 次更新   ·   6 秒内有效" if n else s["feed"],
            TEAL if n else AMBER,
        )
        self._brief(
            1,
            f"{scored:,} 次更新" if scored else "积累样本中",
            f"{pending:,} 条待验证   ·   {missed:,} 条缺测"
            if not s["tape_note"].endswith("暂停")
            else s["tape_note"],
            SKY,
        )
        chosen = [symbol for symbol, v in weekly.get("targets", {}).items() if v]
        device = "GPU" if str(weekly.get("device", "")).startswith("cuda") else "CPU"
        self._brief(
            2,
            f"{device}   ·   {len(chosen)} 个候选" if weekly else "等待日线核验",
            f"特征截至 {weekly['cutoff']} UTC" if weekly else s["learning"],
            INK,
        )
        connected = a["connected"]
        official = (
            "运行中"
            if s["armed"]
            else "需对账"
            if a["unresolved"]
            else "已验证委托"
            if connected and a["tested"] and a["ready"]
            else "已连接"
            if connected
            else "未连接"
        )
        self._brief(
            3,
            official,
            f"可用 {amount(a['free'])} USDT" if connected else "模拟专用密钥  ·  仅本次会话",
            TEAL if s["armed"] else AMBER,
        )
        for who, (nav, note) in self.books.items():
            book = s["book"] if who == "demo" else s["local"].get(who, {})
            value = book.get("nav")
            if who == "demo" and not connected:
                nav.config(text="—", fg=GRAY)
                note.config(text="等待连接，不会用本地成交代替")
                continue
            inventory = book.get("inventory", {})
            stale = any(not quotes.get(k) or now - quotes[k]["ts"] > 6000 for k in inventory)
            if stale or book.get("unpriced"):
                value = None
            pnl = value - 10000 if value is not None else None
            display = f"{pnl:+,.3f} U" if who == "demo" and pnl is not None else amount(value)
            nav.config(text=display, fg=GRAY if pnl is None else TEAL if pnl >= 0 else ROSE)
            action = s["local_note"].get(who, "")
            if book.get("uncertain"):
                action = "待核对委托，暂停估值"
            elif book.get("unpriced"):
                action = "存在非计价币种费用，净值待核对"
            elif book.get("missed"):
                action = "入场超时，未补发  " + "、".join(book["missed"])
            elif stale:
                action = "报价过期，等待重新估值"
            elif pnl is not None:
                prefix = "仅本策略" if who == "demo" else f"{pnl:+.3f} U"
                action = f"{prefix}   ·   {len(inventory)} 个持仓   ·   {book['count']} 笔委托"
            note.config(text=action or "等待首次决策")
        ai = s["local"].get("paper.ai", {})
        reasons = ai.get("reasons", {})
        pos = ai.get("inventory", {})
        if not weekly:
            detail = s["learning"]
        elif pos:
            detail = (
                "AI 持仓  "
                + "、".join(x[:-4] for x in pos)
                + "\n到期 "
                + time_text(ai.get("deadline"), "%m-%d %H:%M")
            )
        elif reasons:
            coin = next(iter(reasons))
            detail = f"AI 观望  ·  {coin[:-4]}\n" + reasons[coin]
        elif not chosen:
            detail = "AI 观望  ·  今日无合格候选"
        else:
            detail = s["local_note"].get("paper.ai") or "等待合格盘口  ·  " + ", ".join(
                x[:-4] for x in chosen
            )
        self.decision.config(text=detail)
        self.extra.config(
            text="5 分钟模型仅观察，不参与委托。"
            if not s["armed"]
            else "关闭窗口将暂停后续委托和退出管理。"
        )
        evaluation = tape.get("evaluation", {})
        detail_score = "等待首批预测到期后比较误差"
        if evaluation.get("n"):
            detail_score = (
                f"近期 {evaluation['n']} 条  ·  平均绝对误差\n"
                f"模型 {evaluation['mae']:.3%}   /   不变价 {evaluation['flat_mae']:.3%}"
            )
        self.progress.config(text=detail_score if self.right.winfo_height() >= 470 else "")
        for name, btn in self.buttons.items():
            enabled = not s["busy"] and not self.closing and "fault" not in s
            if name == "connect":
                enabled &= not connected
            elif name == "pause":
                enabled = not self.closing and (s["armed"] or s["busy"])
            elif name == "arm":
                enabled &= (
                    connected
                    and a["tested"]
                    and a["ready"]
                    and not a["unresolved"]
                    and not s["armed"]
                    and bool(weekly)
                )
            else:
                enabled &= connected and (not s["armed"] or name == "disconnect")
            if name == "disconnect" and connected and not s["busy"]:
                enabled = not self.closing
            primary = enabled and name in ("connect", "arm")
            btn.configure(
                state="normal" if enabled else "disabled",
                bg=TEAL if primary else LINE,
                fg=BG if primary else INK,
            )
        msg = s.get("fault") or s["demo_note"]
        if not connected and not s["busy"] and a["unresolved"] and not s.get("fault"):
            msg = "有未确认的模拟委托。请使用原 Demo 账户重新连接，核对完成前停止开仓。"
        elif not connected and not s["busy"] and msg.startswith("未连接"):
            msg = "本地模拟按实时盘口估算，每边另计 0.10% 手续费和 0.15% 滑点。官方 Demo 只记录交易所回报。"
        self.info.configure(text=msg, fg=ROSE if s.get("fault") else TEAL if s["armed"] else GRAY)
        if self.mode == "quotes":
            self.counts.config(text="双击查看信号与报价来源")
            table = self.quotes
            values = weekly.get("values", {})
            order = sorted(
                SYMBOLS, key=lambda sym: (sym not in chosen, sym not in ("BTCUSDT", "ETHUSDT"), sym)
            )
            for ix, sym in enumerate(order):
                q = quotes.get(sym, {})
                age = (now - q["ts"]) / 1000 if q else None
                fast = tape.get("rows", {}).get(sym, {})
                fast_pct = fast.get("predicted") if now - fast.get("time", 0) <= 90000 else None
                expected = values.get("weekly_return", {}).get(sym, [None])[0]
                dip = values.get("adverse", {}).get(sym, [None])[0]
                stale = not q or age > 6 or age < -2
                tag = "dim" if stale else "highlight" if sym in chosen else "other" if ix % 2 else ""
                row = (
                    "  " + sym,
                    price(q.get("bid")),
                    price(q.get("ask")),
                    pct(fast_pct, 3),
                    pct(expected),
                    f"{dip:.2%}" if dip is not None else "—",
                    "等待" if not q else "过期" if stale else f"{max(0, age):.1f} 秒",
                )
                if table.exists(sym):
                    table.item(sym, values=row, tags=(tag,))
                    if table.index(sym) != ix:
                        table.move(sym, "", ix)
                else:
                    table.insert("", "end", iid=sym, values=row, tags=(tag,))
        elif self.mode == "trades":
            data = sorted(
                [(v["ts"], k, v) for k, rows in s["trades"].items() for v in rows],
                key=lambda f: f[0],
                reverse=True,
            )
            self.counts.config(text=f"近期 {len(data)} 笔  ·  双击查看详情" if data else "还没有模拟委托")
            if data != self.previous:
                self.previous = data
                self.trades.delete(*self.trades.get_children())
                for i, (stamp, who, v) in enumerate(data):
                    self.trades.insert(
                        "",
                        "end",
                        iid=str(i),
                        values=(
                            time_text(stamp, "%m-%d %H:%M:%S"),
                            LABELS[who],
                            v["sym"],
                            "买入" if v["side"] == "BUY" else "卖出",
                            price(v["qty"]),
                            amount(v["amount"]),
                            fee_text(v["fees"]),
                            STATE.get(v["status"], "待核实"),
                        ),
                        tags=("pending" if v["qty"] is None else "other" if i % 2 else "",),
                    )
        else:
            self.counts.config(text="只读  ·  不含账户密钥")
            lines = [s["learning"], f"行情  {s['feed']}    /    短周期  {s['tape_note']}"]
            if weekly:
                lines += [
                    f"模型日期  {weekly['weekly']}    /    日预测  {weekly['decision']}    /    可评分日  {weekly['outcome']}   UTC",
                    f"模型摘要  {weekly['model'][:18]}…    /    日线摘要  {weekly['source'][:18]}…",
                    f"独立新周版本  {s['learned']['trained']}    /    已到期评分  {s['learned']['reviewed']}",
                ]
            lines += ["", detail_score]
            if evaluation.get("nonzero"):
                lines += [
                    f"方向命中 {evaluation['hit']:.1%}（{evaluation['nonzero']} 条非零样本）。窗口有重叠，不能据此认定盈利。"
                ]
            lines += [
                "短周期每分钟记录一次。满 5 分钟后，用随后的真实报价学习，超过 20 秒未采到则标记缺测。",
                "周模型每个 UTC 日检查已收盘日线，周日更新模型。模拟收益和余额不进入训练样本。",
                "",
            ]
            lines.extend(time_text(ts) + "    " + msg for ts, msg in s["messages"])
            if lines != self.previous:
                self.previous = lines
                self.log.configure(state="normal")
                self.log.delete("1.0", "end")
                self.log.insert("end", "\n".join(lines))
                self.log.configure(state="disabled")

    def details(self, event):
        item = event.widget.identify_row(event.y)
        if not item:
            return
        if event.widget is self.trades:
            stamp, who, v = self.previous[int(item)]
            messagebox.showinfo(
                "模拟委托明细",
                f"{LABELS[who]}   {v['sym']}   {time_text(stamp, '%Y-%m-%d %H:%M:%S')}\n"
                f"状态    {STATE.get(v['status'], '待核对')}\n委托价    {v['px']}\n成交数量    {v['qty'] or '待核对'}\n"
                f"成交金额    {v['amount'] or '待核对'}\n费用    {fee_text(v['fees'])}\n"
                + (
                    "按币安 Demo 成交回报记录"
                    if who == "demo"
                    else "本地模拟滑点    " + amount(v["slip"]) + " USDT"
                ),
                parent=self.root,
            )
            return
        s = self.session.snapshot()
        weekly = s["weekly"]
        q = s["quotes"].get(item, {})
        row = s["tape"].get("rows", {}).get(item, {})
        info = [
            f"{item}    {s['sources'].get(item, '等待行情')}    {time_text(q.get('ts'))}",
            f"买一 / 卖一数量    {price(q.get('bid_qty'))} / {price(q.get('ask_qty'))}",
            f"24 小时成交额    {amount(q.get('quote_volume'))} USDT",
            "",
            f"短周期最近采样    {time_text(row.get('time'))}    已学习 {row.get('trained', 0)} 次",
            f"5 分钟中间价变化预测    {pct(row.get('predicted'), 3)}   （不执行）",
            "",
        ]
        if q and q.get("quote_volume", 0) < 1000000:
            info.append("24 小时成交额低于 100 万 USDT，跳过本次观察。")
        if weekly and weekly["targets"][item]:
            raw, _, adjusted = weekly["values"]["weekly_return"][item]
            dip, _, cal_dip = weekly["values"]["adverse"][item]
            info += [
                f"周收益原值 / 校准值    {pct(raw)} / {pct(adjusted)}",
                f"周内下探原值 / 校准值    {dip:.2%} / {cal_dip:.2%}",
                f"模型基础预算    {weekly['targets'][item]:.2f} USDT",
                s["local"].get("paper.ai", {}).get("reasons", {}).get(item, "仍须核验成本、深度与持有周期"),
            ]
        else:
            info.append("未进入本日周模型候选池" if weekly else "等待收盘日线核验")
        messagebox.showinfo("预测依据", "\n".join(info), parent=self.root)

    def action(self, name):
        if name == "connect":
            self.credentials()
        elif name == "arm":
            if messagebox.askokcancel(
                "仅开启官方现货模拟",
                "将向币安 Demo 提交模拟限价 IOC 委托。单笔最多 75 USDT，建仓总额最多 800 USDT。\n\n"
                "信号不足时保持空仓。持仓计划为 7 天，软件需保持运行。暂停、断网或退出不会自动卖出。\n\n"
                "确认使用专用模拟账户并启动？",
                parent=self.root,
            ):
                self.session.request("arm")
        else:
            self.session.request(name)

    def credentials(self):
        if self.login is not None and self.login.winfo_exists():
            self.login.lift()
            return
        dlg = self.login = tk.Toplevel(self.root)
        dlg.title("连接币安现货 Demo")
        dlg.transient(self.root)
        dlg.resizable(False, False)
        dlg.configure(bg=CARD)
        content = box(dlg)
        content.pack(padx=23, pady=19)
        label(content, "连接官方模拟账户", INK, 20, True).pack(fill="x")
        label(content, "仅发送到 demo-api.binance.com。密钥仅本次会话使用。", GRAY, 13).pack(
            fill="x", pady=(5, 14)
        )
        button(content, "打开币安 Demo API 管理页", lambda: webbrowser.open(DEMO_URL)).pack(anchor="w")
        fields = []
        for text in ("Demo API Key", "Demo Secret Key"):
            label(content, text, SKY, 13).pack(fill="x", pady=(12, 4))
            entry = tk.Entry(
                content,
                show="●",
                font=("Consolas", -16),
                bg=BG,
                fg=INK,
                relief="flat",
                insertbackground=INK,
                width=48,
                exportselection=False,
            )
            entry.pack(fill="x", ipady=7)
            fields.append(entry)
        confirm = tk.BooleanVar(dlg, False)
        tk.Checkbutton(
            content,
            text="我使用的是独立的币安现货 Demo HMAC 密钥，非实盘密钥",
            variable=confirm,
            font=(FONT, -13),
            bg=CARD,
            fg=INK,
            selectcolor=BG,
            activebackground=CARD,
            activeforeground=TEAL,
            bd=0,
        ).pack(anchor="w", pady=(15, 4))
        error = label(content, "连接时只读取模拟资产和订单，交易仍需单独开启。", AMBER, 12)
        error.pack(fill="x")

        def erase():
            for entry in fields:
                entry.delete(0, "end")
            dlg.destroy()
            self.login = None

        def connect():
            if not confirm.get():
                error.configure(text="请先确认密钥来自官方模拟环境。")
                return
            pair = tuple(e.get().strip() for e in fields)
            if not all(KEY.fullmatch(v) for v in pair):
                error.configure(text="请填写完整的模拟 HMAC 密钥对。")
                return
            if self.session.request("connect", pair):
                erase()
            else:
                error.configure(text="上一步还未结束，请稍后再试。")

        bottom = box(content)
        bottom.pack(fill="x", pady=(16, 0))
        button(bottom, "连接并核对", connect, True).pack(side="left")
        button(bottom, "取消", erase).pack(side="right")
        dlg.protocol("WM_DELETE_WINDOW", erase)
        dlg.bind("<Escape>", lambda event: erase())
        dlg.grab_set()
        fields[0].focus_set()

    def guide(self):
        messagebox.showinfo(
            "操作说明",
            "打开窗口即订阅币安公开行情，运行两本独立的本地模拟账本。\n\n"
            "1. 双击行情查看预测和信号。5 分钟观察模型按真实报价学习，不负责买卖。"
            "周模型按已收盘日线预测，只有通过成本和风险检查才模拟建仓。固定半仓每个候选 50 USDT。\n\n"
            "2. 在币安 Demo 创建仅用于本项目的模拟密钥，依次点击「连接模拟账户」「测试委托」「启动官方模拟」。"
            "测试委托不进入撮合。模拟盘行情和公开行情可能不同。\n\n"
            "3. 不要在同一模拟账户手动调仓。遇到未知回报，先在官方模拟盘查看，再点「重新对账」。"
            "重启后需重新连接和启动。程序不会替你撤销其他订单。\n\n"
            "关闭窗口后学习、买入和卖出均停止。没有自动清仓或托管止损。",
            parent=self.root,
        )

    def poll(self):
        if not self.closing:
            self.render(self.session.snapshot())
            self.root.after(750, self.poll)

    def close(self):
        if self.closing:
            return
        state = self.session.snapshot()
        if (
            state["armed"] or state["busy"] or state["book"].get("inventory")
        ) and not messagebox.askokcancel(
            "安全退出",
            "退出会停止模拟账户管理，保留所有模拟持仓和账本。下次启动需要重新核对。确认退出？",
            parent=self.root,
        ):
            return
        self.closing = True
        self.session.begin_close()
        for btn in self.buttons.values():
            btn.config(state="disabled")
        self.info.configure(text="正在退出，等待行情、训练和模拟回报安全结束…", fg=AMBER)
        self.wait_for_close()

    def wait_for_close(self):
        if any(t.is_alive() for t in self.session.threads):
            self.root.after(120, self.wait_for_close)
        else:
            self.root.destroy()


def main():
    os.chdir(PROJECT)
    root = tk.Tk()
    root.withdraw()
    app = Controller()
    try:
        app.start()
        panel = SpotWindow(root, app)

        def fail(kind, value, tb):
            app.halt("窗口异常，已停止官方模拟")
            panel.info.config(text="面板异常，已暂停官方模拟。请安全退出后重启。", fg=ROSE)

        root.report_callback_exception = fail
        root.deiconify()
        root.mainloop()
    except RuntimeError as err:
        text = (
            "实时模拟窗口已经运行，请切回原窗口。"
            if "writer is already active" in str(err)
            else "启动核验未通过，请检查模拟账本、运行环境和目录权限。"
        )
        messagebox.showerror("无法启动", text, parent=root)
    except Exception:
        messagebox.showerror(
            "无法启动", "无法载入实时模拟，请核对本地运行环境和独立数据目录。", parent=root
        )
    finally:
        app.close()


if __name__ == "__main__":
    try:
        from scripts.spot_desktop import BUNDLE, launch
    except ImportError:
        main()
    else:
        if (BUNDLE / "desk.js").is_file() and (BUNDLE / "desk.css").is_file():
            raise SystemExit(launch())
        main()
