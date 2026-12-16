"""Tk display for the in-memory weekly shadow learning projection."""

import tkinter as tk
from tkinter import ttk

from scripts.weekly_learning_progress import TIERS, project


class UpdateView:
    HISTORY = "已见历史回放"
    STREAM = "后续训练记录"

    def __init__(self, parent, costs, label, combo, ink, gold, muted):
        self._costs = dict(costs)
        self._projections = {}

        header = tk.Frame(parent, bg=parent.cget("bg"))
        header.pack(fill="x", pady=(0, 4))
        self.source = combo(header, (self.HISTORY, self.STREAM), 14)
        self.source.pack(side="left", padx=(0, 10))
        self.price = combo(header, self._costs, 20)
        self.price.set(next(name for name, tier in self._costs.items() if tier == "stress"))
        self.price.pack(side="right")
        self.note = label(header, "", gold, 13, "bold")
        self.note.pack(side="left", fill="x", expand=True)

        self.detail = label(parent, "", muted, 12)
        self.detail.pack(side="bottom", fill="x", pady=(4, 0))
        body = tk.Frame(parent, bg=parent.cget("bg"))
        body.pack(fill="both", expand=True)

        columns = (
            ("decision", "决策日（UTC）", 113),
            ("state", "状态", 72),
            ("ai", "新版净额", 95),
            ("previous", "上版净额", 95),
            ("half", "半仓净额", 95),
            ("cost", "新版成本", 95),
            ("dd", "新版周回撤", 100),
            ("vs_previous", "较上版净差", 108),
            ("vs_half", "较半仓净差", 108),
        )
        self.table = ttk.Treeview(body, columns=tuple(key for key, _, _ in columns),
                                  show="headings", height=4)
        for key, title, width in columns:
            self.table.heading(key, text=title)
            self.table.column(key, anchor="center", width=width, minwidth=width - 12, stretch=True)
        self.table.tag_configure("ok", foreground=ink)
        self.table.tag_configure("pending", foreground=muted)
        self.table.tag_configure("invalid", foreground=gold)
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill="both", expand=True)

        for choice in (self.source, self.price):
            choice.bind("<<ComboboxSelected>>", lambda _: self.render())
        self.clear()

    def _clear_rows(self):
        self.table.delete(*self.table.get_children())

    def clear(self):
        self._projections = {}
        self.source.set(self.STREAM)
        self._clear_rows()
        self.note.configure(text="点击「检查并训练」或「核验全部版本」查看续训结果")
        self.detail.configure(text="每周用 10,000 USDT 独立模拟买卖。上一版模型与新版使用同一周行情。")

    def load(self, versions, receipts, *, historical=False):
        key = self.HISTORY if historical else self.STREAM
        try:
            projections = {tier: project(versions, receipts, tier) for tier in TIERS}
        except ValueError:
            self.clear()
            self.note.configure(text="续训结果核验失败")
            raise
        self._projections[key] = projections
        self.source.set(key)
        self.render()

    def render(self):
        self._clear_rows()
        source = self.source.get()
        summary = self._projections.get(source, {}).get(self._costs.get(self.price.get()))
        if summary is None:
            self.note.configure(text="点击「核验全部版本」查看后续训练记录" if source == self.STREAM
                                else "本地暂无匹配的历史回放记录")
            self.detail.configure(text="已见历史和后续训练分开核算。到期前不计收益。")
            return
        counts = f"有效 {summary['settled']} 周  ·  待结算 {summary['pending']}  ·  未对账 {summary['invalid']}"
        if summary["vs_previous"] is not None:
            counts += (f"  ·  周均净差  较上版 {summary['vs_previous']:+,.3f}"
                       f"  /  较半仓 {summary['vs_half']:+,.3f}")
        self.note.configure(text=counts)
        scope = "已见历史，仅用于诊断。" if source == self.HISTORY else "仅显示本次核验的增量记录。"
        self.detail.configure(text=scope+"每周以 10,000 USDT 独立回放，同周等额开仓。净额已扣手续费和滑点，单位为 USDT。")

        for row in summary["rows"]:
            state = row["state"]
            if state == "ok":
                ai, previous, half = row["ai"], row["previous"], row["half"]
                values = (
                    "已对账", f"{ai['net']:+,.2f}", f"{previous['net']:+,.2f}", f"{half['net']:+,.2f}",
                    f"{ai['fee'] + ai['slippage']:,.2f}", f"{ai['dd']:.2f}%",
                    f"{ai['net'] - previous['net']:+,.2f}", f"{ai['net'] - half['net']:+,.2f}",
                )
            else:
                status = {"pending": "待结算", "invalid": "未对账"}[state]
                values = (status,) + ("—",) * 7
            self.table.insert("", "end", values=(row["decision"], *values), tags=(state,))
