"""Local Windows research dashboard. Background work exists only inside this window."""
from collections import Counter
from datetime import datetime
import os
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

from scripts.weekly_learning_cycle import advance, offline, pin
from scripts.weekly_learning_data import COUNT, LOCK, ROOT, WEEK, development
from scripts.weekly_learning_evaluation import audit, evaluate, read_assessment
from scripts.weekly_learning_feed import INBOX, Incomplete
from scripts.weekly_learning_model import DeviceBusy
from scripts.weekly_learning_store import Journal, digest
from scripts.weekly_learning_stream import refresh, STREAM, FIRST

BG, PANEL, LINE = "#101621", "#192333", "#2c3c50"
INK, MUTED, MINT, BLUE, GOLD = "#e6edf5", "#a0b2c8", "#58dfbf", "#82b8ff", "#f7c87b"
FONT = "Microsoft YaHei UI"
DEVICES = {"自动 · 优先 GPU": "auto", "仅用 GPU": "cuda", "仅用 CPU": "cpu"}
WHY = {"supported":"通过近期校准", "low_coverage":"有效调仓周不足", "weak_spread":"去掉最佳周后超额不足",
       "drawdown":"回撤超限", "missing_execution":"成交资料不完整", "disagreement":"成员意见分散",
       "rotate":"模拟调仓", "no_feasible_pair":"不满足风险条件"}
COSTS = {"基础  10 + 5 bp":"base", "压力  10 + 15 bp":"stress", "极端  60 + 15 bp":"severe"}
HEAD_NAMES = ("周收益", "周内下探", "同组相对收益", "同组相对下探")
STATES = {"warmup": "样本不足", "stale": "样本过期", "invalid": "拒绝更新", "fitted": "已拟合"}


def signature():
    if INBOX.is_symlink() or getattr(INBOX, "is_junction", lambda: False)():
        raise ValueError("训练目录不能是目录链接")
    if not INBOX.exists():
        return ()
    return tuple(sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in INBOX.iterdir()
                        if p.name.lower().endswith((".zip", ".checksum")) and not p.is_symlink()))


def run_update(requested, send, stop):
    send("正在核验 16 个币种的归档与历史版本…")
    journal = Journal(ROOT/"versions", LOCK)
    if len(journal.versions) < COUNT:
        data = development()
        advance(data, data.end, requested, emit=send, cancelled=stop.is_set)
        journal = Journal(ROOT/"versions", LOCK)
    if stop.is_set():
        return
    if read_assessment(journal) is None:
        send("正在计算三档成本并核对逐笔账本…")
        evaluate(journal.root, cancelled=stop.is_set)
    if not stop.is_set():
        send("正在核对新增行情、成熟标签和对照模型…")
        return refresh(requested, emit=send, cancelled=stop.is_set, include_progress=True)


def label(parent, text, color=INK, size=14, weight="normal", **kw):
    return tk.Label(parent, text=text, font=(FONT, -size, weight), fg=color, bg=parent.cget("bg"),
                    anchor="w", **kw)


def button(parent, text, action, main=False):
    return tk.Button(parent, text=text, command=action, cursor="hand2", relief="flat", bd=0,
                     fg=BG if main else INK, bg=MINT if main else LINE, padx=13, pady=8,
                     font=(FONT, -14, "bold" if main else "normal"),
                     activebackground="#93e8d4" if main else "#3e526c",
                     activeforeground=BG if main else INK)


class LearningWindow:
    def __init__(self, root):
        self.root = root
        root.title("Smart Money AI Trader   ·   AI 持续学习")
        w, h = min(1170, root.winfo_screenwidth()-40), min(758, root.winfo_screenheight()-65)
        root.geometry(f"{w}x{h}")
        root.minsize(1000, 655)
        root.configure(bg=BG)
        self.busy, self.closing, self.watching = False, False, False
        self.stop, self.events = Event(), Queue()
        self.study, self.version_keys, self.last_seen = None, {}, None
        self.corrected = {}
        self.retry_at = 0.
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, -14), lightcolor=LINE, darkcolor=LINE, bordercolor=LINE)
        style.configure("TCombobox", fieldbackground=LINE, background=LINE, foreground=INK,
                        arrowcolor=INK, padding=5, bordercolor=LINE)
        style.map("TCombobox", fieldbackground=[("readonly", LINE)], foreground=[("readonly", INK)],
                  selectbackground=[("readonly", LINE)], selectforeground=[("readonly", INK)])
        style.configure("Treeview", rowheight=30, background=PANEL, fieldbackground=PANEL,
                        foreground=INK, borderwidth=0)
        style.configure("Treeview.Heading", background=LINE, foreground=MUTED, relief="flat", padding=7)
        style.map("Treeview.Heading", background=[("active", LINE)])
        style.map("Treeview", background=[("selected", "#234660")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(16, 7))
        style.map("TNotebook.Tab", foreground=[("selected", MINT)], background=[("selected", PANEL)])
        page = tk.Frame(root, bg=BG)
        page.pack(fill="both", expand=True, padx=22, pady=16)
        bar = tk.Frame(page, bg=BG)
        bar.pack(fill="x")
        label(bar, "AI 持续学习", INK, 25, "bold").pack(side="left")
        label(bar, "  /   Smart Money AI Trader", MUTED, 15).pack(side="left")
        label(bar, "●  本地研究    ·    无交易权限", MINT, 14, "bold").pack(side="right")
        self.note = label(page, "仅使用本地日线归档。独立前向模拟保持原版本。", MUTED, 13)
        self.note.pack(fill="x", pady=(3, 14))
        controls = tk.Frame(page, bg=BG)
        controls.pack(fill="x")
        self.device = self.combo(controls, DEVICES, 17)
        self.device.pack(side="left", padx=(0, 9))
        self.train_button = button(controls, "检查并训练", lambda: self.start("train"), True)
        self.train_button.pack(side="left")
        self.watch_button = button(controls, "开启持续训练", self.toggle_watch)
        self.watch_button.pack(side="left", padx=8)
        self.audit_button = button(controls, "核验全部版本", lambda: self.start("audit"))
        self.audit_button.pack(side="left")
        self.stop_button = button(controls, "停止", self.cancel)
        self.stop_button.pack(side="left", padx=8)
        self.stop_button.config(state="disabled")
        button(controls, "打开训练目录", self.folder).pack(side="right")
        button(controls, "实时模拟", self.open_spot).pack(side="right", padx=7)
        stats = tk.Frame(page, bg=BG)
        stats.pack(fill="x", pady=14)
        self.stats = []
        for i, title in enumerate(("历史训练版本", "候选净收益  /  USDT", "相对固定半仓  /  USDT", "最大回撤", "剔除最佳周后  /  USDT")):
            stats.columnconfigure(i, weight=1, uniform="kpi")
            box = tk.Frame(stats, bg=PANEL, padx=12, pady=9)
            box.grid(row=0, column=i, sticky="nsew", padx=(0, 8 if i<4 else 0))
            label(box, title, MUTED, 13).pack(fill="x")
            val = label(box, "—", INK, 22, "bold")
            val.pack(fill="x", pady=(4, 0))
            self.stats.append(val)
        self.status = label(page, "正在读取版本记录…", BLUE, 13)
        self.status.pack(side="bottom", fill="x", pady=(10, 0))
        tabs = self.tabs = ttk.Notebook(page)
        tabs.pack(fill="both", expand=True)
        performance, versions, feedback, progress, log = [
            tk.Frame(tabs, bg=PANEL, padx=15, pady=10) for _ in range(5)]
        for title, tab in zip(("历史对照", "版本与预测", "预测纠偏", "续训对照", "学习记录"),
                              (performance, versions, feedback, progress, log), strict=True):
            tabs.add(tab, text=title)
        top = tk.Frame(performance, bg=PANEL)
        top.pack(fill="x")
        label(top, "累计超额收益", INK, 17, "bold").pack(side="left")
        label(top, "  相对固定半仓，起始 10,000 USDT", MUTED, 13).pack(side="left")
        self.price = self.combo(top, COSTS, 20)
        self.price.current(1)
        self.price.pack(side="right")
        self.price.bind("<<ComboboxSelected>>", lambda _: self.render())
        label(top, "单边手续费 + 滑点  ", MUTED, 13).pack(side="right")
        self.verdict = label(performance, "", GOLD, 14, "bold")
        self.verdict.pack(side="bottom", fill="x", pady=(5, 0))
        self.detail = label(performance, "", MUTED, 13)
        self.detail.pack(side="bottom", fill="x")
        self.plot = tk.Canvas(performance, bg=PANEL, bd=0, highlightthickness=0, height=155)
        self.plot.pack(fill="both", expand=True)
        self.plot.bind("<Configure>", lambda _: self.graph())
        head = tk.Frame(versions, bg=PANEL)
        head.pack(fill="x")
        self.choice = self.combo(head, ("暂无版本",), 34)
        self.choice.pack(side="left", padx=(0, 8))
        self.choice.bind("<<ComboboxSelected>>", lambda _: self.details())
        self.pin_button = button(head, "固定此版回看", lambda: self.select(False))
        self.pin_button.pack(side="left")
        self.follow_button = button(head, "跟随最新版", lambda: self.select(True))
        self.follow_button.pack(side="left", padx=8)
        label(head, "回看不会重写预测或更改前向模拟", MUTED, 12).pack(side="right")
        self.info = label(versions, "", BLUE, 13)
        self.info.pack(fill="x", pady=(7, 7))
        self.table = ttk.Treeview(versions, columns=("asset","gain","adjgain","dip","adjdip","rel","half","ai","why"),
                                  show="headings", height=6)
        for key, name, width in zip(self.table["columns"],
            ("标的","周收益","纠偏收益","下探","纠偏下探","领先评分","半仓","候选","原决策说明"),
            (104,88,95,84,95,87,68,68,165), strict=True):
            self.table.heading(key, text=name)
            self.table.column(key, anchor="center", width=width, stretch=True)
        scroll = ttk.Scrollbar(versions, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.feedback_note = label(feedback, "等待完整的预测误差记录", INK, 16, "bold")
        self.feedback_note.pack(fill="x", pady=(0, 7))
        self.feedback_table = ttk.Treeview(feedback, show="headings", height=4,
            columns=("target","state","dates","weight","history","raw","flat"))
        for col, title, width in zip(self.feedback_table["columns"],
            ("目标","当前状态","有效学习周","原模型权重","可评分周","较原模型误差","较常数误差"),
            (136,110,120,125,110,140,130), strict=True):
            self.feedback_table.heading(col, text=title)
            self.feedback_table.column(col, width=width, anchor="center")
        self.feedback_table.pack(fill="x")
        label(feedback, "权重按当时已知的历史误差更新。0% 表示退回常数参考，100% 表示沿用神经网络。",
              MUTED,13).pack(fill="x",pady=(8,2))
        label(feedback, "后两列为已见样本均方误差变化，负值更好。纠偏只做预测诊断，不会重写历史收益或调整仓位。",
              GOLD,13).pack(fill="x")
        from scripts.weekly_learning_progress_view import UpdateView
        self.progress = UpdateView(progress, COSTS, label, self.combo, INK, GOLD, MUTED)
        label(log, "持续训练只在本窗口开启期间检查本地文件。只放入可用于训练的历史数据，保留独立盲测样本。", GOLD, 13).pack(fill="x")
        self.logs = tk.Text(log, bg=PANEL, fg=INK, font=(FONT,-13), relief="flat", state="disabled",
                            height=8, wrap="word", spacing3=5)
        self.logs.pack(fill="both", expand=True, pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reload()
        self.tick_id = root.after(120, self.drain)
        self.watch_id = root.after(15000, self.watch)

    def combo(self, parent, options, width):
        c = ttk.Combobox(parent, values=list(options), state="readonly", width=width)
        c.current(0)
        return c

    def say(self, msg, color=BLUE):
        self.status.config(text=msg[:112], fg=color)
        self.logs.config(state="normal")
        self.logs.insert("end", datetime.now().strftime("%H:%M:%S")+"    "+msg+"\n")
        self.logs.see("end")
        self.logs.config(state="disabled")

    def reload(self, updates=None):
        self.progress.clear()
        try:
            self.journal = j = Journal(ROOT/"versions", LOCK)
            self.shadow = s = Journal(STREAM, LOCK)
            for trial in (j, s):
                for _ in trial.verified():
                    pass
            self.study = read_assessment(j)
            self.version_keys = {}
            for lane, title in ((s,"增量"), (j,"历史")):
                for key in reversed(lane.versions):
                    info = lane.versions[key]
                    name = f'{info["decision"]}   {title}   {info["telemetry"]["device"].upper()}   {key[:8]}'
                    self.version_keys[name] = lane, key
            self.choice["values"] = list(self.version_keys) or ["暂无版本"]
            target = s.pin or j.pin or s.latest or j.latest
            self.choice.current(next((i for i, (_, k) in enumerate(self.version_keys.values()) if k==target), 0))
            self.feedback()
            from scripts.check_weekly_retrain_value import historical_view
            archived = historical_view(j)
            if archived is not None:
                self.progress.load(*archived, historical=True)
            if updates is not None:
                if updates["latest"] != s.latest:
                    raise ValueError("续训版本已变化，请重新核验。")
                self.progress.load([(k, v["decision"]) for k, v in s.versions.items()],
                                   updates["receipts"])
            self.details()
            self.render()
            next_date = FIRST+len(s.versions)*WEEK
            chips = Counter(e["telemetry"]["device"] for e in j.versions.values())
            self.note.config(text=f'历史训练   GPU {chips["cuda"]}  版  /  CPU {chips["cpu"]}  版      ·      增量 {len(s.versions)} 版      ·      下个增量决策日  {next_date} UTC      ·      独立前向模拟不变')
            self.say("已载入本地研究记录。持续训练只在本窗口中运行，无后台服务。")
            return True
        except Exception as exc:
            self.study, self.version_keys, self.corrected = None, {}, {}
            self.progress.clear()
            for stat in self.stats:
                stat.config(text="—", fg=MUTED)
            self.plot.delete("all")
            self.choice.set("")
            self.choice["values"] = ()
            self.table.delete(*self.table.get_children())
            self.feedback_table.delete(*self.feedback_table.get_children())
            for field in (self.note, self.detail, self.info, self.feedback_note):
                field.config(text="")
            self.verdict.config(text="资料校验失败，已隐藏原有结果。")
            self.say("未能载入记录，请核验版本。"+str(exc), GOLD)
            return False

    def feedback(self):
        from scripts.weekly_learning_feedback import FOLDER, HEADS, RULE
        import json
        self.corrected = {}
        self.feedback_table.delete(*self.feedback_table.get_children())
        summary = FOLDER/"historical.json"
        if not summary.exists():
            self.feedback_note.config(text="尚无完整的纠偏研究记录。")
            return
        raw = summary.read_bytes()
        if digest(raw) != "1bd9526aa22d2a8afedb8eef6ac1e9ff5cac4e016c7e9cd5298755477af70712":
            raise ValueError("历史纠偏记录已变化")
        totals = json.loads(raw)
        parent = RULE
        last = None
        for book in (self.journal,self.shadow):
            for key, event in book.versions.items():
                path = FOLDER/"issued"/(event["decision"]+".json")
                if not path.exists():
                    self.feedback_note.config(text="新版本尚待纠偏，请点击「检查并训练」。")
                    return
                payload = path.read_bytes()
                last = json.loads(payload)
                if last["parent"] != parent or last["key"] != key or last["rule"] != RULE:
                    raise ValueError("纠偏记录与预测版本不匹配")
                self.corrected[key] = last["values"]
                parent = digest(payload)
            if book is self.journal and parent != totals["last"]:
                raise ValueError("历史纠偏摘要与预测记录不匹配")
        if not last:
            return
        self.feedback_note.config(text=f'最近版本  {last["decision"]}   ·   只学习截至 {last["cutoff"]} 可知的误差')
        for h, title in zip(HEADS, HEAD_NAMES, strict=True):
            m = last["policy"][h]
            stats = totals["heads"][h]["all"]
            changes = [f'{stats["mixed"]["mse"]/stats[k]["mse"]-1:+.2%}' for k in ("raw","flat")]
            self.feedback_table.insert("", "end", values=(title,STATES[m["status"]],m["informative"],
                f'{m["weight"]:.1%}',stats["weeks"],*changes))

    def details(self):
        self.table.delete(*self.table.get_children())
        if self.choice.get() not in self.version_keys:
            self.info.config(text="尚未训练。")
            return
        j, key = self.version_keys[self.choice.get()]
        p = j.load(key)
        m, g = p["model"], p["calibration"]
        self.info.config(text=f'训练 {m["observations"]} 条  ·  截至 {m["latest_bar"]}  ·  校准截至 {g["last_observation"]}  ·  {WHY[g["reason"]]}  ·  评分不代表盈利概率，纠偏结果只供对照')
        overlay = self.corrected.get(key, {})
        def correction(head, s):
            item = overlay.get(head, {}).get(s)
            return f"{item[2]:.2%}" if item else "—"
        for row in p["forecasts"]:
            for s, amount in row["targets"]["half"].items():
                pred = row["heads"].get(s)
                fields = ("—",)*5 if not pred else (f"{pred[0]:+.2%}", correction("weekly_return",s),
                    f"{pred[1]:.2%}", correction("adverse",s), f"{pred[4]:.3f}")
                ai = row["targets"]["ai"][s]
                reason = "未入选" if not pred else ("保持原分配" if ai==amount and row["reason"]=="rotate" else WHY[row["reason"]])
                self.table.insert("", "end", values=(s,*fields, f"{amount:.0f}", f"{ai:.0f}", reason))

    def render(self):
        self.stats[0].config(text=f"{len(self.journal.versions)} / {COUNT}")
        if not self.study:
            self.plot.delete("all")
            self.detail.config(text="")
            for field in self.stats[1:]:
                field.config(text="—",fg=MUTED)
            self.verdict.config(text="尚无完整对账结果。请先完成训练与核验。")
            return
        run = self.study["cases"][COSTS[self.price.get()]]
        ai, half = [run["summary"][k] for k in ("ai","half")]
        for field, val, suffix in zip(self.stats[1:], (ai["net"],run["pair"]["excess"],ai["dd"],
                run["pair"]["top_ai"]["ai"]["net"]), ("","","%",""), strict=True):
            field.config(text=(f"{val:.2f}%" if suffix else f"{val:+,.2f}"),
                         fg=INK if suffix else MINT if val>0 else GOLD)
        self.detail.config(text=f'固定半仓净收益  {half["net"]:+.2f}   ·   回撤  {half["dd"]:.2f}%       候选手续费  {ai["fee"]:.2f}   ·   滑点  {ai["slippage"]:.2f}       调仓周  {self.study["metrics"]["weeks"]} / {COUNT}')
        if self.study["development_screen"]:
            verdict = "开发筛选通过，仍需独立验证。当前不接入交易。"
        else:
            verdict = "未通过开发筛选  ·  保留固定半仓对照，候选只作研究。历史回放不计入前向验收。"
        self.verdict.config(text=verdict)
        self.graph()

    def graph(self):
        c = self.plot
        c.delete("all")
        if not self.study or c.winfo_width() < 200:
            return
        pair = self.study["cases"][COSTS[self.price.get()]]["total"]
        ys, dates = [0.], []
        for a,b in zip(pair["ai"]["weeks"], pair["half"]["weeks"], strict=True):
            ys.append(ys[-1]+a["net"]-b["net"])
            dates.append(a["start"])
        width, height = c.winfo_width()-87, max(65,c.winfo_height()-48)
        lo, hi = min(ys)-1, max(ys)+1
        def px(i): return 59 + i*width/(len(ys)-1)
        def py(v): return 15 + height*(hi-v)/(hi-lo)
        for v in (lo,0.,hi):
            c.create_line(px(0),py(v),px(COUNT),py(v),fill=LINE if v else "#536887")
            c.create_text(47,py(v),text=f"{v:+.1f}",font=("Consolas",-12),fill=MUTED,anchor="e")
        for i in (0,52,104,156,COUNT-1):
            c.create_text(px(i),height+33,text=dates[i][:7],anchor="e" if i==COUNT-1 else "center",
                          font=("Consolas",-12),fill=MUTED)
        c.create_line(*[v for i,y in enumerate(ys) for v in (px(i),py(y))],fill=MINT,width=2)
        x,y = px(COUNT),py(ys[-1])
        c.create_oval(x-4,y-4,x+4,y+4,fill=MINT,outline=PANEL)

    def open_spot(self):
        """Start an independent panel. This research process keeps its network guard."""
        import subprocess
        import sys
        from pathlib import Path
        from tkinter import messagebox
        root = Path(__file__).resolve().parents[1]
        try:
            subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-X", "utf8",
                              "-E", "-s", "-B", "-m", "scripts.spot_demo_ui"],
                             cwd=root, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            messagebox.showerror("无法打开实时模拟", "请从项目目录运行「币安实时模拟.cmd」。", parent=self.root)

    def folder(self):
        try:
            signature()
            INBOX.mkdir(exist_ok=True)
            os.startfile(INBOX.resolve())
            self.say("从 2026 年 10 月起，放入完整的 16 币现货日线 ZIP 和对应的 .CHECKSUM。支持按日或按月。")
        except (OSError, ValueError) as exc:
            self.say("无法打开训练目录。"+str(exc), GOLD)

    def select(self, follow):
        if self.busy or self.choice.get() not in self.version_keys:
            return
        chosen, key = self.version_keys[self.choice.get()]
        try:
            # Independent clocks: change only the research inspector, never a signed prediction.
            if chosen is self.shadow or follow:
                with Journal(STREAM, LOCK).writer() as j:
                    j.select(None if follow else key)
            elif self.shadow.pin:
                with Journal(STREAM, LOCK).writer() as j:
                    j.select(None)
            if chosen is self.journal or follow:
                pin(None if follow else key)
            if self.reload():
                self.say("已跟随最新训练版本。" if follow else "已固定回看版本 "+key[:12]+"，新训练不会覆盖它。")
        except Exception as exc:
            self.say("无法更改回看版本。"+str(exc), GOLD)

    def set_busy(self, running):
        self.busy = running
        for b in (self.train_button, self.audit_button, self.pin_button, self.follow_button):
            b.config(state="disabled" if running else "normal")
        self.stop_button.config(state="normal" if running else "disabled")
        self.device.config(state="disabled" if running else "readonly")

    def start(self, operation):
        if self.busy or self.closing:
            return
        try:
            if operation == "train":
                self.last_seen = signature()
                self.retry_at = 0.
        except Exception as exc:
            self.say(str(exc), GOLD)
            return
        device = DEVICES[self.device.get()]
        self.stop.clear()
        self.set_busy(True)
        self.say("正在执行离线训练…" if operation == "train" else "正在核对全部预测与逐笔账本…")
        self.worker = Thread(target=self.work, args=(operation,device), daemon=False)
        self.worker.start()

    def work(self, operation, device):
        def send(value):
            self.events.put(("msg", value))
        try:
            if operation == "train":
                r = run_update(device, send, self.stop)
                if self.stop.is_set():
                    end = "已停止，完整版本已保存。"
                else:
                    end = (f'本次新增 {r["new"]} 版，已结算 {r["matured"]} 周，'
                           f'待核对 {r["failed_books"]} 周。下一份完整标签需日线截至 {r["next_label"]} UTC。')
            else:
                r = audit(ROOT/"versions", cancelled=self.stop.is_set, include_progress=True)
                end = f'已复核 {r["versions"]} 版、{r.get("shadow",0)} 个增量和 {r.get("feedback",0)} 份纠偏记录，三档成本共 {sum(r["checked_fills"].values()):,} 条历史成交记录一致。'
            updates = None if self.stop.is_set() or r is None else r.get("updates")
            self.events.put(("done", (end, updates)))
        except InterruptedError:
            self.events.put(("stopped", "本次操作已停止。已保存的完整版本不变。"))
        except Incomplete as exc:
            self.events.put(("warning", "资料尚未完整，等待剩余文件。"+str(exc)))
        except DeviceBusy as exc:
            self.events.put(("deferred", "显卡暂忙，已保存进度。持续训练模式会自动重试。"+str(exc)))
        except Exception as exc:
            self.events.put(("warning", "任务已停止，保留原有版本。"+str(exc)))

    def drain(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "msg":
                    if isinstance(value, str):
                        self.say(value)
                    elif "weekly" in value:
                        self.say(f'已训练 {value["weekly"]} / {COUNT}     {value["decision"]}     {value["device"].upper()}     {WHY[value["calibration"]]}')
                    elif "shadow" in value:
                        self.say("增量版本已写入 "+value["shadow"])
                    else:
                        self.say("显卡负载较高，正在等待空闲。")
                else:
                    self.set_busy(False)
                    if kind=="deferred" and self.watching:
                        self.retry_at=monotonic()+60
                    updates = None
                    if kind == "done":
                        value, updates = value
                    if self.reload(updates):
                        self.say(value, GOLD if kind in ("warning","deferred") else MINT)
        except Empty:
            pass
        if self.closing and not self.busy:
            self.root.destroy()
        else:
            self.tick_id = self.root.after(120, self.drain)

    def toggle_watch(self):
        self.watching = not self.watching
        self.watch_button.config(text="关闭持续训练" if self.watching else "开启持续训练")
        if self.watching:
            self.last_seen = None
            self.start("train")
        else:
            self.say("已关闭文件监听。当前任务可单独停止。")

    def watch(self):
        if self.watching and not self.busy and not self.closing:
            try:
                if signature() != self.last_seen or (self.retry_at and monotonic()>=self.retry_at):
                    self.start("train")
            except Exception as exc:
                self.say(str(exc), GOLD)
        self.watch_id = self.root.after(15000, self.watch)

    def cancel(self):
        self.stop.set()
        if self.watching:
            self.toggle_watch()
        self.say("正在当前步骤结束时停止，已保存的版本不受影响。", GOLD)

    def close(self):
        if self.busy:
            self.closing = True
            self.cancel()
        else:
            self.root.after_cancel(self.tick_id)
            self.root.after_cancel(self.watch_id)
            self.root.destroy()


if __name__ == "__main__":
    offline()
    window = tk.Tk()
    LearningWindow(window)
    window.mainloop()
