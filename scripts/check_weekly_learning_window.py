"""Windows integration check of this window only. Requires completed local development evidence."""
from time import monotonic, sleep
from unittest.mock import patch
import tkinter as tk

from scripts import weekly_learning_ui as ui
from scripts.weekly_learning_cycle import offline
from scripts.weekly_learning_data import COUNT


def check():
    root = tk.Tk()
    root.withdraw()
    root.geometry("1000x655+9000+9000")
    root.attributes("-alpha", 0.0)
    errors = []
    root.report_callback_exception = lambda _, value, _tb: errors.append(str(value))
    window = ui.LearningWindow(root)
    root.deiconify()
    root.update()
    origin = window.journal.head, window.shadow.head
    if not window.study or len(window.journal.versions) != COUNT:
        raise ValueError("Expected all historical snapshots")
    if ui.signature():
        raise ValueError("Run the UI regression with no pending user archive import")
    if not window.shadow.versions:
        raise ValueError("Run the local refresh once first")

    def settle():
        timeout = monotonic()+300
        while window.busy and monotonic() < timeout:
            root.update()
            sleep(.03)
        assert not window.busy and not errors, errors
        print(window.status.cget("text"), flush=True)
        assert window.status.cget("fg") == ui.MINT
        assert origin == (window.journal.head, window.shadow.head)

    def verify_increment():
        progress = window.progress
        window.tabs.select(3)
        root.update()
        assert progress.source.get() == progress.STREAM
        rows = progress.table.get_children()
        assert len(rows) == len(window.shadow.versions)
        for idx in range(len(ui.COSTS)):
            progress.price.current(idx)
            progress.price.event_generate("<<ComboboxSelected>>")
            root.update()
            ids = progress.table.get_children()
            assert len(ids) == len(rows)
            assert progress.note.winfo_reqwidth() <= progress.note.winfo_width()
            assert progress.detail.winfo_reqwidth() <= progress.detail.winfo_width()
            for ident in ids:
                values = progress.table.item(ident, "values")
                assert len(values) == 9 and values[1] in ("已对账", "未对账", "待结算")
                if values[1] != "已对账":
                    assert set(values[2:]) == {"—"}
            assert progress.table.xview() == (0.0, 1.0)
        progress.source.set(progress.HISTORY)
        progress.render()
        assert len(progress.table.get_children()) == COUNT-1
        progress.source.set(progress.STREAM)
        progress.render()
        assert len(progress.table.get_children()) == len(window.shadow.versions)
        assert not errors, errors

    for size in ("1000x655", "1170x758"):
        root.geometry(size+"+9000+9000")
        root.update()
        assert len(window.tabs.tabs()) == 5
        for tab in range(5):
            window.tabs.select(tab)
            root.update()
            assert window.tabs.index("current") == tab
            if tab == 0:
                assert len(window.plot.find_all()) > 10
                assert window.detail.winfo_reqwidth() <= window.detail.winfo_width()
            if tab == 1:
                assert window.info.winfo_reqwidth() <= window.info.winfo_width()
                for i in (0, 1, 30, len(window.version_keys)-1):
                    window.choice.current(i)
                    window.details()
                    assert len(window.table.get_children()) == 16
            if tab == 2:
                assert len(window.feedback_table.get_children()) == 4
                assert window.feedback_table.winfo_reqheight() <= window.feedback_table.winfo_height()
            if tab == 3:
                # The pinned history is available on open. Incremental scores must
                # stay empty until the independent archive check completes.
                p = window.progress
                assert p.source.get() == p.HISTORY and p.price.current() == 1
                assert len(p.table.get_children()) == COUNT-1
                assert p.note.winfo_reqwidth() <= p.note.winfo_width()
                assert p.detail.winfo_reqwidth() <= p.detail.winfo_width()
                assert p.table.xview() == (0.0, 1.0)
                for tier, name in enumerate(ui.COSTS.values()):
                    p.price.current(tier)
                    p.price.event_generate("<<ComboboxSelected>>")
                    root.update()
                    ids = p.table.get_children()
                    assert len(ids) == COUNT-1
                    shown = [p.table.item(ident, "values") for ident in ids]
                    assert all(row[1] == "已对账" for row in shown)
                    canonical = window.study["cases"][name]["total"]
                    for col, arm in ((2, "ai"), (4, "half")):
                        weeks = canonical[arm]["weeks"][1:]
                        assert [x[col] for x in shown] == [f'{x["net"]:+,.2f}' for x in reversed(weeks)]
                    if name == "stress":
                        important = next(x for x in shown if x[0] == "2024-02-25")
                        assert important[7] == "+18.60" and important[2] == important[4]
                p.price.current(1)
                p.source.set(p.STREAM)
                p.source.event_generate("<<ComboboxSelected>>")
                root.update()
                assert not p.table.get_children()
                p.source.set(p.HISTORY)
                p.render()
        for i, k in enumerate(ui.COSTS.values()):
            window.price.current(i)
            window.render()
            net = window.study["cases"][k]["summary"]["ai"]["net"]
            assert window.stats[1].cget("text") == f"{net:+,.2f}"
    # Fail closed without modifying an on-disk checksum.
    with patch.object(ui, "read_assessment", side_effect=ValueError("injected mismatch")):
        assert not window.reload()
        assert window.study is None and not window.plot.find_all()
        assert not window.table.get_children() and not window.feedback_table.get_children()
        assert not window.progress.table.get_children()
        assert all(field.cget("text") == "—" for field in window.stats)
    assert window.reload()
    window.watch_button.invoke()
    assert window.watching and window.busy
    settle()
    verify_increment()
    window.watch_button.invoke()
    assert not window.watching
    window.audit_button.invoke()
    assert window.busy
    settle()
    root.geometry("1000x655+9000+9000")
    verify_increment()
    # An in-flight comparison must not be displayed for another lineage.
    assert not window.reload({"latest": "different-version", "receipts": []})
    assert not window.progress.table.get_children()
    assert not window.feedback_table.get_children()
    assert window.reload()
    window.train_button.invoke()
    window.stop_button.invoke()
    settle()
    assert not errors and not window.watching
    window.close()
    print("UI PASS: 2 sizes, 5 tabs, 3 costs, 16 assets, 4 feedback heads, 194 paired weeks, shadow separation, stale tip refusal, failure clear, restart, audit, cancellation")


if __name__ == "__main__":
    offline()
    check()
