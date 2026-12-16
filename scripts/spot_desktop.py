"""Private desktop shell. The React renderer is entirely offline. Only Python owns Demo keys."""

import hashlib
import json
import os
import secrets
import sqlite3
import sys
import threading

from PySide6.QtCore import QEvent, QFile, QIODevice, QObject, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
)

from scripts.spot_demo_market import millis
from scripts.spot_demo_runner import PROJECT, Controller
from scripts.spot_demo_time import EXCHANGE_TIME
from scripts.spot_demo_wire import KEY
from scripts.spot_desk_view import ViewModel

BUNDLE = PROJECT / "frontend" / "spot-dist"
DEMO_URL = "https://demo.binance.com/en/my/settings/api-management"
TITLE = "Smart Money AI Trader  ·  实时模拟工作台"
DESK_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    ArithmeticError,
    LookupError,
    AttributeError,
    sqlite3.Error,
    MemoryError,
)
THEME = """
QDialog,QMessageBox{background:#101721;color:#ebf2fa}
QLabel{background:transparent;color:#aab9cc;font:10pt "Microsoft YaHei UI"}
QLabel#title{color:#f0f5fa;font:bold 15pt "Microsoft YaHei UI"}
QLabel#caption{color:#58d6bc;font:bold 9pt "Segoe UI"}
QLineEdit{border:1px solid #304154;background:#0a1019;border-radius:7px;color:#f0f6fc;
    padding:10px;selection-background-color:#236158;font:11pt "Segoe UI"}
QLineEdit:focus{border:1px solid #59cfb7}
QPushButton{background:#182230;border-radius:7px;border:1px solid #304154;font:10pt "Microsoft YaHei UI";
    color:#d8e3f3;padding:9px 16px}
QPushButton:hover{background:#253145}
QPushButton#submit{background:#56dfbc;border:0;color:#0a231e;font-weight:700}
QPushButton#submit:hover{background:#80ebd1}
QPushButton#submit:disabled{background:#233b3b;color:#88a6a6}
"""


def icon():
    image = QPixmap()
    image.loadFromData(
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="80" height="80">'
        b'<rect width="40" height="40" rx="11" fill="#64e4c2"/>'
        b'<path d="m8 25 8-11 8 11 8-11" fill="none" stroke="#091b1d" stroke-width="4" '
        b'stroke-linecap="round" stroke-linejoin="round"/></svg>',
        "SVG",
    )
    return QIcon(image)


def html():
    file = QFile(":/qtwebchannel/qwebchannel.js")
    if not file.open(QIODevice.OpenModeFlag.ReadOnly):
        raise RuntimeError("缺少桌面通信组件")
    channel = bytes(file.readAll()).decode("utf8")
    file.close()
    css = (BUNDLE / "desk.css").read_text(encoding="utf-8")
    js = (BUNDLE / "desk.js").read_text(encoding="utf-8")
    nonce = secrets.token_hex(16)
    policy = (
        f"default-src 'none'; connect-src 'none'; img-src data:; style-src 'unsafe-inline'; "
        f"script-src 'nonce-{nonce}'; base-uri 'none'; object-src 'none'; form-action 'none'"
    )
    if "</script" in js.lower() or "</style" in css.lower():
        raise RuntimeError("无效的桌面资源")
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        f"<style>{css}</style></head><body><div id='root'></div>"
        f'<script nonce="{nonce}">{channel}</script><script nonce="{nonce}">{js}</script></body></html>'
    )


class Offline(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        if info.requestUrl().scheme() not in ("data", "about"):
            info.block(True)


class Page(QWebEnginePage):
    def acceptNavigationRequest(self, url, kind, main):
        return main and url.scheme() in ("data", "about")

    def createWindow(self, kind):
        return None

    def javaScriptConsoleMessage(self, level, message, line, source):
        # Do not echo page state to logs.
        pass


class ConnectDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("连接币安现货模拟账户")
        self.setStyleSheet(THEME)
        self.setMinimumWidth(478)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(11)
        layout.addWidget(QLabel("BINANCE    /    SPOT DEMO", objectName="caption"))
        layout.addWidget(QLabel("连接模拟账户", objectName="title"))
        layout.addWidget(QLabel("使用币安 Demo 的 HMAC 密钥对。连接后只读核对余额和挂单。"))
        self.fields = []
        for name in ("API Key", "Secret Key"):
            layout.addSpacing(4)
            layout.addWidget(QLabel(name))
            field = QLineEdit()
            field.setPlaceholderText("粘贴模拟专用 " + name)
            field.setMaxLength(512)
            field.setEchoMode(QLineEdit.EchoMode.Password)
            field.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
            field.setInputMethodHints(
                Qt.InputMethodHint.ImhHiddenText | Qt.InputMethodHint.ImhNoPredictiveText
            )
            self.fields.append(field)
            layout.addWidget(field)
        layout.addWidget(QLabel("密钥仅供本次桌面会话使用，断开或退出后需重新输入。"))
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        submit = QPushButton("连接并核对", objectName="submit")
        submit.setDefault(True)
        submit.setEnabled(False)
        submit.clicked.connect(self.accept)
        for field in self.fields:
            field.textChanged.connect(
                lambda: submit.setEnabled(all(KEY.fullmatch(f.text().strip()) for f in self.fields))
            )
        buttons.addWidget(cancel)
        buttons.addWidget(submit)
        layout.addLayout(buttons)

    def get_pair(self):
        try:
            if self.exec() == QDialog.DialogCode.Accepted:
                return tuple(field.text().strip() for field in self.fields)
        finally:
            for field in self.fields:
                field.clear()
            self.deleteLater()


class Bridge(QObject):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.model = ViewModel(host.controller)

    @Slot(str, result=str)
    def read(self, symbol):
        host = self.host
        try:
            return self.model.render(symbol, loading=not host.started.is_set(), error=host.failure)
        except DESK_ERRORS:
            host.controller.halt("面板状态异常，已暂停官方模拟", cause="renderer")
            return json.dumps({"unavailable": True})

    @Slot(str, result=str)
    def act(self, action):
        host = self.host
        if host.closing or host.dialog_open:
            return "请先完成当前操作"
        if action == "tray":
            if (
                host.tray is None
                or not host.tray.isVisible()
                or not QSystemTrayIcon.isSystemTrayAvailable()
            ):
                return "系统托盘当前不可用，可使用窗口最小化。"
            host.hide()
            return ""
        if action == "manage":
            return "" if QDesktopServices.openUrl(QUrl(DEMO_URL)) else "无法打开模拟密钥管理页"
        if action not in {"pause", "test", "arm", "connect", "disconnect", "sync"}:
            return "未知操作"
        if not host.started.is_set() or host.failure:
            return "工作台尚未就绪"
        if action not in {"pause", "disconnect"} and not EXCHANGE_TIME.ready():
            return "尚未确认交易所时间，暂不发起签名请求"
        pair = None
        host.dialog_open = True
        try:
            if action == "connect":
                pair = ConnectDialog(host).get_pair()
                if not pair:
                    return ""
            if action == "arm":
                choice = QMessageBox.question(
                    host,
                    "启用币安现货模拟执行",
                    "确认按周模型向币安 Demo 发送模拟限价 IOC 委托？\n"
                    "单笔买入不超过 75 USDT，合计建仓不超过 800 USDT。\n"
                    "暂停后不会自动平仓。退出工作台后不再执行，不会自动重启。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if choice != QMessageBox.StandardButton.Yes:
                    return ""
            if host.closing or not host.controller.request(action, pair):
                return "当前状态不允许此操作，请核对模拟连接或稍后再试"
            return ""
        finally:
            host.dialog_open = False
            pair = None


class Workspace(QMainWindow):
    def __init__(self, controller, initial_pair=None, *, start_workers=True):
        super().__init__()
        self.started = threading.Event()
        self.controller = controller
        self.failure = ""
        self.closing = self.dialog_open = False
        self.worker = None
        self.initial = initial_pair
        self.setWindowTitle(TITLE)
        self.setMinimumSize(560, 480)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1512, screen.width() - 36), min(946, screen.height() - 52))
        self.setStyleSheet(THEME)
        self.tray = None
        self.view = QWebEngineView(self)
        self.setCentralWidget(self.view)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.view.setAcceptDrops(False)
        # QWebEngineProfile(parent) without storage name is always off-the-record.
        self.profile = QWebEngineProfile(QApplication.instance())
        if not self.profile.isOffTheRecord():
            raise RuntimeError("需要无痕渲染环境")
        self.filter = Offline(self.profile)
        self.profile.setUrlRequestInterceptor(self.filter)
        self.profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
        self.profile.downloadRequested.connect(lambda d: d.cancel())
        page = Page(self.profile, self.view)
        page.setBackgroundColor(QColor("#090f17"))
        self.view.setPage(page)
        settings = page.settings()
        for item in (
            "LocalStorageEnabled",
            "LocalContentCanAccessRemoteUrls",
            "LocalContentCanAccessFileUrls",
            "JavascriptCanOpenWindows",
            "JavascriptCanAccessClipboard",
            "JavascriptCanPaste",
            "PluginsEnabled",
            "AllowRunningInsecureContent",
            "ScreenCaptureEnabled",
        ):
            settings.setAttribute(getattr(QWebEngineSettings.WebAttribute, item), False)
        self.bridge = Bridge(self)
        self.channel = QWebChannel(page)
        self.channel.registerObject("desk", self.bridge)
        page.setWebChannel(self.channel)
        page.renderProcessTerminated.connect(self.renderer_failed)
        self.view.setHtml(html())
        if start_workers:
            self.worker = threading.Thread(target=self.run_session, name="spot-clock")
            self.worker.start()
        else:
            self.started.set()

    def run_session(self):
        ctl = self.controller
        try:
            calibrated = EXCHANGE_TIME.refresh()
            if ctl.stop.is_set():
                return
            ctl.start()
            if self.initial and calibrated:
                ctl.request("connect", self.initial)
            if not calibrated:
                ctl.halt("交易所双源校时未通过。保留公开观察，稍后自动重试校时", cause="clock_check")
            self.initial = None
            self.started.set()
            while not ctl.stop.wait(300 if calibrated else 60):
                calibrated = EXCHANGE_TIME.refresh()
                if not calibrated:
                    ctl.halt("交易所校时未通过，官方模拟已暂停", cause="clock_check")
        except DESK_ERRORS as exc:
            self.failure = (
                "已有实例占用模拟账本，请先关闭旧窗口。"
                if "writer is already active" in str(exc)
                else "模拟工作台初始化异常，请核对数据目录与运行依赖。"
            )
            ctl.halt(self.failure)
        finally:
            self.initial = None

    def renderer_failed(self, *args):
        self.controller.halt("渲染进程中断，已停止官方模拟", cause="renderer")
        if not self.closing:
            self.failure = "渲染中断，模拟已暂停。请重新打开工作台。"
            if self.isVisible() and not self.isMinimized():
                QMessageBox.warning(self, "显示已中断", self.failure)
                self.close()

    def setup_tray(self):
        """No popup on startup. Restore only on an explicit local user action."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return False
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.menu = QMenu(self)
        self.menu.addAction("打开实时模拟工作台", self.focus_desk)
        self.pause_action = self.menu.addAction("暂停官方模拟", lambda: self.controller.request("pause"))
        self.menu.addSeparator()
        self.menu.addAction("安全退出", self.close)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray_timer = QTimer(self)
        self.tray_timer.timeout.connect(self._tray_state)
        self.tray_timer.start(2000)
        self._tray_state()
        self.tray.show()
        return True

    def _tray_state(self):
        ctl = self.controller
        with ctl.guard:
            armed = ctl.armed.is_set()
            connected = ctl.state["account"]["connected"]
            fault = self.failure or ctl.state.get("fault")
            service = ctl._execution_health(millis())
        if fault:
            label = "需要检查"
        elif armed and service["phase"] != "running":
            label = "官方模拟检查中" if service["phase"] == "starting" else "模拟状态待核验"
        elif armed:
            label = "币安 Demo 模拟执行中"
        elif connected:
            label = "币安 Demo 已连接，执行已暂停"
        else:
            label = "本地模拟"
        self.tray.setToolTip("Smart Money AI Trader · " + label)
        self.pause_action.setEnabled(armed and not self.closing)

    def _tray_activated(self, reason):
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.focus_desk()

    def focus_desk(self):
        if self.closing:
            return
        if not self.isVisible() or self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event):
        if not self.closing:
            state = self.controller.snapshot()
            if (state["armed"] or state["busy"] or state["book"].get("inventory")) and (
                QMessageBox.question(
                    self,
                    "安全退出",
                    "退出会停止模拟执行，不会清仓。已发委托和模拟持仓将保留，"
                    "下次打开需要重新连接并核对。确认退出？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                != QMessageBox.StandardButton.Yes
            ):
                event.ignore()
                return
            self.closing = True
            self.setWindowTitle("正在安全关闭，等待已发请求返回…")
            self.view.setEnabled(False)
            self.controller.begin_close()
        if (self.worker and self.worker.is_alive()) or any(
            t.is_alive() for t in self.controller.threads
        ):
            event.ignore()
            QTimer.singleShot(125, self.close)
            return
        event.accept()
        if self.tray is not None:
            self.tray.hide()
            QTimer.singleShot(0, QApplication.instance().quit)

    def finish(self):
        self.controller.begin_close()
        if self.worker:
            self.worker.join()
        self.controller.close()
        self.initial = None
        self.view.page().setWebChannel(None)


def launch(initial_pair=None, *, quiet=False, controller=None):
    # Only a focus notification is exchanged by a second launch. Never forward a credential.
    os.chdir(PROJECT)
    for name in (
        "QTWEBENGINE_REMOTE_DEBUGGING",
        "QTWEBENGINE_CHROMIUM_FLAGS",
        "QTWEBENGINE_DISABLE_SANDBOX",
    ):
        os.environ.pop(name, None)
    app = QApplication(["SmartMoneyAITrader"])
    app.setApplicationName("Smart Money AI Trader")
    app.setWindowIcon(icon())
    app.setStyleSheet(THEME)
    app.setQuitOnLastWindowClosed(not quiet)
    name = "smat-spot-" + hashlib.sha256(os.fsencode(str(PROJECT).casefold())).hexdigest()[:24]
    if not quiet:
        client = QLocalSocket()
        client.connectToServer(name)
        if client.waitForConnected(400):
            client.disconnectFromServer()
            return 0
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    if not server.listen(name):
        if not quiet:
            QMessageBox.warning(None, "实时模拟", "本机工作台已存在或无法建立桌面通信，请查看现有窗口。")
        return 1
    panel = None
    try:
        if quiet and not QSystemTrayIcon.isSystemTrayAvailable():
            return 2
        panel = Workspace(controller if controller is not None else Controller(), initial_pair)
        initial_pair = None

        def focus():
            while server.hasPendingConnections():
                incoming = server.nextPendingConnection()
                incoming.close()
                incoming.deleteLater()
            panel.focus_desk()

        server.newConnection.connect(focus)
        if not panel.setup_tray() and quiet:
            return 2
        if not quiet:
            panel.show()
        return app.exec()
    except DESK_ERRORS:
        if not quiet:
            QMessageBox.critical(None, "启动失败", "请核对桌面组件与项目内的实时模拟资源。未启动实盘。")
        return 1
    finally:
        server.close()
        if panel:
            panel.finish()
            panel.deleteLater()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    sys.exit(launch())
