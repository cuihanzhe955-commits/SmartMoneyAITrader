"""Single-host transport. Only Binance Spot Demo is addressable here.

No exchange SDK/production venue, proxy configuration, API URLs supplied by users,
redirect following or automatic resubmission. Credentials never reach the trainer.
"""

import hashlib
import hmac
import http.client
import json
import re
import ssl
import time
from urllib.parse import urlencode

from scripts.spot_demo_market import SYMBOLS, millis
from scripts.spot_demo_time import EXCHANGE_TIME

HOST = "demo-api.binance.com"
PREFIX = "/api/v3/"
PUBLIC = frozenset({"time", "exchangeInfo", "ticker/24hr"})
PRIVATE = frozenset(
    {
        ("GET", "account"),
        ("GET", "openOrders"),
        ("GET", "myTrades"),
        ("GET", "order"),
        ("POST", "order/test"),
        ("POST", "order"),
    }
)
KEY = re.compile(r"[A-Za-z0-9_-]{32,128}")
CID = re.compile(r"smatD[0-9a-f]{27}")


class DemoError(RuntimeError):
    def __init__(self, message, code=0, *, category=None):
        self.code = code
        self.category = category
        super().__init__(message)


class DemoReadInterrupted(DemoError):
    """Transport interruption on an idempotent account or clock read only."""


class DemoSlowClockRead(DemoReadInterrupted):
    """Discarded slow public sample. It must never become a signing timestamp."""


class DemoTransitDelay(DemoError):
    """A discarded, in-flight server sample. Only the periodic reader can recheck."""


def verify_request(method, name, fields):
    if name in PUBLIC and method == "GET":
        if (name == "time" and not fields) or (
            name != "time" and set(fields) == {"symbol"} and fields["symbol"] in SYMBOLS
        ):
            return False
        raise DemoError("模拟盘公开请求参数错误")
    if (method, name) not in PRIVATE:
        raise DemoError("不是模拟账户允许的请求")
    if name in ("account", "openOrders"):
        ok = not fields
    elif name == "myTrades":
        ok = (
            set(fields) == {"symbol", "orderId", "limit"}
            and type(fields["orderId"]) is int
            and fields["orderId"] >= 0
            and fields["limit"] == 1000
        )
    elif method == "GET":
        ok = set(fields) == {"symbol", "origClientOrderId"} and CID.fullmatch(
            str(fields["origClientOrderId"])
        )
    else:
        ok = (
            set(fields)
            == {"symbol", "side", "type", "timeInForce", "quantity", "price", "newClientOrderId"}
            and fields["side"] in ("BUY", "SELL")
            and fields["type"] == "LIMIT"
            and fields["timeInForce"] == "IOC"
            and CID.fullmatch(str(fields["newClientOrderId"]))
            and all(
                re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,18})?", str(fields[k])) and float(fields[k]) > 0
                for k in ("quantity", "price")
            )
        )
    if not ok or ("symbol" in fields and fields["symbol"] not in SYMBOLS):
        raise DemoError("模拟盘参数不符合现货限制")
    return True


class DemoTransport:
    def __init__(self, key=None, secret=None):
        self._key, self._secret = None, bytearray()
        self._conn = None
        self._last_response = None
        self.backoff = 0.0
        if key is not None or secret is not None:
            if not all(isinstance(x, str) and KEY.fullmatch(x) for x in (key, secret)):
                raise DemoError("请使用模拟盘专用的 HMAC 密钥对")
            self._key = key
            self._secret.extend(secret.encode("ascii"))

    def disconnect(self):
        self._key = None
        self._secret[:] = bytes(len(self._secret))
        self._secret.clear()
        self._drop()

    def _drop(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _send(self, method, url, body, headers):
        if time.monotonic() < self.backoff:
            raise DemoError("模拟盘请求冷却中", category="venue_cooldown")
        # A quiet strategy normally waits a full minute between reconciliations.
        # Renew an idle connection BEFORE the request. Never replay a failed transmission.
        if (
            self._conn is not None
            and self._last_response is not None
            and time.monotonic() - self._last_response >= 20
        ):
            self._drop()
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(
                HOST, 443, timeout=8, context=ssl.create_default_context()
            )
        resp = None
        try:
            self._conn.request(method, url, body, headers)
            resp = self._conn.getresponse()
            if resp.status in (403, 418, 429, 451):
                retry = resp.getheader("Retry-After", "")
                self.backoff = time.monotonic() + max(60, int(retry) if retry.isdecimal() else 180)
                if resp.status in (403, 418, 451):
                    self.backoff = float("inf")
                raise DemoError(
                    f"模拟服务限制访问（HTTP {resp.status}），已暂停", category="venue_cooldown"
                )
            if 300 <= resp.status < 400:
                raise DemoError("拒绝模拟服务重定向", category="venue_redirect")
            raw = resp.read(2_000_001)
            if len(raw) > 2_000_000:
                raise DemoError("模拟盘响应过大", category="venue_response")
            obj = json.loads(raw)
            code = obj.get("code", 0) if isinstance(obj, dict) else 0
            if resp.status != 200 or code != 0:
                code = code if type(code) is int and -99999 <= code < 0 else 0
                cause = {
                    -2015: "检查 Demo 密钥及权限",
                    -2014: "模拟密钥格式错误",
                    -1022: "签名无效",
                    -1021: "请同步电脑时钟",
                    -2013: "订单暂未查到，不会重复下单",
                    -1013: "交易规则拒绝",
                    -2010: "模拟订单拒绝",
                    -1007: "模拟盘超时",
                }.get(code, "需复核")
                category = (
                    "venue_timestamp"
                    if code == -1021
                    else "venue_auth"
                    if code in (-2015, -2014, -1022)
                    else "venue_response"
                )
                raise DemoError(
                    f"模拟服务返回 HTTP {resp.status}，代码 {code}，{cause}", code, category=category
                )
            self._last_response = time.monotonic()
            return obj
        except DemoError:
            self._drop()
            raise
        except (TimeoutError, ConnectionError, http.client.IncompleteRead, ssl.SSLEOFError) as exc:
            self._drop()
            endpoint = url.partition("?")[0]
            if (
                method == "GET"
                and endpoint in {PREFIX + "account", PREFIX + "openOrders", PREFIX + "time"}
                and (resp is None or resp.status == 200)
            ):
                stage = {
                    PREFIX + "time": "模拟盘公开取时",
                    PREFIX + "account": "模拟账户查询",
                    PREFIX + "openOrders": "模拟挂单核对",
                }[endpoint]
                problem = (
                    "TLS 连接中断" if isinstance(exc, ssl.SSLEOFError)
                    else "连接超时" if isinstance(exc, TimeoutError)
                    else "响应中断"
                )
                raise DemoReadInterrupted(f"{stage}时{problem}，请核对连接") from None
            raise DemoError("模拟服务断开或响应无效，请核对状态", category="venue_transport") from None
        except OSError:
            self._drop()
            raise DemoError("模拟服务断开或响应无效，请核对状态", category="venue_transport") from None
        except Exception:  # noqa: BLE001 - never propagate raw request or response details
            self._drop()
            raise DemoError("模拟服务断开或响应无效，请核对状态", category="venue_response") from None

    def clock(self):
        sent = millis()
        start = time.monotonic()
        data = self.call("GET", "time")
        ended = millis()
        span = 1000 * (time.monotonic() - start)
        stamp = data.get("serverTime") if isinstance(data, dict) else None
        drift = abs(ended - sent - span)
        midpoint = stamp - (sent + ended) // 2 if type(stamp) is int else None
        age = ended - stamp if type(stamp) is int else None
        # Only this branch can provide a timestamp for signing. In particular,
        # both slow paths below always raise, even if the server time is plausible.
        if (
            midpoint is not None and 0 <= span <= 3500
            and drift <= 1000 and abs(midpoint) <= 1800
        ):
            return stamp
        error = DemoError
        if midpoint is None:
            reason, hint = "malformed", "时间响应无效"
        elif span < 0 or drift > 1000:
            reason, hint = "wall_jump", "本机时钟发生跳变"
        elif span > 3500 and 0 <= age <= 1200:
            reason, hint, error = "slow_fresh", "取时往返超时", DemoSlowClockRead
        elif (
            3500 < span <= 8000 and drift <= 100 and abs(midpoint) <= 1800
            and sent < stamp < ended
        ):
            # The timestamp lies inside the measured request window, but
            # return-path latency made it too old. No stale sample can sign.
            reason, hint, error = "slow_transit", "取时响应在途中延迟", DemoTransitDelay
        elif span > 3500:
            reason, hint = "outside_window", "时间响应过旧或超出可核验范围"
        else:
            reason, hint = "server_skew", "交易所时间偏差超过 1.8 秒"
        failure = error(
            f"模拟盘时钟不同步或网络延迟过大，已停止提交（{hint}）", category="venue_clock"
        )
        # Diagnostic numbers only. Never attach a body, signed URL or headers.
        failure.clock_probe = {
            "at": ended, "reason": reason, "rtt_ms": round(span),
            "wall_delta_ms": round(drift),
            "age_ms": age if age is not None and abs(age) <= 60_000 else None,
            "offset_ms": midpoint if midpoint is not None and abs(midpoint) <= 60_000 else None,
        }
        raise failure

    def call(self, method, name, *, before_send=None, **params):
        signed = verify_request(method, name, params)
        url = PREFIX + name
        headers = {"User-Agent": "SMAT-Binance-Spot-Demo/1", "Accept": "application/json"}
        if signed:
            if not self._key:
                raise DemoError("尚未绑定模拟账户")
            if not EXCHANGE_TIME.ready():
                raise DemoError("交易所时间尚未核验，暂停模拟账户请求")
            stamp = self.clock()
            if not EXCHANGE_TIME.ready():
                raise DemoError("交易所校时已失效，暂停模拟账户请求")
            params.update(recvWindow=5000, timestamp=stamp)
            headers["X-MBX-APIKEY"] = self._key
        payload = urlencode(params)
        if signed:
            sig = hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
            payload += "&signature=" + sig
        if method == "GET":
            return self._send(method, url + ("?" + payload if payload else ""), None, headers)
        if name == "order" and before_send is None:
            raise DemoError("禁止提交没有持久化意图的模拟委托")
        if before_send is not None:
            before_send()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        return self._send(method, url, payload.encode("ascii"), headers)
