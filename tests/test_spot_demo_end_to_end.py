"""Exercise the complete simulation path below the HTTPS boundary. No exchange access."""

import hashlib
import hmac
import json
from urllib.parse import parse_qsl, urlsplit

import pytest

from scripts.spot_demo_orders import DemoSession
import scripts.spot_demo_wire as wire
import test_spot_demo_orders as fixtures


demo = fixtures.demo


def test_metadata_signed_account_test_ioc_and_receipt_use_only_demo(demo, monkeypatch):
    ledger, api = demo.ledger, demo.api
    clock = lambda: demo.state.now
    monkeypatch.setattr(wire, "millis", clock)
    names = []
    key = "placeholder_public_not_a_key_" + "1" * 12
    stub = "placeholder_private_not_a_key_" + "2" * 12

    class Wire:
        def __init__(self, host, port, timeout, context):
            assert host == "demo-api.binance.com" and port == 443
            assert context.check_hostname and timeout <= 10

        def request(self, verb, path, body, headers):
            url = urlsplit(path)
            assert not url.scheme and not url.netloc and url.path.startswith("/api/v3/")
            name = url.path[len("/api/v3/") :]
            names.append((verb, name))
            assert not (body and url.query)
            encoded = body.decode() if body is not None else url.query
            if name in ("time", "exchangeInfo", "ticker/24hr"):
                assert "X-MBX-APIKEY" not in headers and "signature" not in encoded and verb == "GET"
            else:
                assert headers["X-MBX-APIKEY"] == key
                encoded, sig = encoded.rsplit("&signature=", 1)
                expected = hmac.new(stub.encode(), encoded.encode(), hashlib.sha256).hexdigest()
                assert hmac.compare_digest(sig, expected)
            fields = dict(parse_qsl(encoded, strict_parsing=True))
            if name not in ("time", "exchangeInfo", "ticker/24hr"):
                assert fields.pop("timestamp") == str(clock()) and fields.pop("recvWindow") == "5000"
            if name == "time":
                result = dict(serverTime=clock())
            else:
                if name == "myTrades":
                    fields.update(orderId=int(fields["orderId"]), limit=int(fields["limit"]))
                if verb == "POST" and name == "order":
                    (intent,) = ledger.uncertain()
                    assert intent["id"] == fields["newClientOrderId"]
                    result = api.call(verb, name, lambda: None, **fields)
                else:
                    result = api.call(verb, name, **fields)
            self.payload = json.dumps(result).encode()

        def getresponse(self):
            return self

        status = 200

        def read(self, n):
            return self.payload[:n]

        def close(self):
            pass

    monkeypatch.setattr(wire.http.client, "HTTPSConnection", Wire)
    api_client = wire.DemoTransport(key, stub)
    session = DemoSession(api_client, ledger, lambda: demo.state.active, clock)
    assert session.sync()["connected"]
    assert session.test(demo.quotes)["tested"]
    assert ("POST", "order") not in names
    result = session.step(demo.signal, demo.key, demo.quotes)
    assert result["count"] == 1 and not ledger.uncertain()
    assert names.count(("POST", "order/test")) == 2
    assert names.count(("POST", "order")) == 1
    assert names.count(("GET", "order")) == names.count(("GET", "myTrades")) == 1
    assert len(api.posts) == 1 and api.posts[0]["side"] == "BUY"
    session.step(demo.signal, demo.key, demo.quotes)
    assert len(api.posts) == 1
    who = session.who
    session.disconnect()
    assert api_client._key is None and not api_client._secret
    with pytest.raises(wire.DemoError, match="尚未绑定"):
        api_client.call("GET", "account")
    rows = json.dumps([dict(row) for row in ledger.rows(who)])
    assert key not in rows and stub not in rows
    assert ledger.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
