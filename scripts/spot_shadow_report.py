"""Write a self-contained read-only comparison for the local operator. No account fields."""

from pathlib import Path
import hashlib
import json
import re

from scripts import spot_shadow_data as ds

ROOT = ds.ROOT

# Only include individually replay-checked, local summaries. No raw samples or account identifiers.
RISK_DIGESTS = {
    "frozen": "2eb05054fbb38ffe7d5c42a2bf540660269cc27c7a5a2550de6796673d989515",
    "equal": "000cc6328221343e80d9bc9b5aad8e873a35ee14b225b44cd4af96277de92766",
    "timing": "4ca97b37edc4f84fcf15fc6ab28a0d405baa6fefef8015b9ed38d16ac3b6a7f2",
}
EVENT_DIGEST = "2a3a1aab423fe1e18c6062afe24b110ef64fd7a14c23225224a51def6fb92231"
CALENDAR_DIGEST = "59a273e0ec948b46240836a1d0c76e839bf5f4f44d656c197180a377e7cd323c"
CLOSED_DIGEST = "99ddd692f362d1b902ca99ab9289443d1a2e93c9d9320670a66567778d94e969"
RECEIPT_DIGEST = "3aa191a7258e6472511da2e956dd7a6ad01d8e825f7006a666a38b9ea87ec555"


def load(path):
    return json.loads(path.read_text("utf-8-sig"))


def risk_evidence():
    results = {}
    for tag, digest in RISK_DIGESTS.items():
        content = (ROOT / "tail" / tag / "score.json").read_bytes()
        ds.check(
            hashlib.sha256(content).hexdigest() == digest, "unverified risk evidence"
        )
        report = json.loads(content)
        results[tag] = {
            key: report[key] for key in ("pooled", "monthly", "assets", "gate")
        }
        if tag == "timing":
            results[tag]["intervals"] = report["intervals"]
    return results


def scheduled_evidence():
    body = (ROOT / "scheduled-windows.json").read_bytes()
    ds.check(
        hashlib.sha256(body).hexdigest() == CALENDAR_DIGEST, "changed scheduled windows"
    )
    block = json.loads(body)
    ds.check(
        block["scope"] == "retrospective_only_no_trades_no_live_news",
        "not an offline event sample",
    )
    return {
        "releases": [
            {
                "at": r["time"],
                "moves": [s["btc5"] for s in r["rows"]],
                "alerts": r["rows"][1]["drops5"],
            }
            for r in block["release"]
        ],
        "base": block["matched_controls"],
        "main": block["on_date"],
    }


def verified_inputs(result, *, finished):
    register = load(ROOT / "evaluation-locked.json")
    p = ds.plan()
    ds.check(
        result["type"] == "paper-only" and result["eligibility"] == "DO_NOT_PROMOTE",
        "paper report required",
    )
    ds.check(
        register["at"] < p["future_from"]
        and register["protocol"] == result["primary"]
        and register["reaction"] == result["secondary"]
        and register["model"] == result["model_lock"],
        "unregistered experiment",
    )
    ds.check(
        set(register["sources"]) == {"train", "data", "watch", "ledger", "score"},
        "incomplete experiment manifest",
    )
    for file, key in (
        ("plan.json", "protocol"),
        ("secondary.json", "reaction"),
        ("reviewed/model.json", "model"),
    ):
        ds.check(ds.digest(ROOT / file) == register[key], "changed study input")
    for key, h in register["sources"].items():
        ds.check(
            key in {"train", "data", "watch", "ledger", "score"}
            and ds.digest(Path(__file__).with_name(f"spot_shadow_{key}.py")) == h,
            "method changed",
        )
    if finished:
        if "supplement" in result:
            from scripts.spot_shadow_reconcile import LOCK, score

            ds.check(
                result["supplement"] == LOCK
                and result["complete"] is False
                and result["audit"]["strict_replay"] is False
                and result["audit"]["individual_times_proven"] is False
                and result["audit"]["asof_inferred"] is True
                and hashlib.sha256(ds.encode(result)).hexdigest() == CLOSED_DIGEST,
                "diagnostic result must remain unverified",
            )
        else:
            from scripts.spot_shadow_score import score

        line = (ROOT / "logs/watch.log").read_text("utf8").splitlines()
        ds.check(
            any(x.endswith(result["audit"]["head"]) for x in line)
            and result["audit"]["rechecked"]
            and result["audit"]["end"],
            "missing observer receipt",
        )
        ds.check(
            ds.encode(result) == ds.encode(score()),
            "result does not match sealed observations",
        )
    return p


def build(result, *, finished=False):
    p = verified_inputs(result, finished=finished)
    from scripts.spot_shadow_gpu_report import evidence

    supplemental = "supplement" in result
    gpu = (
        evidence(result["capture"]["sha256"], finished=finished)
        if supplemental
        else None
    )
    official = (
        ROOT.parent
        / "spot-demo-feedback-v1"
        / str(p["source_capture"]["begin"])
        / "复核统计.json"
    )
    order_info = None
    if official.is_file():
        if supplemental:
            ds.check(ds.digest(official) == RECEIPT_DIGEST, "changed pilot receipts")
        data = load(official)
        if data["capture"]["sha256"] == result["capture"]["sha256"]:
            receipts = data["receipts_independent_of_quotes"]
            order_info = {
                k: receipts[k]
                for k in ("intents", "matched_trades", "pending_reconciliation")
            }
    model = load(ROOT / "reviewed/model.json")
    rows = {}
    for k, v in result["economics"]["ledgers"].items():
        rows[k] = {
            name: v[name]
            for name in [
                "completed",
                "unresolved",
                "mark_gaps",
                "base",
                "stress",
                "reasons",
            ]
        }
    events = []
    material = (ROOT / "market-events.json").read_bytes()
    ds.check(
        hashlib.sha256(material).hexdigest() == EVENT_DIGEST, "changed event windows"
    )
    for release in json.loads(material)["events"]:
        ds.check(
            [w["shift"] for w in release["windows"]] == [-7, 0, 7], "missing control"
        )
        events.append(
            dict(
                label=release["event"],
                t=release["reference_ms"],
                changes=[u["btc_5bp"] for u in release["windows"]],
                broad=release["windows"][1]["first_broad_selloff"],
                jump=release["windows"][1]["jump_symbols"],
                symbols=release["windows"][1]["symbols"],
            )
        )
    return dict(
        complete=bool(finished and result["complete"]),
        start=p["future_from"],
        last=min(
            result["capture"]["last"],
            p["future_before"],
            (result["audit"].get("end") or {}).get("at", p["future_before"]),
        ),
        until=p["future_before"],
        gpu=gpu,
        interrupted=bool(
            result["capture"]["ended"] and not result["capture"]["complete"]
        ),
        submitted=result["audit"]["predictions"],
        feedback_gaps=sum(
            len(x["omitted"]) for x in result["audit"].get("feedback_checks", [])
        ),
        inferred=supplemental,
        capture_start=result["capture"]["begin"],
        proof=result["audit"]["head"][:12],
        confirmed=order_info,
        summary=result["coverage"],
        quality=result["quality"],
        regimes=result["regimes"],
        risk=result["auxiliary"],
        blocks=result["blocks"],
        economic=rows,
        tail=risk_evidence(),
        schedule=scheduled_evidence(),
        window=dict(
            checks=result["capture"]["accounts_checked_at_distinct_times"],
            frames=result["capture"]["frames"],
            missing=result["capture"]["missing_frames"],
        ),
        threshold=result["economics"]["average_hurdle_bp"],
        scenario=load(ROOT / "secondary.json")["shocks"],
        opportunities=result["economics"]["coverage"],
        events=events,
        active=result["audit"]["end_weights"],
        updates=len([i for i in result["audit"]["updates"] if i["used"]]),
        device=model["gpu"],
        params=sum(r["parameters"] for r in model["members"]),
        multiplier=model["scale"],
        comparison=result["model_lock"][:12],
    )


def render(payload):
    html = Path(__file__).with_name("spot_shadow_dashboard.html").read_text("utf8")
    data = (
        ds.encode(payload)
        .decode()
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    ds.check(html.count("__SNAPSHOT__") == 1, "template injection marker")
    return html.replace("__SNAPSHOT__", data)


def publish(source):
    ds.check(
        bool(
            re.fullmatch(
                r"(?:result|supplement-closed|checkpoint-[0-9]+)\.json", source
            )
        ),
        "local study result required",
    )
    finished = source in {"result.json", "supplement-closed.json"}
    result = load(ROOT / source)
    if finished:
        ds.check(
            ("supplement" in result) == (source == "supplement-closed.json"),
            "wrong publication channel",
        )
    info = build(result, finished=finished)
    document = render(info).encode("utf8")
    path = ROOT / ("模型对照报告.html" if finished else f"阶段对照-{ds.ms()}.html")
    with path.open("xb") as f:
        f.write(document)
    return path, hashlib.sha256(document).hexdigest()


if __name__ == "__main__":
    import argparse

    options = argparse.ArgumentParser()
    options.add_argument("--source", default="result.json")
    print(*publish(options.parse_args().source))
