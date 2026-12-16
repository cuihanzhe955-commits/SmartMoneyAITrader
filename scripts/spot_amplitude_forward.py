"""One bounded shadow run using only public spot closes. No exchange client, account, or order path."""

from __future__ import annotations

import http.client
import os
import ssl
import time
from pathlib import Path

import numpy as np

from scripts import spot_amplitude_data as d
from scripts import spot_amplitude_eval as metrics
from scripts import spot_amplitude_public as candles
from scripts import spot_amplitude_study as study
from scripts import spot_amplitude_train as model
from scripts import spot_demo_time as timing
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_gpu_data as gd

M = metrics.MINUTE
PERIOD = 240 * M
HISTORY = "3e4b8e1c40c084315bd1b266d80850560040890d087102623031ecf8f389c5ef"
OUTPUT = d.ROOT / "forward"
WARMUP = 916
N = 4


class PublicClock(timing.ExchangeTime):
    """Keep the original two-source checks. Only retry if transport failed, not if clocks disagreed."""

    def refresh(self, probe=None):
        self.interrupted = False
        ctx = ssl.create_default_context()

        def capture(host, _):
            try:
                return (probe or timing._sample)(host, ctx)
            except (ConnectionError, TimeoutError, http.client.IncompleteRead, ssl.SSLEOFError):
                self.interrupted = True
                raise

        return super().refresh(probe=capture)


def online(prices):
    """64 features exactly as at the close. No y, target, placeholder candles or future bars."""
    ds.check(
        prices.shape == (WARMUP, len(d.ASSETS)) and np.isfinite(prices).all() and (prices > 0).all(),
        "incomplete input",
    )
    logs = np.log(prices[::15])
    moves = np.diff(logs, axis=0) * 1e4
    rms = np.sqrt(np.mean(moves[-60:] ** 2, axis=0))
    peer = np.sqrt(np.mean(moves[-61:-1] ** 2, axis=0))
    cols = []
    for n in gd.SPANS:
        gain = (logs[-1] - logs[-1 - n]) * 1e4
        vol = np.sqrt(np.mean(moves[-n:] ** 2, axis=0))
        down = np.sqrt(np.mean(np.minimum(0, moves[-n:]) ** 2, axis=0))
        norm = gain / (np.sqrt(n) * (rms + 1))
        cols.extend([norm, np.log1p(vol) / 3, down / (rms + 1)])
        for coin in ("BTCUSDT", "ETHUSDT"):
            i = d.ASSETS.index(coin)
            ref = (logs[-2, i] - logs[-2 - n, i]) * 1e4 / (np.sqrt(n) * (peer[i] + 1))
            cols.extend([np.full(len(d.ASSETS), ref), norm - ref])
        cols.append(vol / (rms + 1))
    return np.column_stack(cols).clip(-8, 8).astype(np.float32), np.sqrt(25 + 16 * rms**2).clip(5, 600)


def slots(now_ms):
    first = ((now_ms + 3 * M + PERIOD - 1) // PERIOD) * PERIOD
    return [first + i * PERIOD for i in range(N)]


def verified(clock):
    ds.check(clock.snapshot()["verified"], "unverified exchange clock")
    return clock.now()


def checked_history():
    folder = study.SCORES
    meta = d.load_json(folder / "result.json")
    ds.check(
        ds.digest(folder / "result.json") == HISTORY
        and meta["freeze"] == study.commitment()
        and ds.digest(folder / "vectors.npz") == meta["vectors"]
        and ds.digest(folder / "cashflows.jsonl") == meta["ledger"]
        and meta["executable"] is False,
        "missing sealed holdout",
    )
    return dict(
        history=HISTORY,
        observer=ds.digest(__file__),
        reader=ds.digest(candles.__file__),
        clock=ds.digest(timing.__file__),
        **meta["freeze"],
    )


def loaded(bundle, prices):
    return model.forecast(bundle, *online(prices))


def wait_until(clock, when, pause=time.sleep):
    # Use the last offset only for sleeping. Decisions and outcome reads require fresh verification.
    while clock.now() < when:
        pause(min(120.0, max(0.05, (when - clock.now()) / 1000)))


def check_slot(clock, stamp):
    now = verified(clock)
    ds.check(stamp <= now < stamp + M - 5000, "forecast window has closed")
    return now


def write_array(path, matrix):
    with path.open("xb") as f:
        np.save(f, matrix, allow_pickle=False)
    return ds.digest(path)


def forecast(out, clock, stamp, bundle, read, event):
    now = check_slot(clock, stamp)
    panel = read(d.ASSETS, stamp, WARMUP, now_ms=now)
    pred = loaded(bundle, panel)
    sha = write_array(out / f"{stamp}-input.npy", panel)
    issued = check_slot(clock, stamp)
    record = {
        "decision": stamp,
        "entry": stamp + M,
        "exit": stamp + PERIOD + M,
        "asof": issued,
        "clock": clock.snapshot(),
        "input_sha256": sha,
        "forecasts": {name: {k: a.tolist() for k, a in row.items()} for name, row in pred.items()},
    }
    digest = ds.save(out / f"{stamp}-prediction.json", record)
    finished = check_slot(clock, stamp)
    event(
        "sealed_forecast",
        decision=stamp,
        sha256=digest,
        finished=finished,
        selected={name: int(row["flag"].sum()) for name, row in pred.items()},
    )
    return digest, finished


def settle(out, clock, stamp, token, bundle, read, event):
    file = out / f"{stamp}-prediction.json"
    digest, finished = token
    ds.check(file.is_file() and ds.digest(file) == digest, "different forecast")
    doc = d.load_json(file)
    end = stamp + PERIOD + M
    ds.check(
        doc["decision"] == stamp
        and doc["entry"] == stamp + M
        and doc["exit"] == end
        and stamp <= doc["asof"] <= finished < stamp + M - 5000
        and doc["clock"]["verified"],
        "late or wrong forecast",
    )
    hist = out / f"{stamp}-input.npy"
    ds.check(ds.digest(hist) == doc["input_sha256"], "input digest mismatch")
    frozen = loaded(bundle, np.load(hist, allow_pickle=False))
    for name in model.ARMS:
        for key, expected in frozen[name].items():
            ds.check(np.array_equal(expected, doc["forecasts"][name][key]), "forecast changed")
    now = verified(clock)
    ds.check(end <= now <= end + 7 * M, "unavailable exit")
    path = read(d.ASSETS, end, 241, now_ms=now)
    ds.check(end <= verified(clock) <= end + 7 * M, "late settlement")
    truth = (path[-1] / path[0] - 1) * 1e4
    adverse = path[1:].min(axis=0) <= path[0] * 0.995
    batch = metrics.paired(frozen, truth, adverse, np.array([stamp]), path[None, ...])
    path_digest = write_array(out / f"{stamp}-path.npy", path)
    outcome = ds.save(
        out / f"{stamp}-outcome.json",
        {
            "prediction": digest,
            "path_sha256": path_digest,
            "recorded": verified(clock),
            "end": end,
            "decision": stamp,
            "gross_bp": truth.tolist(),
            "adverse": adverse.tolist(),
            "results": metrics.summarise(*batch),
            "marks": list(metrics.audit_rows(batch[1])),
        },
    )
    event("scored", decision=stamp, sha256=outcome)
    return batch


def event_writer(handle):
    def event(stage, **info):
        handle.write(ds.encode(dict(stage=stage, os_ms=ds.ms(), **info)) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())

    return event


def refresh(clock, event):
    if clock.refresh() and clock.snapshot()["verified"]:
        event("time_verified", public=clock.snapshot())
        return True
    event("time_rejected")
    return False


def retry_read(assets, end_ms, count, *, now_ms, clock, deadline, event, read, pause):
    """Retries only for public transport breaks, never malformed data or a venue rejection."""
    for attempt in range(3):
        ds.check(verified(clock) < deadline, "read budget exceeded")
        try:
            return read(assets, end_ms, count, now_ms=now_ms)
        except candles.PublicRefused:
            raise
        except RuntimeError as exc:
            if (
                str(exc)
                not in (
                    "public candle request failed",
                    "public candle request timed out",
                    "public candle response ended early",
                )
                or attempt == 2
            ):
                raise
            event("public_interrupted", end=end_ms, attempt=attempt + 1)
            pause(1 + attempt)


def observe(out, clock, grid, bundle, event, read=candles.read_panel, pause=time.sleep):
    ds.check(
        len(grid) == N and all(s % PERIOD == 0 for s in grid) and np.all(np.diff(grid) == PERIOD),
        "invalid fixed horizon",
    )
    forecasts, completed, missing = {}, [], {}
    halted = False
    for i in range(N + 1):
        slot = grid[0] + i * PERIOD
        wait_until(clock, slot - 90_000, pause)
        ok = False
        if clock.now() < slot + 7 * M:
            ok = refresh(clock, event)
            if not ok and getattr(clock, "interrupted", False) and clock.now() < slot - 15_000:
                pause(3)
                ok = refresh(clock, event)
        if i < N:
            try:
                ds.check(ok, "no quorum")
                wait_until(clock, slot + 2500, pause)

                def input_read(*a, slot=slot, **kw):
                    return retry_read(
                        *a, **kw, clock=clock, deadline=slot + M - 5000, event=event, read=read, pause=pause
                    )

                forecasts[slot] = forecast(out, clock, slot, bundle, input_read, event)
            except candles.PublicRefused as error:
                event("venue_refused", status=error.status)
                halted = True
                break
            except (ValueError, RuntimeError, TimeoutError) as error:
                missing[slot] = "no_prediction"
                event("no_prediction", decision=slot, kind=type(error).__name__)
        # Forecast the next interval before the preceding +241min label becomes available.
        prior = slot - PERIOD
        if prior in forecasts:
            try:
                if not ok and getattr(clock, "interrupted", False):
                    wait_until(clock, slot + M, pause)
                    ok = refresh(clock, event)
                ds.check(ok, "no settlement clock")
                wait_until(clock, slot + M + 3000, pause)

                def output_read(*a, slot=slot, **kw):
                    return retry_read(
                        *a, **kw, clock=clock, deadline=slot + 8 * M, event=event, read=read, pause=pause
                    )

                completed.append(settle(out, clock, prior, forecasts[prior], bundle, output_read, event))
            except candles.PublicRefused as error:
                event("venue_refused", status=error.status)
                halted = True
                break
            except (ValueError, RuntimeError, TimeoutError) as error:
                missing[prior] = "no_outcome"
                event("no_outcome", decision=prior, kind=type(error).__name__)
    done = [int(v["stamp"][0]) for v, _ in completed]
    for ts in grid:
        if ts not in done:
            missing.setdefault(ts, "stopped")
    return {
        "status": "refused" if halted else "complete" if len(done) == N else "incomplete",
        "issued": len(forecasts),
        "closed": len(done),
        "observed": done,
        "gaps": missing,
        "total_expected": N,
        "scored_cases": len(done) * len(d.ASSETS),
        "results": metrics.summarise(*metrics.pool(completed)) if completed else None,
        "execution": "none",
        "profit_verified": False,
    }


def main():
    provenance = checked_history()
    bundle = model.load()
    clock = PublicClock()
    init = clock.refresh()
    if not init and clock.interrupted:
        time.sleep(3)
        init = clock.refresh()
    ds.check(init, "cannot launch with invalid clock")
    stamp = (verified(clock) - 5000) // M * M
    test = retry_read(
        d.ASSETS,
        stamp,
        WARMUP,
        now_ms=verified(clock),
        clock=clock,
        deadline=clock.now() + 55000,
        event=lambda name, **info: print(name, info, flush=True),
        read=candles.read_panel,
        pause=time.sleep,
    )
    loaded(bundle, test)
    started = verified(clock)
    grid = slots(started)
    out = Path(OUTPUT)
    out.mkdir(exist_ok=False)
    with (out / "events.jsonl").open("xb") as journal:
        event = event_writer(journal)
        plan = {
            "pid": os.getpid(),
            "grid": grid,
            "expected_exit": grid[-1] + PERIOD + M,
            "start": started,
            "clock": clock.snapshot(),
            "assets": list(d.ASSETS),
            "freeze": provenance,
            "preflight": {"end": stamp, "bars": int(test.size)},
            "exchange_execution": False,
        }
        event("ready", plan=ds.save(out / "run.json", plan))
        try:
            result = observe(out, clock, grid, bundle, event)
            ds.check(checked_history() == provenance, "source drift")
            result.update(freeze=provenance, finished=ds.ms(), grid=grid)
            event("finished", result=ds.save(out / "result.json", result), status=result["status"])
            return 0 if result["status"] == "complete" else 2
        except Exception as exc:
            event("stopped", kind=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
