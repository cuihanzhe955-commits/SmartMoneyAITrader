"""Public-only health check and independent forward runs for the frozen amplitude control.

No account session, signed endpoint, late marks, or write access to the prior observation.
A preflight checks the current input pipeline, never registering a forecast for scoring.
"""

import argparse
import os
import time

from scripts import spot_amplitude_forward as obs
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_model_store as store


class PublicClock(obs.PublicClock):
    """Keep original quorum thresholds. Retry isolated transport failures within a small budget."""

    def __init__(self, event, pause=time.sleep, monotonic=time.monotonic):
        super().__init__()
        self.event = event
        self.pause = pause
        self.elapsed = monotonic
        self.grid = ()
        self.recent = []

    def room(self):
        now = self.now()
        for slot in self.grid:
            if slot - 90_000 <= now < slot + 8 * obs.M:
                if now < slot + obs.M:
                    return (slot + obs.M - 5_000 - now) / 1_000
                return (slot + 8 * obs.M - now) / 1_000
        return None if not self.grid else 0.0

    def refresh(self, probe=None):
        # A time source may already retry a connection inside _sample. Share a rolling cap
        # with the original observer's before-slot retry, never multiply full quorum batches.
        start = self.elapsed()
        for attempt, delay in enumerate((0, 3, 12), 1):
            self.recent = [ts for ts in self.recent if self.elapsed() - ts < 60]
            if len(self.recent) >= 3:
                with self.lock:
                    self.valid = False
                self.event("quorum_budget_exhausted")
                return False
            if delay:
                left = self.room()
                if self.elapsed() - start + delay > 38 or (left is not None and left < delay + 18):
                    return False
                self.pause(delay)
                left = self.room()
                if self.elapsed() - start > 38 or (left is not None and left < 18):
                    return False
            self.recent.append(self.elapsed())
            if super().refresh(probe):
                self.event("public_verified", attempt=attempt)
                return True
            self.event("public_interrupted" if self.interrupted else "quorum_refused", attempt=attempt)
            if not self.interrupted:
                return False
        return False


def preflight(clock, bundle, event):
    store.require(clock.refresh(), "public clock unavailable")
    stamp = (obs.verified(clock) - 5000) // obs.M * obs.M
    end = clock.now() + 55_000
    panel = obs.retry_read(
        obs.d.ASSETS,
        stamp,
        obs.WARMUP,
        now_ms=obs.verified(clock),
        clock=clock,
        deadline=end,
        event=event,
        read=obs.candles.read_panel,
        pause=time.sleep,
    )
    obs.loaded(bundle, panel)
    store.require(
        obs.verified(clock) < end and panel.shape == (obs.WARMUP, len(obs.d.ASSETS)),
        "late or incomplete preflight",
    )
    return {
        "end": stamp,
        "assets": panel.shape[1],
        "minutes": panel.shape[0],
        "clock": clock.snapshot(),
        "scored": False,
        "exchange_execution": False,
    }


def run(observe=False):
    provenance = obs.checked_history()
    audit = []

    def record(stage, **info):
        audit.append({"stage": stage, **info})

    clock = PublicClock(record)
    bundle = obs.model.load()
    receipt = preflight(clock, bundle, record)
    receipt.update(probe_events=audit, source=store.digest(__file__), frozen=provenance)
    parent = store.safe_path(cfg.ROOT / "observation")
    print(
        "public",
        receipt["assets"],
        receipt["minutes"],
        receipt["clock"]["verified"],
        "scored",
        False,
        flush=True,
    )
    if not observe:
        store.publish_file(parent / f"preflight-{obs.verified(clock)}.json", data=store.encode(receipt))
        return 0
    start = obs.verified(clock)
    grid = obs.slots(start)
    folder = store.safe_path(parent / f"control-{grid[0]}")
    folder.mkdir(exist_ok=False)
    with (folder / "events.jsonl").open("xb") as handle:
        event = obs.event_writer(handle)
        clock.event = event
        clock.grid = (*grid, grid[-1] + obs.PERIOD)
        plan = {
            "start": start,
            "grid": grid,
            "expected_exit": grid[-1] + obs.PERIOD + obs.M,
            "pid": os.getpid(),
            "assets": list(obs.d.ASSETS),
            "exchange_execution": False,
            "preflight": receipt,
            "freeze": provenance,
        }
        event("ready", plan=obs.ds.save(folder / "run.json", plan))
        try:
            result = obs.observe(folder, clock, grid, bundle, event)
            store.require(
                obs.checked_history() == provenance and store.digest(__file__) == receipt["source"],
                "source drift",
            )
            result.update(freeze=provenance, finished=obs.ds.ms(), grid=grid)
            event("finished", result=obs.ds.save(folder / "result.json", result), status=result["status"])
            return 0 if result["status"] == "complete" else 2
        except Exception as error:
            event("stopped", kind=type(error).__name__)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅检查公开时钟和行情。显式 --observe 才创建独立观察。")
    parser.add_argument("--observe", action="store_true")
    raise SystemExit(run(parser.parse_args().observe))
