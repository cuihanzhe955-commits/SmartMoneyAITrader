"""Receipt format for future local shadow studies. Not linked into the running Demo service.

An event timestamp says nothing about the instant a committed row first became visible.
The caller stores the returned head in its already sealed forecast and publishes that
forecast only afterwards. A failed write aborts the caller's study, never the original
mentor. This is reproducibility evidence, not authentication of a machine's clock.
"""

from __future__ import annotations

from copy import copy
from hashlib import sha256
import json
import math
import re

from scripts import spot_shadow_data as ds, spot_shadow_watch as watch

VERSION = "shadow-availability/1"


def _clone(before):
    staged = copy(before)
    staged.loss = before.loss.copy()
    staged.past = before.past.copy()
    return staged


def _context(mentor, read, previous):
    ds.check(type(read) is int and read > 0, "invalid read time")
    ds.check(
        isinstance(previous, str) and re.fullmatch("[0-9a-f]{64}", previous),
        "missing study anchor",
    )
    history = [
        [k, s, r["source_time"], r["sealed_at"], r["tcn"], r["raw"]]
        for (k, s), r in sorted(mentor.past.items())
        if k >= mentor.next_slot and k * ds.MINUTE + mentor.cfg["finalize_ms"] < read
    ]
    fingerprint = ds.encode(
        [mentor.cfg, mentor.next_slot, mentor.used, mentor.loss.tolist(), history]
    )
    return dict(version=VERSION, read=read, starting=sha256(fingerprint).hexdigest())


def _index(mentor, slot, limit, rows):
    accepted = {}
    for symbol, y, at in rows:
        if (slot, symbol) not in mentor.past:
            continue
        ds.check(
            type(symbol) is str
            and symbol not in accepted
            and type(y) in (int, float)
            and math.isfinite(y)
            and type(at) is int
            and 0 < at < limit,
            "invalid eligible label",
        )
        accepted[symbol] = (symbol, y, at)
    return accepted


def _digest(slot, row):
    return sha256(ds.encode([slot, *row])).hexdigest()


def _body(identity, groups, updates, staged):
    return dict(
        **identity, groups=groups, updates=updates, weights=watch.mix(staged.loss)
    )


def record(before, read, fetch, stream, previous, *, clock=ds.ms):
    """Read each mature group once. Adopt the returned mentor only after fsync succeeds."""
    identity = _context(before, read, previous)
    staged = _clone(before)
    groups = []
    last = read

    def collect(slot, limit):
        nonlocal last
        start = clock()
        matches = _index(staged, slot, limit, fetch(slot, limit))
        finish = clock()
        ds.check(
            type(start) is type(finish) is int and last <= start <= finish,
            "reader clock reversal",
        )
        last = finish
        labels = [[s, _digest(slot, matches[s])] for s in sorted(matches)]
        groups.append(
            dict(slot=slot, cutoff=limit, started=start, returned=finish, labels=labels)
        )
        return matches.values()

    updates = staged.settle(read, collect)
    ds.check(len(groups) == len(updates) > 0, "no due groups")
    event = _body(identity, groups, updates, staged)
    head = watch.seal(stream, previous, event)
    return staged, head


def replay(before, line, previous, expected_head, published_at, fetch):
    """Replay only writer-visible members committed in a receipt anchored by its later forecast."""
    ds.check(
        type(line) is bytes
        and line.endswith(b"\n")
        and len(line) <= 1_000_000
        and sha256(line[:-1]).hexdigest() == expected_head,
        "missing or changed receipt",
    )
    packet = json.loads(line)
    ds.check(
        packet["previous"] == previous and ds.encode(packet) == line[:-1], "wrong chain"
    )
    body = packet["record"]
    read = body["read"]
    identity = _context(before, read, previous)
    staged = _clone(before)
    groups = body["groups"]
    ds.check(
        type(published_at) is int and type(groups) is list and groups,
        "unpublished receipt",
    )
    used = []
    last = read

    def select(slot, limit):
        nonlocal last
        ds.check(len(used) < len(groups), "missing receipt group")
        group = groups[len(used)]
        start, finish = group["started"], group["returned"]
        ds.check(
            type(start) is type(finish) is int
            and last <= start <= finish <= published_at
            and group["slot"] == slot
            and group["cutoff"] == limit,
            "receipt time or slot mismatch",
        )
        last = finish
        current = _index(staged, slot, limit, fetch(slot, limit))
        selected = []
        for symbol, stamp in group["labels"]:
            ds.check(
                symbol in current and _digest(slot, current[symbol]) == stamp,
                "label missing or changed",
            )
            selected.append(current[symbol])
        labels = [[x[0], _digest(slot, x)] for x in sorted(selected)]
        used.append(
            dict(slot=slot, cutoff=limit, started=start, returned=finish, labels=labels)
        )
        return selected

    updates = staged.settle(read, select)
    ds.check(
        ds.encode(_body(identity, used, updates, staged)) == ds.encode(body),
        "update receipt mismatch",
    )
    return staged
