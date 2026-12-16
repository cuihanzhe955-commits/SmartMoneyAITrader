"""Rebuild role decisions from sealed predictions. No inference, download or publication."""

import json
import subprocess
import sys
from pathlib import Path

from scripts import spot_train_scratch as scratch


def verify():
    import numpy as np

    from scripts import spot_model_store as st
    from scripts import spot_tail_data as d
    from scripts import spot_tail_roles as rr
    from scripts import spot_tail_roles_eval as ev

    check = st.require
    out = rr.ROOT
    f = d.read(out / "result.json")
    q = rr.plan()
    files = rr.inventory(q)
    evidence = f["evidence"]
    check(
        f["reconciled"] is True
        and f["execution"] == "none"
        and evidence["protocol"] == rr.LOCK
        and evidence["decision"] == rr.seal(),
        "unverified source or protocol",
    )
    bound = {
        "source": Path(ev.__file__),
        "archives": out / "archives.json",
        "tickets": out / "tickets.jsonl",
        "forecasts": out / "forecasts.npz",
        "neighbors": out / "neighbors.npz",
    }
    for name, path in bound.items():
        check(evidence[name] == st.digest(path), "digest mismatch: " + name)
    with np.load(bound["forecasts"], allow_pickle=False) as data:
        v = {k: data[k] for k in data}
    with np.load(bound["neighbors"], allow_pickle=False) as nn:
        t, frequency, rad, idx = (
            nn[k] for k in ("time", "frequency", "radius", "neighbor")
        )
    lib, info = ev.memory.ready()
    check(
        idx.shape == (len(t), 64) and np.all((idx >= 0) & (idx < len(lib["t"]))),
        "neighbor indices",
    )
    check(np.all(lib["t"][idx] + 241 * 60000 < t[:, None]), "future evidence")
    check(
        np.all(np.diff(np.sort(lib["t"][idx] // 86400000, axis=1), axis=1) > 0),
        "repeated reference day",
    )
    check(
        np.array_equal(frequency, (lib["adverse"][idx] >= 300 - 1e-9).mean(1)),
        "wrong votes",
    )
    check(np.array_equal(t, v["timestamp"][v["eligible"]]), "unaligned times")
    matrix = [np.zeros(len(v["timestamp"]), dtype=bool) for _ in range(3)]
    lookup = dict(
        zip(
            np.flatnonzero(v["eligible"]), zip(frequency, rad, strict=True), strict=True
        )
    )
    for j in range(0, len(v["old_flag"]), 8):
        allowed = [k for k in range(j, j + 8) if v["old_flag"][k]]
        if not allowed:
            continue
        cand = max(allowed, key=lambda k: v["old_net"][k])
        if v["old_net"][cand] > 0:
            matrix[0][cand] = True
        costs = {
            k: v["old_net"][k] - 12.5 * v["tail_loss"][k] - 0.05 * v["tail_excess"][k]
            for k in allowed
            if v["tail_extreme"][k] < 0.25
        }
        if not costs:
            continue
        k = max(costs, key=costs.get)
        if costs[k] <= 0:
            continue
        matrix[1][k] = True
        fr, dist = lookup[k]
        if dist <= info["radius"] and 0.75 * v["tail_extreme"][k] + 0.25 * fr < 0.25:
            matrix[2][k] = True
    for m, name in zip(matrix, ("old_one", "roles", "roles_memory"), strict=True):
        check(np.array_equal(m, v[name + "_flag"]), "different decision: " + name)
    ledger, impact = ev.rebuild(q, files, v, f["total"])
    check(
        st.encode(ledger) == st.encode(f["books"])
        and st.encode(impact) == st.encode(f["changes"]),
        "ledger drift",
    )
    tickets = [json.loads(line) for line in bound["tickets"].read_bytes().splitlines()]
    audit = ev.parent.audit.verify_tickets(f, v, tickets, q)
    check(st.encode(audit) == st.encode(f["audit"]), "receipt totals differ")
    reproduced = {
        "input_sha256": st.digest(out / "result.json"),
        "archive_count": len(files),
        "individual_target_rows": len(t),
        "decision_times": len(t) // 6,
        "distinct_preceding_days": idx.shape[1],
        "ticket_rows": len(tickets),
        "selector_exact": True,
        "reconciled": True,
        "mode": "offline without inference or order endpoints",
    }
    check(reproduced == d.read(out / "rechecked.json"), "receipt mismatch")
    print(reproduced)


def main():
    with scratch.scratch() as folder:
        command = (
            "import sys; from scripts.spot_train_scratch import _worker, _offline; "
            "_worker(False); sys.addaudithook(_offline); "
            "from scripts.spot_tail_roles_verify import verify; verify()"
        )
        worker = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", command],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=scratch.environment(folder),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        print(worker.stdout.decode("utf8", errors="replace").strip(), flush=True)
        worker.check_returncode()


if __name__ == "__main__":
    main()
