"""One frozen offline check of old entry selection with the unchanged tail guard.

Only fetch() makes requests (an exact public archive and checksum allow-list).
The selection functions never accept forward returns or realized price paths.
"""

from pathlib import Path

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_model_store as store
from scripts import spot_tail_data as data
from scripts import spot_tail_model as model

ROOT = data.ROOT / "roles"
LOCK = "9dc95ff8edd9a451776507a7930ba620037cd738b5a55bbfea3ee692c929cb77"
check = store.require


def choose(old_flag, old_net, tail_loss, tail_extreme, tail_excess):
    """All values pre-trade. Net is after fees/slippage but before the two tail charges."""
    flags = np.asarray(old_flag)
    arrays = [np.asarray(v) for v in (old_net, tail_loss, tail_extreme, tail_excess)]
    if (
        flags.ndim != 2
        or not flags.size
        or flags.dtype != bool
        or any(
            x.shape != flags.shape
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            for x in arrays
        )
    ):
        raise ValueError("invalid decision matrix")
    net, loss, extreme, excess = (x.astype(np.float64, copy=False) for x in arrays)
    if ((loss < 0) | (loss > 1) | (extreme < 0) | (extreme > 1) | (excess < 0)).any():
        raise ValueError("invalid downside inputs")

    def best(score, eligible):
        ranked = np.where(eligible, score, -np.inf)
        row, column = np.arange(len(score)), ranked.argmax(axis=1)
        out = np.zeros_like(flags)
        out[row, column] = ranked[row, column] > 0
        return out

    costed = net - 12.5 * loss - 0.05 * excess
    return best(net, flags), best(costed, flags & (extreme < 0.25)), costed


def plan():
    f = store.safe_path(ROOT / "protocol.json")
    check(store.digest(f) == LOCK, "roles protocol drift")
    a, p = data.read(f), data.plan()
    check(
        a["protocol"] == data.LOCK
        and a["model"] == data.model_id()
        and a["assets"] == p["assets"]
        and not (set(p["holdout"]) & set(a["holdout"]))
        and all(
            store.digest(store.safe_path(Path(f))) == digest
            for f, digest in a["parents"].items()
        ),
        "parent or windows differ",
    )
    return {
        **p,
        "holdout": a["holdout"],
        "context_warmup": a["warmup"],
        "arms": a["arms"],
    }


def sources(p):
    arch = data.arch
    context = Path("artifacts/dec14-amplitude-v2/public")
    files = {}
    for m in p["context_warmup"] + p["holdout"]:
        for s in p["assets"] if m in p["holdout"] else arch.fa.RATES:
            u = arch.ds.archive.archive_url(s, m)
            parent = context if s in arch.fa.RATES else ROOT / "public"
            files[u] = parent / u.rsplit("/", 1)[-1]
        if m in p["holdout"]:
            for s in arch.fa.RATES:
                u = arch.fa.funding(s, m)
                files[u] = ROOT / "public" / u.rsplit("/", 1)[-1]
    check(
        len(files) == len(set(files.values())) == 22
        and sum(f.parent == context for f in files.values()) == 6,
        "unexpected archive count",
    )
    return files


def seal():
    return {
        "protocol": LOCK,
        "model": data.model_id(),
        "selection": store.digest(Path(__file__)),
        "gate": store.digest(Path(model.__file__)),
        "memory": store.digest(Path(memory.__file__)),
    }


def inventory(p):
    expected = sources(p)
    sign = seal()
    arch = data.read(store.safe_path(ROOT / "archives.json"))
    check(
        arch["sealed"] == sign == data.read(store.safe_path(ROOT / "before.json"))
        and [r["url"] for r in arch["files"]] == list(expected),
        "unsealed archive or decision change",
    )
    files = {}
    for row in arch["files"]:
        u = row["url"]
        f = store.safe_path(expected[u])
        data.arch._verify(f, row, u)
        files[u] = f, row
    return files


def fetch():
    p = plan()
    files = sources(p)
    signature = seal()
    marker = ROOT / "before.json"
    if not marker.exists():
        check(not (ROOT / "public").exists(), "unexpected preexisting target inputs")
        store.publish_file(marker, data=store.encode(signature))
    check(
        data.read(store.safe_path(marker)) == signature,
        "protocol or implementation drift",
    )
    if not (ROOT / "archives.json").exists():
        api = data.arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
        api.allow = {
            u + suffix
            for u, path in files.items()
            if path.parent == ROOT / "public"
            for suffix in ("", ".CHECKSUM")
        }
        rows = []
        try:
            for u, path in files.items():
                data.arch.ds.yield_for_desk()
                rows.append(
                    data.arch._entry(
                        store.safe_path(path), u, api if u in api.allow else None
                    )
                )
                print(len(rows), path.name, rows[-1]["bytes"], flush=True)
        finally:
            api.close()
        store.publish_file(
            ROOT / "archives.json",
            data=store.encode({"sealed": signature, "files": rows}),
        )
    print("verified archives", len(inventory(p)))


def decisions(
    old_flag,
    old_pred,
    old_net,
    loss,
    extreme,
    excess,
    eligible,
    rates,
    distance,
    radius,
):
    """The 8-column production guard must independently give exactly the same selection."""
    a, b, margin = choose(
        *(x.reshape(-1, 8) for x in (old_flag, old_net, loss, extreme, excess))
    )
    rated = model.select(old_pred, loss, extreme, excess, old_flag)
    check(
        np.array_equal(b.ravel(), rated) and not (old_flag & ~eligible).any(),
        "guard or original eligibility mismatch",
    )
    mixed, unusual, keep = memory.decision(
        extreme[eligible], rates, distance, radius, rated[eligible]
    )
    shadow = np.zeros_like(rated)
    shadow[eligible] = keep
    check(not (shadow & ~rated).any(), "memory created a trade")
    extra = {"role_adjusted_bp": margin.ravel()}
    for key, row in (
        ("mixed", mixed),
        ("unfamiliar", unusual),
        ("rate", rates),
        ("radius", distance),
    ):
        feature = np.zeros_like(rated, dtype=row.dtype)
        feature[eligible] = row
        extra["role_" + key] = feature
    return {"old_one": a.ravel(), "roles": rated, "roles_memory": shadow}, extra
