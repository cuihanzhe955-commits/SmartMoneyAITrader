"""Fixed development inventory and post-seal public archive access. No account interfaces."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_archives as arch
from scripts import spot_calibrated_inputs as prev
from scripts import spot_calibrated_train as parent
from scripts import spot_edge_data as market
from scripts import spot_model_store as store
from scripts import spot_patch_features as pf
from scripts import spot_tail_model as tail

ROOT = Path("artifacts/dec15-tail-v1")
OUT = ROOT / "models"
LOCK = "0b080b7a8730b48dc25ab5ae5211ba425ced2f8fe97215667949bcf650b40afc"
check = store.require
read = arch.fa.read
PREVIOUS = "f9c92b0f980e177f3e70cb0e0be2707f5fc3f5258c2449094c59cff5600d733f"
PANEL = [f"2026-{i:02d}" for i in range(4, 10)]


def ranges():
    fit = [
        f"{y}-{m:02d}"
        for y in range(2020, 2025)
        for m in range(1, 13)
        if "2020-10" <= f"{y}-{m:02d}" <= "2024-04"
    ]
    return {
        "fit": fit,
        "select": [f"2025-{m:02d}" for m in range(1, 4)],
        "calibrate": [f"2025-{m:02d}" for m in range(4, 10)],
        "holdout": PANEL.copy(),
    }


def local_file(symbol, m):
    rows = (
        ("2021-12", "regime-v1"),
        ("2023-03", "consensus-v1"),
        ("2024-04", "netprofit-v1"),
        ("2025-03", "shadow-tcn-v1/tail"),
        ("2025-06", "shadow-tcn-v1/tail/equal"),
        ("2025-09", "shadow-tcn-v1/tail/timing"),
    )
    group = next(d for limit, d in rows if m <= limit)
    return Path("artifacts", "dec14-" + group, "public", f"{symbol}-1m-{m}.zip")


def validate(p):
    a = prev.plan()
    check(
        all(
            p[k] == a[k]
            for k in ("assets", "targets", "train_assets", "costs", "permissions")
        ),
        "unapproved trading scope",
    )
    check(
        all(p[k] == v for k, v in ranges().items())
        and p["context_warmup"] == ["2026-03"],
        "window drift",
    )
    check(
        not set(p["train_assets"]).intersection(p["targets"])
        and not any(p["permissions"].values()),
        "scope mismatch",
    )
    check(p["parent_model"] == PREVIOUS == arch._model_digest(), "parent replaced")
    check(
        p["seeds"] == [26101, 26107, 26113]
        and p["epochs"] == 10
        and p["batch"] == 512
        and p["lr"] == 0.00045
        and p["save_every"] == 40,
        "optimizer drift",
    )
    check(
        set(p["history"])
        == {
            local_file(s, m).as_posix()
            for m in p["fit"] + p["select"] + p["calibrate"]
            for s in p["train_assets"]
        },
        "invalid development inventory",
    )
    check(
        store.digest(store.safe_path(ROOT / "incident.json")) == p["incident"],
        "incident drift",
    )


def plan():
    path = store.safe_path(ROOT / "protocol.json")
    check(store.digest(path) == LOCK, "protocol mismatch")
    p = read(path)
    validate(p)
    paired = store.safe_path(ROOT / "paired.json")
    check(
        store.digest(paired)
        == "5ed858fb8739f9552b4370229e22a84002d6e0069a243cef76c5ed90516a0489",
        "paired comparator drift",
    )
    supplement = read(paired)
    check(
        supplement["lock"] == LOCK and supplement["control"] not in p["arms"],
        "incorrect control",
    )
    p["arms"].append(supplement["control"])
    return p


def development(p, symbol, m):
    name = local_file(symbol, m)
    check(
        name.as_posix() in p["history"] and symbol in p["train_assets"],
        "undeclared development input",
    )
    f = store.safe_path(name)
    check(
        store.digest(f)
        == p["history"][name.as_posix()]
        == arch.ds.archive.checksum(arch._sidecar(f).read_bytes(), name.name),
        "development checksum",
    )
    if m >= "2025-01":
        return arch._spot(arch._load(f, False), m)
    with zipfile.ZipFile(f) as z:
        items = z.infolist()
        check(
            len(items) == 1
            and items[0].filename == name.stem + ".csv"
            and items[0].file_size <= 18_000_000,
            "unexpected public ZIP",
        )
        with z.open(items[0]) as stream:
            raw = np.loadtxt(stream, delimiter=",", comments=None)
    return market.candle(raw, m)


def causal(bars, tape, idx, norm):
    raw = pf.patches(bars, tape, idx)
    x, s = tail.inputs(raw, norm)
    for i in {0, len(idx) // 2, len(idx) - 1}:
        stop = idx[i] + 1
        cut = pf.patches(bars[:stop], tape[:stop], idx[i : i + 1])
        a, b = tail.inputs(cut, norm)
        rows = slice(i * 8, i * 8 + 8)
        check(
            np.array_equal(a, x[rows]) and np.array_equal(b, s[rows]),
            "future feature leakage",
        )
    return x, s


def matrix(p):
    validate(p)
    norm = parent.validated()["data"]["norm"]
    batches, counts = {}, {}
    for phase in ("fit", "select", "calibrate"):
        parts = []
        for m in p[phase]:
            arch.ds.yield_for_desk()
            rows = [development(p, symbol, m) for symbol in p["train_assets"]]
            bars, tape = (np.stack(r, axis=1) for r in zip(*rows, strict=True))
            _, idx = pf.grids(bars, tape)
            grid = np.arange(1679, len(bars) - 241, 240)
            check(len(idx) and np.isin(idx, grid).all(), "incorrect calendar")
            x, s = causal(bars, tape, idx, norm)
            y, drop = pf.label(bars, idx)
            draw = tail.adverse(bars, idx)
            check(
                np.all(np.abs(draw - 50)[(draw >= 50) != drop] < 1e-7), "dip mismatch"
            )
            keep = (
                np.ones(len(x), bool)
                if phase == "fit"
                else ~np.isin(np.arange(len(x)) % 8, [2, 4])
            )
            stamps = (arch.rd.start(m) + (idx + 1) * 60_000).repeat(8)
            check(
                stamps.max() + 241 * 60000 <= arch.rd.start(m) + len(bars) * 60000,
                "late label",
            )
            parts.append(tuple(v[keep] for v in (x, s, y, draw, drop, stamps)))
            counts[m] = {
                "grid": len(grid),
                "valid": len(idx),
                "rows": int(keep.sum()),
                "extreme": int((draw[keep] >= tail.EXTREME - 1e-9).sum()),
            }
            print("data", phase, m, counts[m], flush=True)
        batches[phase] = tuple(np.concatenate(r) for r in zip(*parts, strict=True))
    train, val, cal = batches.values()
    check(
        train[-1].max() + 241 * 60000 < val[-1].min()
        and val[-1].max() + 241 * 60000 < cal[-1].min()
        and cal[-1].max() + 241 * 60000 < arch.rd.start(p["holdout"][0]),
        "time leakage",
    )
    digests = {
        phase: [
            hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for v in arrays
        ]
        for phase, arrays in batches.items()
    }
    info = {
        "norm": norm,
        "months": counts,
        "rows": {k: len(a[0]) for k, a in batches.items()},
        "sha256": digests,
    }
    return batches, info


def model_id():
    seal = read(store.safe_path(ROOT / "sealed.json"))
    digest = store.digest(store.safe_path(OUT / "model.json"))
    check(seal["protocol"] == LOCK and seal["model"] == digest, "unsealed predictor")
    return digest


def archive_paths(p):
    base = Path("artifacts/dec14-amplitude-v2/public")
    warm = arch.CONTEXT / "gpu2/four_hour/public"
    years = p["holdout"]
    sources = {}
    for m in p["context_warmup"] + years:
        for s in p["assets"] if m in years else arch.fa.RATES:
            u = arch.ds.archive.archive_url(s, m)
            parent_dir = (
                (base if m in years else warm)
                if s in arch.fa.RATES
                else ROOT / "public"
            )
            sources[u] = parent_dir / u.rsplit("/", 1)[-1]
        if m in years:
            for s in arch.fa.RATES:
                u = arch.fa.funding(s, m)
                sources[u] = ROOT / "public" / u.rsplit("/", 1)[-1]
    check(len(sources) == 62 and len(set(sources.values())) == 62, "holdout inventory")
    return sources


def inventory(p):
    digest = model_id()
    rows = read(store.safe_path(ROOT / "archives.json"))
    files = archive_paths(p)
    check(
        rows["model"] == digest
        and rows["protocol"] == LOCK
        and [r["url"] for r in rows["files"]] == list(files),
        "unexpected test input",
    )
    out = {}
    for r in rows["files"]:
        u = r["url"]
        f = store.safe_path(files[u])
        arch._verify(f, r, u)
        out[u] = f, r
    return out


def fetch():
    p = plan()
    digest = model_id()
    if (ROOT / "archives.json").exists():
        inventory(p)
        return
    files = archive_paths(p)
    api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = {
        u + suffix
        for u, f in files.items()
        if f.parent == ROOT / "public"
        for suffix in ("", ".CHECKSUM")
    }
    rows = []
    try:
        for u, f in files.items():
            arch.ds.yield_for_desk()
            src = api if u in api.allow else None
            rows.append(arch._entry(store.safe_path(f), u, src))
            print("holdout archive", len(rows), f.name, rows[-1]["bytes"], flush=True)
    finally:
        api.close()
    store.publish_file(
        ROOT / "archives.json",
        data=store.encode({"protocol": LOCK, "model": digest, "files": rows}),
    )
    inventory(p)
