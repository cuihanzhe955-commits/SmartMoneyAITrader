"""Read the full sealed holdout once. Export an auditable time grid and cost ledger."""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from scripts import spot_amplitude_data as data
from scripts import spot_amplitude_eval as analysis
from scripts import spot_amplitude_train as model
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_horizon_data as hd

ARCHIVES = "56ca71d74bbdd6ea6d6119b74d2ef51aa4f1d835c4a0b2962dc8402b9ae0431d"
MODEL_SHA = "aeb18395a728ea178cc054a46693018f1acc3043b7526b23acf9f382ace89feb"
SCORES = data.ROOT / "history-confirmed"


def commitment():
    p = data.protocol()
    ds.check(
        ds.digest(data.ROOT / "archives.json") == ARCHIVES
        and ds.digest(model.DEST / "model.json") == MODEL_SHA,
        "different archives or model",
    )
    return {
        "protocol": data.LOCK,
        "reference": p["old"],
        "model": MODEL_SHA,
        "archive": ARCHIVES,
        "scoring": ds.digest(__file__),
        "accounting": ds.digest(analysis.__file__),
        "training": ds.digest(model.__file__),
        "data": ds.digest(data.__file__),
    }


def month(m, bundle, assets):
    bars = data.reserve_prices(m, ARCHIVES)
    inputs = hd.panel(bars, assets, False)
    estimates = model.forecast(bundle, inputs["x"], inputs["scale"])
    t = np.arange(959, len(bars) - 241, 240)
    ds.check(np.array_equal(inputs["minute"], np.repeat(t, len(assets))), "wrong holdout schedule")
    first = int(datetime.fromisoformat(m + "-01").replace(tzinfo=UTC).timestamp()) * 1000
    stamps = first + (t + 1) * analysis.MINUTE
    paths = np.stack([bars[k + 1 : k + 242] for k in t])
    return analysis.paired(estimates, inputs["target"], inputs["drop"], stamps, paths), int(bars.size)


def run(folder):
    seal = commitment()
    bundle = model.load()
    p = data.protocol()
    folder.mkdir(exist_ok=False)
    ds.save(folder / "before.json", {"start": ds.ms(), "freeze": seal})
    batches, monthly, count = [], {}, 0
    for m in p["reserve"]:
        batch, n = month(m, bundle, p["assets"])
        count += n
        batches.append(batch)
        monthly[m] = analysis.summarise(*batch)
        print(m, n, "bars", len(batch[0]["target"]), "cases", flush=True)
    vectors, entries = analysis.pool(batches)
    pooled = analysis.summarise(vectors, entries)
    verdict = analysis.verdict(monthly, pooled)
    with (folder / "vectors.npz").open("xb") as f:
        np.savez_compressed(f, **vectors)
    with (folder / "cashflows.jsonl").open("xb") as f:
        for record in analysis.audit_rows(entries):
            f.write(ds.encode(record) + b"\n")
    ds.check(seal == commitment(), "changed while scoring")
    result = {
        "freeze": seal,
        "assets": list(data.ASSETS),
        "original_minutes": count,
        "monthly": monthly,
        "total": pooled,
        "ledger": ds.digest(folder / "cashflows.jsonl"),
        "vectors": ds.digest(folder / "vectors.npz"),
        "gate": verdict,
        "sealed_at": ds.ms(),
        "source": "Binance historical spot one-minute closes",
        "ticket_cash": 25,
        "capital": 400,
        "executable": False,
    }
    print(ds.save(folder / "result.json", result), "pass", verdict["research_pass"], flush=True)


if __name__ == "__main__":
    ds.check(sys.argv[1:] in ([], ["--repeat"]), "invalid options")
    run(data.ROOT / "confirmed-repeat" if sys.argv[1:] else SCORES)
