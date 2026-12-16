"""Read-only statistics on the frozen replay. No entry changes or post-test fitting."""

from datetime import UTC, datetime

import numpy as np

from scripts import spot_calibrated_inputs as cfg
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr


def iso_week(stamp):
    dt = datetime.fromtimestamp(int(stamp) / 1000, UTC)
    return dt.isocalendar()[:2]


def by_week(stamps, values, seed=15122026, repeat=3000):
    """Cluster calendar weeks; do not treat multiple symbols at one time as independent."""
    store.require(
        stamps.ndim == 1 and len(stamps) == len(values) > 0 and np.isfinite(values).all(),
        "invalid week panel",
    )
    groups = {}
    for stamp, value in zip(stamps, values, strict=True):
        groups.setdefault(iso_week(stamp), []).append(value)
    counts = np.array([len(x) for x in groups.values()])
    sums = np.array([sum(x) for x in groups.values()])
    index = np.random.default_rng(seed).integers(0, len(sums), size=(repeat, len(sums)))
    means = sums[index].sum(1) / counts[index].sum(1)
    return {
        "n": len(values),
        "weeks": len(groups),
        "mean": float(np.mean(values)),
        "interval_95": np.percentile(means, [2.5, 97.5]).tolist() if len(groups) >= 5 else None,
        "positive_weeks": int((sums > 0).sum()),
    }


def top(v, role):
    pred = v[role + "_pred"]
    eligible = v["eligible"]
    key = tr.after_cost(pred, tr.SLIP) - 12.5 * v[role + "_loss"]
    which = np.where(eligible, key, -np.inf).reshape(-1, 8).argmax(1)
    idx = np.arange(len(which)) * 8 + which
    store.require(eligible[idx].all(), "no eligible top symbol")
    return idx


def summarize(v):
    truth = v["truth"]
    stamps = v["timestamp"]
    eligible = v["eligible"]
    keep = v["old_flag"]
    store.require(
        len(stamps) % 8 == 0
        and np.all(eligible.reshape(-1, 8).sum(1) == 6)
        and np.all(np.diff(stamps[::8]) > 0)
        and (stamps.reshape(-1, 8) == stamps[::8, None]).all()
        and (keep <= eligible).all(),
        "bad group layout",
    )
    benchmark = truth[eligible].reshape(-1, 6).mean(1)
    result = {}
    for role in ("old", "ssl", "raw15", "cal15"):
        idx = top(v, role)
        pred = v[role + "_pred"]
        err = pred - truth
        signal = v[role + "_flag"]
        highest = truth[idx]
        res = {
            "signed_bias_common": by_week(stamps[keep], err[keep]) if keep.any() else None,
            "absolute_error_minus_zero": by_week(stamps[eligible], (np.abs(err) - np.abs(truth))[eligible]),
            "top_minus_basket": by_week(stamps[idx], highest - benchmark),
            "top_gross": by_week(stamps[idx], highest),
            "mean_true_if_forecast_positive": float(truth[(pred > 0) & eligible].mean())
            if ((pred > 0) & eligible).any()
            else None,
            "risk_brier_minus_old": by_week(
                stamps[eligible],
                ((v[role + "_loss"] - v["drop"]) ** 2 - (v["old_loss"] - v["drop"]) ** 2)[eligible],
            ),
            "old_signal_overlap": int((signal & keep).sum()),
            "prediction_bp_quantiles": np.percentile(pred[eligible], [1, 50, 90, 99, 100]).tolist(),
            "max_margin_bp": float(
                np.max((tr.after_cost(pred, tr.SLIP) - 12.5 * v[role + "_loss"])[eligible])
            ),
            "direction_accuracy_on_nonflat_probability": float(
                (
                    (v[role + "_up"][eligible & (truth != 0)] > 0.5) == (truth[eligible & (truth != 0)] > 0)
                ).mean()
            )
            if np.any(eligible & (truth != 0))
            else None,
        }
        result[role] = res
    result["pooled_bias_change"] = (
        by_week(stamps[keep], (np.abs(v["cal15_pred"] - truth) - np.abs(v["old_pred"] - truth))[keep])
        if keep.any()
        else None
    )
    result["paired_abs_change_all"] = by_week(
        stamps[eligible], (np.abs(v["cal15_pred"] - truth) - np.abs(v["old_pred"] - truth))[eligible]
    )
    result["paired_abs_calibration_only"] = by_week(
        stamps[eligible], (np.abs(v["cal15_pred"] - truth) - np.abs(v["raw15_pred"] - truth))[eligible]
    )
    result["realized_net_positive_share"] = float((tr.after_cost(truth[eligible], tr.SLIP) > 0).mean())
    return result


def run():
    cfg.plan()
    folder = cfg.ROOT / "holdout"
    source = cfg.old.fa.read(folder / "result.json")
    store.require(
        source["input"]["protocol"] == cfg.LOCK
        and source["forecasts"] == store.digest(store.safe_path(folder / "forecasts.npz")),
        "wrong input",
    )
    with np.load(folder / "forecasts.npz", allow_pickle=False) as f:
        report = summarize(dict(f))
    doc = {
        "result": store.digest(folder / "result.json"),
        "analysis": store.digest(__file__),
        "note": "Descriptive only. ISO UTC weekly cluster resampling (3000, seed=15122026). No calibration, trading or cutoff changes.",
        "base_break_even_bp": tr.BREAK_EVEN,
        "stats": report,
    }
    store.publish_file(cfg.ROOT / "reports/attribution.json", data=store.encode(doc))
    return doc


if __name__ == "__main__":
    run()
