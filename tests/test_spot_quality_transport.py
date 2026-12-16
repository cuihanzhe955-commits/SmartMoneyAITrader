"""Offline checks for the Quality panel and its launcher transport boundary."""

import http.client
import ssl
from pathlib import Path

import pytest

from scripts import spot_quality_archives as monthly
from scripts import spot_quality_run as launcher
from scripts import spot_tide_archives as tide

MONTHS = ("2025-10", "2025-11", "2025-12") + tuple(
    f"2026-{month:02d}" for month in range(1, 12)
)
ASSETS = (
    "APTUSDT",
    "CAKEUSDT",
    "BTCUSDT",
    "JUPUSDT",
    "ETHUSDT",
    "PYTHUSDT",
    "SEIUSDT",
    "TIAUSDT",
)
TARGETS = ("APTUSDT", "CAKEUSDT", "JUPUSDT", "PYTHUSDT", "SEIUSDT", "TIAUSDT")
COHORT = {"months": MONTHS, "assets": ASSETS, "targets": TARGETS}


def test_frozen_cohort_uses_official_urls_and_reuses_only_context_paths():
    expected_context = tide.sources(
        {"months": MONTHS, "assets": tide.ASSETS, "targets": tide.TARGETS}
    )
    expected = {}
    for month in MONTHS:
        for asset in ASSETS:
            filename = f"{asset}-1m-{month}.zip"
            url = f"https://data.binance.vision/data/spot/monthly/klines/{asset}/1m/{filename}"
            if asset in ("BTCUSDT", "ETHUSDT"):
                expected[url] = expected_context[url]
            else:
                expected[url] = Path("artifacts/dec16-quality-v1/public") / filename

    paths = monthly.sources(COHORT)
    assert monthly.MONTHS == MONTHS
    assert monthly.ASSETS == ASSETS
    assert monthly.TARGETS == TARGETS
    assert list(paths) == list(expected)
    assert paths == expected
    assert len(paths) == len(set(paths.values())) == 112
    assert len(set(paths) - set(expected_context)) == 84
    assert len(set(paths.values()) - set(expected_context.values())) == 84


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("months", MONTHS[::-1]),
        ("months", MONTHS[:-1] + ("2026-12",)),
        ("assets", ASSETS[::-1]),
        ("assets", ("AXSUSDT",) + ASSETS[1:]),
        ("targets", TARGETS[::-1]),
        ("targets", TARGETS[:-1] + ("BTCUSDT",)),
    ],
)
def test_reordered_or_substituted_cohort_is_rejected(field, changed):
    with pytest.raises(ValueError, match="archive cohort differs"):
        monthly.sources({**COHORT, field: changed})


@pytest.mark.parametrize(
    ("name", "module", "action", "offline"),
    [
        ("train", "fit", "run()", True),
        ("monthly-history", "run", "fetch()", False),
        ("monthly-verification", "report", "save()", True),
    ],
)
def test_only_history_command_omits_offline_hook(name, module, action, offline):
    code = launcher.command(name, module, action)
    hook = "sys.addaudithook(_offline);"
    import_and_call = (
        f"from scripts import spot_quality_{module} as study;study.{action}"
    )
    assert code.count(hook) == int(offline)
    assert code.endswith(hook + import_and_call if offline else import_and_call)


@pytest.mark.parametrize(
    ("name", "module", "action"),
    [
        ("undeclared-history", "run", "fetch()"),
        ("monthly-history", "report", "save()"),
        ("monthly-verification", "run", "fetch()"),
        ("train", "fit", "run(); study.run()"),
    ],
)
def test_undeclared_command_is_denied(name, module, action):
    with pytest.raises(ValueError, match="undeclared research task"):
        launcher.command(name, module, action)


@pytest.mark.parametrize(
    ("cause", "retry"),
    [
        (ssl.SSLEOFError("TLS connection closed"), True),
        (TimeoutError("read timed out"), True),
        (http.client.IncompleteRead(b"partial", 9), True),
        (ssl.SSLCertVerificationError("untrusted certificate"), False),
        (ValueError("unexpected archive schema"), False),
        (ValueError("archive checksum mismatch"), False),
    ],
)
def test_chained_archive_failures_distinguish_interruption_from_integrity(cause, retry):
    try:
        raise ValueError(
            f"spread archive unavailable at fixed source: {cause}"
        ) from cause
    except ValueError as error:
        assert launcher.interrupted(error) is retry
