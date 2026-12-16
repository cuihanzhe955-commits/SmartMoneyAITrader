"""Causal context only: later confirmation must not migrate to the original rumor."""

import numpy as np
import pytest

from scripts.spot_shadow_events import EvidenceClock, first_full_minute, reaction

RULES = dict(min_peers=8, breadth_fraction=0.7, breadth_bp=12.0, jump_bp=35.0, mad_multiple=5.0)


def test_first_seen_and_confirmation_delay_do_not_backdate():
    r = EvidenceClock(90, 120, 170)
    assert r.state_at(100) == "unseen"
    assert r.state_at(120) == "unverified"
    assert r.state_at(169) == "unverified"
    assert r.state_at(170) == "source_confirmed"
    assert EvidenceClock(90, None, 110).state_at(200) == "unseen"
    assert EvidenceClock(None, 105, None).state_at(320) == "unverified"
    with pytest.raises(ValueError):
        EvidenceClock(True, 101, 125).state_at(204)


def test_release_at_intraminute_second_does_not_reuse_partial_bar():
    assert first_full_minute("2024-11-20T16:21:20-05:00").isoformat() == "2024-11-20T21:22:00+00:00"
    assert first_full_minute("2024-06-12T14:00:00-04:00").isoformat() == "2024-06-12T18:00:00+00:00"
    with pytest.raises(ValueError):
        first_full_minute("2024-12-18T14:00:00")


def test_shocked_panel_uses_a_lagged_breadth_and_actual_closes():
    panel = {s: np.ones(90) * 100 for s in ["BTCUSDT"] + [str(i) for i in range(7)]}
    for sym in list(panel)[:6]:
        panel[sym][20:] = 99
    r = reaction(panel, 20, RULES)
    assert r["first_broad_selloff"] == 2
    assert r["max_falling"] == r["jump_symbols"] == 6
    assert r["assets"]["BTCUSDT"]["first_jump"] == 1
    assert r["btc_5bp"] == pytest.approx(-100.0)
    panel["BTCUSDT"][25:] = 150
    assert reaction(panel, 20, RULES)["btc_5bp"] == r["btc_5bp"]


def test_single_coin_move_does_not_establish_a_global_event():
    panel = {s: np.ones(90) * 100 for s in ["BTCUSDT"] + [str(i) for i in range(7)]}
    panel["BTCUSDT"][20:] = 98
    r = reaction(panel, 20, RULES)
    assert r["first_broad_selloff"] is None and r["jump_symbols"] == 1
    panel["BTCUSDT"][22] = np.nan
    with pytest.raises(ValueError, match="corrupt series"):
        reaction(panel, 20, RULES)
    with pytest.raises(ValueError, match="window incomplete"):
        reaction(panel, 8, RULES)
