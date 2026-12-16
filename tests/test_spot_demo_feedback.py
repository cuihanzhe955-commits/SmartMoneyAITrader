import unittest

from scripts.spot_demo_feedback import (
    ENTRY_LAG,
    GRACE,
    HORIZON,
    INTERVAL,
    MIN_FEE,
    NOTIONAL,
    QUOTE_AGE,
    RIDGE,
    SLIPPAGE,
    SYMBOLS,
    Study,
)

START = 100 * INTERVAL
FIRST, SECOND, THIRD = sorted(SYMBOLS)[:3]


def quote(ts, *, bid=99.9, ask=100.0, bid_qty=10.0, ask_qty=10.0):
    return {
        "ts": ts,
        "bid": bid,
        "ask": ask,
        "bid_qty": bid_qty,
        "ask_qty": ask_qty,
        "quote_volume": 2_000_000,
    }


def forecast(time, *, event=None, predicted=0.01):
    return {
        "time": time,
        "slot": time // INTERVAL,
        "event": time if event is None else event,
        "trained": 8,
        "predicted": predicted,
    }


def frame(requested, *, seen=None, fee=MIN_FEE, books=None, forecasts=None):
    return {
        "requested": requested,
        "seen": requested if seen is None else seen,
        "fee": fee,
        "books": {} if books is None else books,
        "forecasts": {} if forecasts is None else forecasts,
    }


def enter(study, time=START, *, book=None, seen=None):
    return study.step(
        frame(
            time,
            seen=seen,
            books={FIRST: quote(time) if book is None else book},
            forecasts={FIRST: forecast(time)},
        )
    )


class SpotDemoFeedbackTests(unittest.TestCase):
    def test_scores_mid_return_and_costed_bid_ask_return_separately(self):
        study = Study()
        entry = quote(START, ask_qty=NOTIONAL / 100.0)
        due = START + HORIZON
        exit_book = quote(due, bid=99.95, ask=100.15, bid_qty=NOTIONAL / 100.0)
        (proposal,) = enter(study, book=entry)
        self.assertTrue(proposal["liquid"])
        self.assertEqual(proposal["raw"], 0.01)
        self.assertEqual(proposal["calibrated"], 0)

        study.step(frame(due, books={FIRST: exit_book}))

        (outcome,) = study.outcomes
        actual = (99.95 + 100.15) / (99.9 + 100.0) - 1
        units = NOTIONAL / (100.0 * (1 + SLIPPAGE) * (1 + MIN_FEE))
        net = units * 99.95 * (1 - SLIPPAGE) * (1 - MIN_FEE) / NOTIONAL - 1
        stress_units = NOTIONAL / (100.0 * (1 + 2 * SLIPPAGE) * (1 + MIN_FEE))
        stress = stress_units * 99.95 * (1 - 2 * SLIPPAGE) * (1 - MIN_FEE) / NOTIONAL - 1
        break_even_bid = NOTIONAL / (units * (1 - SLIPPAGE) * (1 - MIN_FEE))
        self.assertAlmostEqual(proposal["hurdle"], break_even_bid / 99.9 - 1)
        self.assertAlmostEqual(outcome["actual"], actual)
        self.assertAlmostEqual(outcome["net"], net)
        self.assertAlmostEqual(outcome["stress"], stress)
        self.assertGreater(outcome["actual"], 0)
        self.assertLess(outcome["net"], 0)
        self.assertLess(outcome["stress"], outcome["net"])
        self.assertEqual(outcome["exit_ts"], due)
        self.assertEqual(study.counts["scored"], 1)
        self.assertEqual(study.counts["updates"], 1)
        self.assertEqual(study.pending, {})

    def test_partial_entry_or_exit_depth_keeps_price_label_only(self):
        for ask_qty, bid_qty, entry_liquid in ((0.249, 10.0, False), (10.0, 0.249, True)):
            with self.subTest(ask_qty=ask_qty, bid_qty=bid_qty):
                study = Study()
                due = START + HORIZON
                (proposal,) = enter(study, book=quote(START, ask_qty=ask_qty))
                study.step(frame(due, books={FIRST: quote(due, bid=100.4, ask=100.5, bid_qty=bid_qty)}))

                (outcome,) = study.outcomes
                self.assertIs(proposal["liquid"], entry_liquid)
                self.assertGreater(outcome["actual"], 0)
                self.assertIsNone(outcome["net"])
                self.assertIsNone(outcome["stress"])
                self.assertTrue(outcome["train"])
                self.assertEqual(study.counts["scored"], 1)

    def test_stale_or_pre_prediction_entry_waits_for_eligible_tick(self):
        for book_ts in (START - QUOTE_AGE - 1, START - 1, START + 1):
            with self.subTest(book_ts=book_ts):
                study = Study()
                self.assertEqual(enter(study, book=quote(book_ts)), [])
                self.assertEqual(study.pending, {})
                self.assertEqual(study.counts["waiting_entry_ticks"], 1)
                (accepted,) = study.step(
                    frame(START + 1, books={FIRST: quote(START)}, forecasts={FIRST: forecast(START)})
                )
                self.assertEqual(accepted["quote"]["ts"], accepted["source_time"])
                self.assertEqual(study.counts["started"], 1)

    def test_inclusive_capture_forecast_and_quote_age_boundaries(self):
        study = Study()
        seen = START + ENTRY_LAG
        requested = seen - QUOTE_AGE
        (proposal,) = study.step(
            frame(
                requested,
                seen=seen,
                books={FIRST: quote(requested)},
                forecasts={FIRST: forecast(START, event=START - QUOTE_AGE, predicted=0.02)},
            )
        )
        self.assertEqual(proposal["seen"], seen)
        self.assertEqual(proposal["quote"]["ts"], requested)
        self.assertEqual(proposal["source_event"], START - QUOTE_AGE)

    def test_waits_for_due_request_and_tick_then_allows_grace_boundary(self):
        study = Study()
        entry_seen = START + 1
        enter(study, seen=entry_seen)
        due = entry_seen + HORIZON

        study.step(frame(due - 1, seen=due, books={FIRST: quote(due)}))
        study.step(frame(due + 1, books={FIRST: quote(due - 1)}))
        self.assertEqual(study.outcomes, [])
        self.assertEqual(len(study.pending), 1)

        study.step(frame(due + GRACE, books={FIRST: quote(due + GRACE)}))
        (outcome,) = study.outcomes
        self.assertEqual(outcome["at"], due + GRACE)
        self.assertEqual(study.counts["missed"], 0)

    def test_missing_exit_expires_without_a_label_even_if_late_quote_arrives(self):
        study = Study()
        enter(study)
        deadline = START + HORIZON + GRACE
        study.step(frame(deadline))
        self.assertEqual(len(study.pending), 1)

        after_deadline = deadline + 1
        study.step(frame(after_deadline, books={FIRST: quote(after_deadline)}))
        self.assertEqual(study.pending, {})
        self.assertEqual(study.outcomes, [])
        self.assertEqual(study.counts["missed"], 1)
        self.assertEqual(study.counts["updates"], 0)

    def test_duplicate_forecast_and_repeated_exit_tick_produce_no_duplicate_rows(self):
        study = Study()
        first_start = START + INTERVAL - 2
        second_start = first_start + 2
        enter(study, first_start)
        self.assertEqual(
            study.step(
                frame(
                    first_start + 1,
                    books={FIRST: quote(first_start + 1)},
                    forecasts={FIRST: forecast(first_start)},
                )
            ),
            [],
        )
        enter(study, second_start)
        # Both slots are due while the shared quote is still fresh.
        self.assertEqual(study.counts["started"], 2)
        self.assertEqual(len(study.pending), 2)
        shared_tick = second_start + HORIZON
        study.step(frame(shared_tick, books={FIRST: quote(shared_tick)}))
        study.step(frame(shared_tick + 1, books={FIRST: quote(shared_tick)}))
        self.assertEqual(len(study.outcomes), 1)
        self.assertEqual(len(study.pending), 1)
        study.step(frame(shared_tick + 2, books={FIRST: quote(shared_tick + 2)}))
        self.assertEqual([row["exit_ts"] for row in study.outcomes], [shared_tick, shared_tick + 2])

    def test_fee_mismatch_consumes_candidate_without_scoring_or_training(self):
        study = Study()
        enter(study)
        due = START + HORIZON
        study.step(frame(due, fee=MIN_FEE + 0.001, books={FIRST: quote(due)}))

        study.step(frame(due + 1, books={FIRST: quote(due + 1)}))
        self.assertEqual(study.counts["fee_changed"], 1)
        self.assertEqual(study.counts["updates"], 0)
        self.assertEqual(study.pending, {})
        self.assertEqual(study.outcomes, [])
        self.assertEqual(study.scale, 0)

    def test_overlapping_horizons_score_but_do_not_train_twice(self):
        study = Study()
        enter(study)
        enter(study, START + INTERVAL)
        first_due = START + HORIZON
        study.step(frame(first_due, books={FIRST: quote(first_due, bid=100.4, ask=100.5)}))
        first_scale = study.scale
        self.assertGreater(first_scale, 0)

        enter(study, first_due + 1)
        second_due = START + INTERVAL + HORIZON
        study.step(frame(second_due, books={FIRST: quote(second_due, bid=99.0, ask=99.1)}))
        self.assertEqual(study.scale, first_scale)

        third_due = first_due + 1 + HORIZON
        study.step(frame(third_due, books={FIRST: quote(third_due, bid=100.1, ask=100.2)}))
        self.assertEqual([row["train"] for row in study.outcomes], [True, False, True])
        self.assertEqual(study.counts["updates"], 2)
        self.assertEqual(study.counts["scored"], 3)

    def test_same_frame_label_cannot_calibrate_either_concurrent_prediction(self):
        def seeded():
            study = Study()
            enter(study)
            return study

        study = seeded()
        control = seeded()
        due = START + HORIZON
        time = due + 1
        # A label with positive amplitude arrives in the same response as the
        # two proposals in the study, and one response earlier in the control.
        control.step(frame(due, books={FIRST: quote(due, bid=100.4, ask=100.5)}))
        both = {
            SECOND: forecast(time),
            THIRD: forecast(time, predicted=-0.01),
        }
        both_books = {SECOND: quote(time), THIRD: quote(time)}
        scored_book = quote(time, bid=100.4, ask=100.5)
        concurrent = study.step(frame(time, books={FIRST: scored_book, **both_books}, forecasts=both))
        earlier = control.step(frame(time, books=both_books, forecasts=both))

        actual = (100.4 + 100.5) / (99.9 + 100.0) - 1
        expected_gain = 0.01 * actual / (RIDGE + 0.01**2)
        self.assertAlmostEqual(study.scale, expected_gain)
        self.assertGreater(expected_gain, 0)
        self.assertEqual(study.counts["updates"], 1)
        self.assertEqual([row["symbol"] for row in concurrent], [SECOND, THIRD])
        for current, prior in zip(concurrent, earlier):
            self.assertEqual((current["gain"], current["calibrated"], current["trained"]), (0, 0, 0))
            self.assertAlmostEqual(prior["gain"], expected_gain)
            self.assertAlmostEqual(prior["calibrated"], prior["raw"] * expected_gain)
            self.assertEqual(prior["trained"], 1)

    def test_bad_forecasts_do_not_create_pending_rows(self):
        invalid = (
            forecast(START + 1),
            forecast(START, event=START - QUOTE_AGE - 1),
            forecast(START, predicted=0.02001),
            forecast(START, predicted=float("nan")),
            forecast(START, predicted=True),
            dict(forecast(START), slot=1),
            dict(forecast(START), trained=0),
        )
        for source in invalid:
            with self.subTest(source=source):
                study = Study()
                self.assertEqual(
                    study.step(frame(START, books={FIRST: quote(START)}, forecasts={FIRST: source})),
                    [],
                )
                self.assertEqual(study.counts["bad_source"], 1)
                self.assertEqual(study.pending, {})

    def test_bad_capture_or_reversed_time_raises_without_mutating_study(self):
        study = Study()
        enter(study)
        invalid = (
            frame(START - 1),
            frame(START),
            frame(START + 1, seen=START),
            frame(START + 1, seen=START + QUOTE_AGE + 2),
            frame(START + 1, fee=MIN_FEE / 2),
            frame(START + 1, fee=0.1),
            frame(START + 1, fee=float("inf")),
            frame(START + 1, fee=True),
        )
        for capture in invalid:
            with self.subTest(capture=capture):
                with self.assertRaisesRegex(ValueError, "invalid capture time or fee"):
                    study.step(capture)
                self.assertEqual(study.stamp, START)
                self.assertEqual(study.start, START)
                self.assertEqual(study.counts["started"], 1)
                self.assertEqual(len(study.pending), 1)
                self.assertEqual(study.outcomes, [])


if __name__ == "__main__":
    unittest.main()
