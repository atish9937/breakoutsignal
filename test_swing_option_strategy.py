import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import swing_option_backtest as backtest
import swing_option_strategy as strategy


IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


class SwingOptionStrategyTests(unittest.TestCase):
    def make_daily(self):
        index = pd.date_range("2026-01-01", periods=70, freq="B", tz=IST)
        close = [100 + value * 0.5 for value in range(70)]
        close[-3:] = [150, 154, 160]
        high = [value + 1 for value in close]
        low = [value - 1 for value in close]
        low[-2] = 150.5
        high[-2] = 155
        volume = [100.0] * 70
        volume[-1] = 200
        return pd.DataFrame(
            {"open": close, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )

    def test_generates_daily_pullback_and_breakout_candidates_with_confirmations(self):
        daily = self.make_daily()
        nifty = daily.copy()
        nifty["close"] = [100 + value for value in range(len(nifty))]

        def fake_ema(values, span):
            level = 155 if span == 20 else 140
            output = pd.Series(level, index=values.index, dtype=float)
            if span == 20:
                output.iloc[-6:] = [154, 154.2, 154.4, 154.6, 154.8, 155]
            return output

        with patch.object(strategy.core, "ema", side_effect=fake_ema), \
                patch.object(strategy.core, "atr", return_value=5.0), \
                patch.object(strategy.core, "rsi", return_value=60.0):
            candidates = strategy.evaluate_setups(
                "TEST", daily, nifty, daily.index[-1].date()
            )

        self.assertEqual(
            {candidate["setup"] for candidate in candidates},
            {"Daily pullback and reversal", "Daily range breakout"},
        )
        self.assertTrue(all(candidate["side"] == "CE" for candidate in candidates))
        self.assertTrue(all(candidate["holding"]["weekend_carry"] is False
                            for candidate in candidates))

    def test_option_contract_choice_prioritizes_spread_after_hard_liquidity_gates(self):
        chain = {
            "oc": {
                "100": {"ce": {"last_price": 12, "top_bid_price": 11.95,
                               "top_ask_price": 12.05, "oi": 2000, "volume": 100,
                               "greeks": {"delta": 0.6}}},
                "105": {"ce": {"last_price": 10, "top_bid_price": 9.9,
                               "top_ask_price": 10.1, "oi": 1500, "volume": 80,
                               "greeks": {"delta": 0.5}}},
            }
        }
        master = pd.DataFrame()
        with patch.object(strategy.core, "lot_and_id", return_value=(10, 123)):
            options = strategy._option_candidates(
                chain, "CE", 105, "TEST", "2026-02-26", master
            )
        self.assertEqual([option["selection"] for option in options], ["ATM", "slightly_ITM"])
        self.assertTrue(all(option["passes"] for option in options))
        selected = min(options, key=lambda item: item["spread_pct"])
        self.assertEqual(selected["selection"], "slightly_ITM")

    def test_daily_report_saves_ranked_candidate_and_selects_tighter_live_spread(self):
        candidate = {
            "symbol": "TEST",
            "side": "CE",
            "setup": "Daily pullback and reversal",
            "score": 7,
            "underlying": {"close": 100},
        }
        daily = self.make_daily()
        dh = type("DhanStub", (), {
            "daily": lambda self, *args, **kwargs: daily,
            "expiries": lambda self, sid: ["2026-10-27", "2026-11-05"],
            "option_chain": lambda self, sid, expiry: {"oc": {}},
        })()
        option_candidates = [
            {"selection": "ATM", "spread_pct": 3.0, "passes": True,
             "open_interest": 100, "volume": 100, "ask": 11},
            {"selection": "slightly_ITM", "spread_pct": 1.0, "passes": True,
             "open_interest": 80, "volume": 90, "ask": 12},
        ]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                strategy, "evaluate_setups", return_value=[candidate]
            ), patch.object(
                strategy, "_option_candidates", return_value=option_candidates
            ):
                report = strategy.scan_daily_candidates(
                    dh, pd.DataFrame(), {"TEST": 123},
                    dt.date(2026, 10, 22), Path(directory),
                )
            saved = Path(report["output_path"])
            self.assertTrue(saved.exists())
            self.assertEqual(report["candidates"][0]["expiry"], "2026-11-05")
            self.assertEqual(
                report["candidates"][0]["selected_option"]["selection"],
                "slightly_ITM",
            )

    def test_expiry_helper_rejects_expiry_too_close_for_multi_session_hold(self):
        as_of = dt.date(2026, 10, 22)
        self.assertEqual(
            strategy._expiry_at_least(
                ["2026-10-27", "2026-11-05", "invalid"], as_of
            ),
            "2026-11-05",
        )

    def test_option_premium_exit_prioritizes_stop_on_ambiguous_candle(self):
        timestamps = pd.date_range("2026-01-05 09:15", periods=2, freq="5min", tz=IST)
        signal_day = dt.date(2026, 1, 2)
        underlying = pd.DataFrame(
            [[100, 101, 99, 101, 100], [101, 102, 100, 101, 100]],
            index=timestamps,
            columns=["open", "high", "low", "close", "volume"],
        )
        options = {
            "CALL_ATM": pd.DataFrame(
                [[10, 11, 9, 10, 100, 1000, 20, 100, 100],
                 [10, 17, 6, 11, 100, 1000, 20, 100, 100]],
                index=timestamps,
                columns=["open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"],
            )
        }
        candidate = {
            "symbol": "TEST",
            "side": "CE",
            "setup": "Daily pullback and reversal",
            "signal_date": signal_day.isoformat(),
            "underlying": {"entry_trigger": 100, "stop": 95, "close": 99},
        }
        contract = {"option_type": "CALL", "strike": 100}
        contract["selection"] = "ATM"

        trade = backtest._execute_candidate(
            candidate, underlying, options, contract, "option_premium", 0, 0
        )

        self.assertEqual(trade["exit_reason"], "premium_stop")
        self.assertEqual(trade["exit_time"], timestamps[1].isoformat())
        self.assertLess(trade["return_pct"], 0)

    def test_underlying_exit_uses_stop_when_stop_and_target_share_a_bar(self):
        timestamps = pd.date_range("2026-01-05 09:15", periods=3, freq="5min", tz=IST)
        underlying = pd.DataFrame(
            [[100, 101, 99, 101, 100], [101, 120, 90, 105, 100],
             [105, 106, 104, 105, 100]],
            index=timestamps,
            columns=["open", "high", "low", "close", "volume"],
        )
        options = {
            "CALL_ATM": pd.DataFrame(
                [[10, 11, 9, 10, 100, 1000, 20, 100, 100],
                 [10, 20, 5, 8, 100, 1000, 20, 100, 100],
                 [11, 12, 10, 11, 100, 1000, 20, 100, 100]],
                index=timestamps,
                columns=["open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"],
            )
        }
        candidate = {
            "symbol": "TEST",
            "side": "CE",
            "setup": "Daily range breakout",
            "signal_date": "2026-01-02",
            "underlying": {"entry_trigger": 100, "stop": 95, "close": 99},
        }
        trade = backtest._execute_candidate(
            candidate, underlying, options,
            {"option_type": "CALL", "strike": 100, "selection": "ATM"},
            "underlying_atr", 0, 0,
        )
        self.assertEqual(trade["exit_reason"], "underlying_stop")
        self.assertLess(trade["return_pct"], 0)

    def test_three_session_holding_window_uses_trading_dates_not_calendar_days(self):
        index = pd.DatetimeIndex([
            "2026-01-02 09:15",
            "2026-01-05 09:15",
            "2026-01-06 09:15",
            "2026-01-07 09:15",
            "2026-01-08 09:15",
        ], tz=IST)
        frame = pd.DataFrame(
            [[1, 1, 1, 1, 1]] * len(index),
            index=index,
            columns=["open", "high", "low", "close", "volume"],
        )
        future = backtest._future_bars(
            frame, pd.Timestamp("2026-01-05 09:15", tz=IST)
        )
        self.assertEqual(list(dict.fromkeys(future.index.date)), [
            dt.date(2026, 1, 5), dt.date(2026, 1, 6), dt.date(2026, 1, 7),
        ])

    def test_holding_window_stops_at_friday_close(self):
        index = pd.DatetimeIndex([
            "2026-01-08 09:15",
            "2026-01-09 09:15",
            "2026-01-12 09:15",
            "2026-01-13 09:15",
        ], tz=IST)
        frame = pd.DataFrame(
            [[1, 1, 1, 1, 1]] * len(index),
            index=index,
            columns=["open", "high", "low", "close", "volume"],
        )
        future = backtest._future_bars(
            frame, pd.Timestamp("2026-01-08 09:15", tz=IST)
        )
        self.assertEqual(list(dict.fromkeys(future.index.date)), [
            dt.date(2026, 1, 8), dt.date(2026, 1, 9),
        ])


class SwingPostTriggerOutcomeTests(unittest.TestCase):
    """Commit V: once a swing candidate's trigger is confirmed, monitor_confirmed_outcomes()
    must classify what actually happened to the underlying during the hold window
    (max 3 sessions OR Friday close, whichever is first)."""

    def _confirmed_candidate(self, side="CE", confirmed_at="2026-11-02T10:45:00+05:30"):
        # Monday 2026-11-02; hold-end should be min(Wed 2026-11-04, Fri 2026-11-06) = Wed.
        return {
            "symbol": "TEST",
            "side": side,
            "setup": "Daily pullback and reversal",
            "signal_date": "2026-10-30",
            "score": 5,
            "nifty_bias": "UP" if side == "CE" else "DOWN",
            "underlying": {
                "close": 100.0,
                "entry_trigger": 101.0,
                "stop": 98.0,
                "target_2r": 107.0,
                "risk": 3.0,
                "atr14": 2.0,
            },
            "holding": {"max_trading_sessions": 3, "weekend_carry": False},
            "underlying_security_id": 1234,
            "expiry": "2026-11-27",
            "next_session_status": "trigger_confirmed",
            "confirmed_at": confirmed_at,
            "confirmed_underlying_close": 101.5,
            "refreshed_option": {"strike": 100, "selection": "ATM",
                                  "bid": 5.0, "ask": 5.2, "spread_pct": 3.9},
        }

    def _write_report(self, root: Path, day: str, candidate: dict) -> Path:
        import json as _json
        path = root / f"swing_option_candidates_{day}.json"
        path.write_text(_json.dumps({
            "as_of": day, "candidates": [candidate],
        }), encoding="utf-8")
        return path

    def _fake_dh(self, daily_df=None, intraday_df=None):
        class _Dh:
            def daily_range(self, sid, frm, to):
                return daily_df if daily_df is not None else pd.DataFrame()
            def intraday(self, sid, frm, to, interval=5, **kw):
                return intraday_df if intraday_df is not None else pd.DataFrame()
        return _Dh()

    def test_target_hit_resolves_as_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="CE")
            self._write_report(root, "2026-10-30", cand)
            # Day after confirmation: high reaches 108 (>= target 107), low 100 (> stop 98)
            dates = pd.DatetimeIndex([pd.Timestamp("2026-11-03", tz=IST)])
            daily = pd.DataFrame({"open":[102.0], "high":[108.0], "low":[100.0],
                                   "close":[107.5], "volume":[100.0]}, index=dates)
            resolved = strategy.monitor_confirmed_outcomes(
                self._fake_dh(daily_df=daily),
                None,
                dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST),
                root,
            )
            self.assertEqual(len(resolved), 1)
            outcome = resolved[0]["next_session_outcome"]
            self.assertEqual(outcome["status"], "target_hit")
            self.assertEqual(outcome["pnl_r"], 2.0)

    def test_stop_hit_resolves_as_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="CE")
            self._write_report(root, "2026-10-30", cand)
            # Day after confirmation: low 97 (< stop 98), high 103 (< target 107)
            dates = pd.DatetimeIndex([pd.Timestamp("2026-11-03", tz=IST)])
            daily = pd.DataFrame({"open":[101.0], "high":[103.0], "low":[97.0],
                                   "close":[99.0], "volume":[100.0]}, index=dates)
            resolved = strategy.monitor_confirmed_outcomes(
                self._fake_dh(daily_df=daily), None,
                dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST),
                root,
            )
            outcome = resolved[0]["next_session_outcome"]
            self.assertEqual(outcome["status"], "stop_hit")
            self.assertEqual(outcome["pnl_r"], -1.0)

    def test_forced_exit_at_hold_end(self):
        """Neither target nor stop hit; hold window expires -> forced exit at
        last close with realised R multiple."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="CE")
            self._write_report(root, "2026-10-30", cand)
            # Hold window = Mon 11-02 (confirmed), Tue 11-03, Wed 11-04 (hold_end)
            # All days price drifts between stop and target.
            dates = pd.DatetimeIndex([
                pd.Timestamp("2026-11-02", tz=IST),
                pd.Timestamp("2026-11-03", tz=IST),
                pd.Timestamp("2026-11-04", tz=IST),
            ])
            daily = pd.DataFrame({
                "open":  [101.0, 102.0, 103.0],
                "high":  [102.0, 104.0, 104.5],
                "low":   [100.0, 100.5, 101.0],
                "close": [102.0, 103.5, 104.0],
                "volume":[100.0]*3,
            }, index=dates)
            resolved = strategy.monitor_confirmed_outcomes(
                self._fake_dh(daily_df=daily), None,
                dt.date(2026, 11, 4),
                dt.datetime(2026, 11, 4, 15, 35, tzinfo=IST),
                root,
            )
            outcome = resolved[0]["next_session_outcome"]
            self.assertEqual(outcome["status"], "forced_exit")
            # Close 104 vs entry 101 -> +3 pts on R=3 -> +1.0R
            self.assertEqual(outcome["pnl_r"], 1.0)

    def test_pe_side_mirrors_direction(self):
        """PE candidate: hit when price falls below target_2r."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="PE")
            # PE: entry 101, stop 98 (above for PE must be above entry);
            # need PE-style levels: stop > entry > target. Rebuild manually:
            cand["underlying"] = {"close":100, "entry_trigger":99, "stop":102,
                                   "target_2r":93, "risk":3, "atr14":2}
            self._write_report(root, "2026-10-30", cand)
            dates = pd.DatetimeIndex([pd.Timestamp("2026-11-03", tz=IST)])
            daily = pd.DataFrame({"open":[98.0], "high":[99.0], "low":[92.0],
                                   "close":[93.5], "volume":[100.0]}, index=dates)
            resolved = strategy.monitor_confirmed_outcomes(
                self._fake_dh(daily_df=daily), None,
                dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST),
                root,
            )
            outcome = resolved[0]["next_session_outcome"]
            self.assertEqual(outcome["status"], "target_hit")

    def test_resolver_is_idempotent(self):
        """Running twice on a candidate with next_session_outcome already set
        must not duplicate outcomes or re-call Dhan."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="CE")
            self._write_report(root, "2026-10-30", cand)
            dates = pd.DatetimeIndex([pd.Timestamp("2026-11-03", tz=IST)])
            daily = pd.DataFrame({"open":[102.0], "high":[108.0], "low":[100.0],
                                   "close":[107.5], "volume":[100.0]}, index=dates)
            dh = self._fake_dh(daily_df=daily)
            r1 = strategy.monitor_confirmed_outcomes(
                dh, None, dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST), root,
            )
            r2 = strategy.monitor_confirmed_outcomes(
                dh, None, dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST), root,
            )
            self.assertEqual(len(r1), 1)
            self.assertEqual(len(r2), 0)

    def test_non_confirmed_candidates_are_ignored(self):
        """Resolver must not touch rows with status != 'trigger_confirmed'."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cand = self._confirmed_candidate(side="CE")
            cand["next_session_status"] = "pending"
            self._write_report(root, "2026-10-30", cand)
            dates = pd.DatetimeIndex([pd.Timestamp("2026-11-03", tz=IST)])
            daily = pd.DataFrame({"open":[102.0], "high":[108.0], "low":[100.0],
                                   "close":[107.5], "volume":[100.0]}, index=dates)
            resolved = strategy.monitor_confirmed_outcomes(
                self._fake_dh(daily_df=daily), None,
                dt.date(2026, 11, 3),
                dt.datetime(2026, 11, 3, 15, 35, tzinfo=IST),
                root,
            )
            self.assertEqual(resolved, [])

    def test_hold_end_date_respects_friday_cutoff(self):
        """Confirmed Thursday 2026-11-05: 3 sessions = Thu+Fri+Mon (Mon 2026-11-09).
        But Friday-close cutoff clamps to Fri 2026-11-06."""
        from swing_option_strategy import _hold_end_date
        self.assertEqual(_hold_end_date(dt.date(2026, 11, 5)),
                         dt.date(2026, 11, 6))
        # Confirmed Monday 2026-11-02: 3 sessions = Mon+Tue+Wed (2026-11-04).
        # Friday is 2026-11-06, so 3-session rule is tighter.
        self.assertEqual(_hold_end_date(dt.date(2026, 11, 2)),
                         dt.date(2026, 11, 4))


class SRGateHelperTests(unittest.TestCase):
    """Commit AC: tests for the daily S/R rejection gate helpers."""

    def _bars(self, highs, lows, closes=None):
        n = len(highs)
        closes = closes or [(h + l) / 2 for h, l in zip(highs, lows)]
        return pd.DataFrame(
            {"open": closes, "high": highs, "low": lows,
             "close": closes, "volume": [100.0] * n},
            index=pd.date_range("2026-01-01", periods=n, freq="B", tz=IST),
        )

    def test_fractal_pivot_needs_strict_dominance_both_sides(self):
        bars = self._bars(
            highs=[10, 12, 15, 12, 11, 12, 10],   # pivot at index 2 (15)
            lows =[ 8, 10, 11, 10,  7, 10,  9],   # pivot at index 4 (7)
        )
        pivots = strategy._find_fractal_pivots(bars, order=2)
        self.assertEqual({(15.0, "high"), (7.0, "low")}, set(pivots))

    def test_fractal_pivot_empty_or_too_short(self):
        self.assertEqual(strategy._find_fractal_pivots(None), [])
        self.assertEqual(strategy._find_fractal_pivots(pd.DataFrame()), [])
        tiny = self._bars(highs=[10, 11, 10], lows=[8, 9, 8])
        self.assertEqual(strategy._find_fractal_pivots(tiny, order=3), [])

    def test_cluster_merges_levels_within_atr_tolerance(self):
        raw = [(100.0, "high", 3), (100.5, "high", 2), (110.0, "low", 2)]
        atr = 5.0
        # tolerance = 0.30 * 5 = 1.5; 100 and 100.5 merge, 110 separate.
        zones = strategy._cluster_levels(raw, atr)
        self.assertEqual(len(zones), 2)
        merged = next(z for z in zones if z["touches"] == 2)
        self.assertEqual(merged["kind"], "high")
        self.assertEqual(merged["strength"], 5)

    def test_cluster_empty_or_zero_atr_returns_empty(self):
        self.assertEqual(strategy._cluster_levels([], 5.0), [])
        self.assertEqual(strategy._cluster_levels([(100.0, "high", 3)], 0.0), [])
        self.assertEqual(strategy._cluster_levels([(100.0, "high", 3)], -1.0), [])

    def test_nearest_round_numbers_tiered_steps(self):
        # <500 -> step 50
        self.assertEqual(strategy._nearest_round_numbers(423.0), (450.0, 400.0))
        # 500-5000 -> step 100
        self.assertEqual(strategy._nearest_round_numbers(2026.9), (2100.0, 2000.0))
        # >5000 -> step 250
        self.assertEqual(strategy._nearest_round_numbers(5105.6), (5250.0, 5000.0))

    def test_entry_blocked_when_resistance_within_proximity_for_CE(self):
        zones = [{"center": 110, "low": 108.5, "high": 111.5, "kind": "high",
                  "touches": 3, "strength": 5}]
        # entry=105, atr=10 -> proximity=7.5. Zone low 108.5 is 3.5 away -> blocked.
        blocked, zone = strategy._entry_blocked_by_sr(105.0, "CE", zones, 10.0)
        self.assertTrue(blocked)
        self.assertEqual(zone["center"], 110)

    def test_entry_allowed_when_resistance_further_than_proximity(self):
        zones = [{"center": 150, "low": 148.5, "high": 151.5, "kind": "high",
                  "touches": 3, "strength": 5}]
        # entry=105, atr=10 -> proximity=7.5. Zone 148.5 is 43.5 away -> allowed.
        blocked, _ = strategy._entry_blocked_by_sr(105.0, "CE", zones, 10.0)
        self.assertFalse(blocked)

    def test_weak_zone_does_not_block(self):
        # touches=1 < MIN_TOUCHES=2, so even close-by zone is ignored.
        zones = [{"center": 108, "low": 107, "high": 109, "kind": "high",
                  "touches": 1, "strength": 5}]
        blocked, _ = strategy._entry_blocked_by_sr(105.0, "CE", zones, 10.0)
        self.assertFalse(blocked)

    def test_low_strength_zone_does_not_block(self):
        # strength=2 < MIN_STRENGTH=3.
        zones = [{"center": 108, "low": 107, "high": 109, "kind": "high",
                  "touches": 3, "strength": 2}]
        blocked, _ = strategy._entry_blocked_by_sr(105.0, "CE", zones, 10.0)
        self.assertFalse(blocked)

    def test_PE_side_blocks_support_below_entry(self):
        zones = [{"center": 95, "low": 93.5, "high": 96.5, "kind": "low",
                  "touches": 3, "strength": 5}]
        # entry=100, atr=10 -> proximity=7.5. Zone high 96.5 is 3.5 below -> blocked.
        blocked, zone = strategy._entry_blocked_by_sr(100.0, "PE", zones, 10.0)
        self.assertTrue(blocked)
        self.assertEqual(zone["kind"], "low")

    def test_resistance_below_entry_does_not_block_CE(self):
        # A "resistance" below entry means price already broke through — not relevant.
        zones = [{"center": 100, "low": 98.5, "high": 101.5, "kind": "high",
                  "touches": 3, "strength": 5}]
        blocked, _ = strategy._entry_blocked_by_sr(110.0, "CE", zones, 10.0)
        self.assertFalse(blocked)

    def test_commit_ac_constants(self):
        self.assertEqual(strategy.SR_PIVOT_ORDER, 3)
        self.assertEqual(strategy.SR_CLUSTER_ATR_FRAC, 0.30)
        self.assertEqual(strategy.SR_MIN_TOUCHES, 2)
        self.assertEqual(strategy.SR_MIN_STRENGTH, 3)
        self.assertEqual(strategy.SR_PROXIMITY_ATR_FRAC, 0.75)

    def test_build_sr_map_combines_all_pools(self):
        # 6-bar frame, small enough that fractal pool is empty (order=3 needs 7 bars).
        daily = self._bars(highs=[10, 11, 12, 13, 14, 15],
                           lows=[9, 10, 11, 12, 13, 14],
                           closes=[9.5, 10.5, 11.5, 12.5, 13.5, 14.5])
        zones = strategy._build_sr_map(
            daily=daily, prev_high=50.0, prev_low=20.0,
            prior_week_high=55.0, prior_week_low=15.0, atr=1.0,
        )
        # Expected weights for each pool: prev H/L (3), week H/L (2), round-num (1).
        # With atr=1 and tol_frac=0.30, tolerance=0.30 — all levels stay distinct.
        strengths = sorted(z["strength"] for z in zones)
        # Should at minimum contain 3 (prev-H), 3 (prev-L), 2 (week-H), 2 (week-L).
        self.assertIn(3, strengths)
        self.assertIn(2, strengths)


class SwingSetupSRGateIntegrationTests(unittest.TestCase):
    """Commit AC: verify evaluate_setups rejects candidates blocked by S/R gate."""

    def test_candidate_rejected_when_strong_resistance_sits_within_proximity(self):
        # Build a daily frame that would normally produce a CE pullback candidate,
        # then plant a strong, tested resistance cluster just above entry.
        index = pd.date_range("2026-01-01", periods=70, freq="B", tz=IST)
        close = [100 + value * 0.5 for value in range(70)]
        close[-3:] = [150, 154, 160]
        high = [value + 1 for value in close]
        low = [value - 1 for value in close]
        # Plant three repeated high-rejections at ~161 — this creates a tested
        # resistance zone right above the 161 entry trigger.
        for idx in (-25, -15, -5):
            high[idx] = 161.0
            low[idx] = 160.5
        low[-2] = 150.5
        high[-2] = 155
        volume = [100.0] * 70
        volume[-1] = 200
        daily = pd.DataFrame(
            {"open": close, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )
        nifty = daily.copy()
        nifty["close"] = [100 + value for value in range(len(nifty))]

        def fake_ema(values, span):
            level = 155 if span == 20 else 140
            output = pd.Series(level, index=values.index, dtype=float)
            if span == 20:
                output.iloc[-6:] = [154, 154.2, 154.4, 154.6, 154.8, 155]
            return output

        with patch.object(strategy.core, "ema", side_effect=fake_ema), \
                patch.object(strategy.core, "atr", return_value=1.5), \
                patch.object(strategy.core, "rsi", return_value=60.0):
            candidates = strategy.evaluate_setups(
                "TEST", daily, nifty, daily.index[-1].date()
            )

        # With atr=1.5, proximity = 0.75 * 1.5 = 1.125. Entry ~161 and resistance
        # at 161 means zone_low is ~ entry; any candidate at this entry would be
        # inside or extremely close to the zone -> rejected by the S/R gate.
        self.assertEqual(candidates, [])


if __name__ == "__main__":
    unittest.main()
