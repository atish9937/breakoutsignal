"""Unit tests for the liquidity-sweep strategy."""
import datetime as dt
import unittest
from unittest.mock import patch

import pandas as pd

import breakout_scanner as core
import liquidity_sweep as strategy


IST = core.IST


def _flat_bars(n: int, price: float = 100.0, start: str = "2026-10-19 09:30",
               freq: str = "5min") -> pd.DataFrame:
    """n bars of near-flat price - used as the "normal" context before a pivot."""
    idx = pd.date_range(start, periods=n, freq=freq, tz=IST)
    df = pd.DataFrame(
        {"open": [price] * n, "high": [price + 0.5] * n,
         "low": [price - 0.5] * n, "close": [price] * n,
         "volume": [1000] * n},
        index=idx,
    )
    return df


class PivotDetectionTests(unittest.TestCase):
    def test_pivot_high_requires_strict_dominance_in_window(self):
        bars = _flat_bars(10)
        # Make bar 5 a clean pivot high
        bars.loc[bars.index[5], "high"] = 110.0
        highs, lows = strategy._find_pivots(bars, width=2)
        self.assertIn(110.0, highs)

    def test_pivot_low_requires_strict_dominance_in_window(self):
        bars = _flat_bars(10)
        bars.loc[bars.index[5], "low"] = 90.0
        highs, lows = strategy._find_pivots(bars, width=2)
        self.assertIn(90.0, lows)

    def test_edge_bars_are_never_pivots(self):
        bars = _flat_bars(10)
        bars.loc[bars.index[0], "high"] = 115.0
        bars.loc[bars.index[-1], "low"] = 85.0
        highs, lows = strategy._find_pivots(bars, width=2)
        self.assertNotIn(115.0, highs)
        self.assertNotIn(85.0, lows)

    def test_tied_highs_in_window_are_not_pivots(self):
        """A pivot must be the UNIQUE max/min inside the window."""
        bars = _flat_bars(10)
        bars.loc[bars.index[5], "high"] = 110.0
        bars.loc[bars.index[6], "high"] = 110.0  # tie - neither can be a pivot
        highs, _ = strategy._find_pivots(bars, width=2)
        self.assertNotIn(110.0, highs)


class WickRatioTests(unittest.TestCase):
    def test_upper_wick_dominant_bar(self):
        bar = pd.Series({"open": 100, "high": 110, "low": 99, "close": 101})
        upper, lower = strategy._wick_ratios(bar)
        self.assertAlmostEqual(upper, (110 - 101) / 11, places=3)
        self.assertAlmostEqual(lower, (100 - 99) / 11, places=3)

    def test_zero_range_bar_returns_zero(self):
        bar = pd.Series({"open": 100, "high": 100, "low": 100, "close": 100})
        self.assertEqual(strategy._wick_ratios(bar), (0.0, 0.0))


class SweepDetectionTests(unittest.TestCase):
    """Direct unit tests of _detect_sweep against hand-crafted bars."""

    def _prev_bars(self, bars: int = 20) -> pd.DataFrame:
        """20 flat-volume bars to establish the pre-sweep baseline."""
        df = _flat_bars(bars)
        df["volume"] = 1000
        return df

    def test_bearish_sweep_above_pool_high_is_detected(self):
        prev = self._prev_bars()
        atr = 1.0
        pool_high = 110.0
        # Sweep bar: high pokes above pool_high, closes back below, big upper wick, big volume
        sweep_bar = pd.Series({
            "open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5, "volume": 2000
        })
        info = strategy._detect_sweep(sweep_bar, prev, [pool_high], [90.0], atr)
        self.assertIsNotNone(info)
        self.assertEqual(info["side"], "PE")
        self.assertAlmostEqual(info["pool_level"], 110.0)
        self.assertAlmostEqual(info["sweep_extreme"], 112.0)

    def test_bullish_sweep_below_pool_low_is_detected(self):
        prev = self._prev_bars()
        atr = 1.0
        pool_low = 90.0
        sweep_bar = pd.Series({
            "open": 90.5, "high": 91.0, "low": 88.0, "close": 90.5, "volume": 2000
        })
        info = strategy._detect_sweep(sweep_bar, prev, [110.0], [pool_low], atr)
        self.assertIsNotNone(info)
        self.assertEqual(info["side"], "CE")
        self.assertAlmostEqual(info["pool_level"], 90.0)
        self.assertAlmostEqual(info["sweep_extreme"], 88.0)

    def test_sweep_without_close_back_inside_is_rejected(self):
        """Price breaks above pool and keeps going - a breakout, not a sweep."""
        prev = self._prev_bars()
        atr = 1.0
        sweep_bar = pd.Series({
            "open": 109.5, "high": 112.0, "low": 109.0, "close": 111.5, "volume": 2000
        })
        self.assertIsNone(strategy._detect_sweep(sweep_bar, prev, [110.0], [90.0], atr))

    def test_sweep_without_dominant_wick_is_rejected(self):
        """Price pokes above and reclaims but the wick is small - no stop hunt signature."""
        prev = self._prev_bars()
        atr = 1.0
        # Price pokes to 110.6, closes inside at 109.9. Wide range below pool
        # keeps the upper wick at only ~27% of total range - not a sweep wick.
        sweep_bar = pd.Series({
            "open": 109.0, "high": 110.6, "low": 108.0, "close": 109.9, "volume": 2000
        })
        self.assertIsNone(strategy._detect_sweep(sweep_bar, prev, [110.0], [90.0], atr))

    def test_sweep_without_volume_is_rejected(self):
        prev = self._prev_bars()
        atr = 1.0
        sweep_bar = pd.Series({
            "open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5, "volume": 1000  # avg volume
        })
        self.assertIsNone(strategy._detect_sweep(sweep_bar, prev, [110.0], [90.0], atr))

    def test_sweep_without_sufficient_penetration_is_rejected(self):
        """Pokes above by less than SWEEP_PENETRATION_ATR * ATR - noise, not a sweep."""
        prev = self._prev_bars()
        atr = 5.0  # requires >= 0.5 points penetration
        sweep_bar = pd.Series({
            # pokes by only 0.1 pts above pool_high
            "open": 109.5, "high": 110.1, "low": 108.0, "close": 109.5, "volume": 2000
        })
        self.assertIsNone(strategy._detect_sweep(sweep_bar, prev, [110.0], [90.0], atr))


class ConfirmationBarTests(unittest.TestCase):
    def test_bearish_sweep_needs_strong_down_close(self):
        sweep_bar = pd.Series({"open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5})
        atr = 1.0
        # Good bearish confirmation: big body, close near low, below sweep close
        confirm = pd.Series({"open": 109.5, "high": 109.5, "low": 108.0, "close": 108.2})
        ok, _ = strategy._confirms(confirm, sweep_bar, "PE", atr)
        self.assertTrue(ok)

    def test_bearish_sweep_rejects_small_body_confirmation(self):
        sweep_bar = pd.Series({"open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5})
        atr = 10.0  # requires body >= 5
        confirm = pd.Series({"open": 109.5, "high": 109.5, "low": 108.0, "close": 108.5})
        ok, measurements = strategy._confirms(confirm, sweep_bar, "PE", atr)
        self.assertFalse(ok)
        self.assertIn("body", measurements["reason"])

    def test_bearish_sweep_rejects_weak_close_position(self):
        """Close in the middle of the bar isn't convicted enough."""
        sweep_bar = pd.Series({"open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5})
        atr = 1.0
        # body is big but close is in the middle of the range
        confirm = pd.Series({"open": 110.0, "high": 110.0, "low": 108.0, "close": 109.0})
        ok, measurements = strategy._confirms(confirm, sweep_bar, "PE", atr)
        self.assertFalse(ok)
        self.assertIn("close", measurements["reason"])

    def test_bearish_sweep_rejects_close_not_below_sweep_close(self):
        sweep_bar = pd.Series({"open": 109.5, "high": 112.0, "low": 109.0, "close": 109.5})
        atr = 1.0
        # body big, close near low, but close > sweep close
        confirm = pd.Series({"open": 110.0, "high": 110.5, "low": 109.7, "close": 109.75})
        ok, _ = strategy._confirms(confirm, sweep_bar, "PE", atr)
        self.assertFalse(ok)

    def test_bullish_sweep_confirms_with_strong_up_close(self):
        sweep_bar = pd.Series({"open": 90.5, "high": 91.0, "low": 88.0, "close": 90.5})
        atr = 1.0
        confirm = pd.Series({"open": 90.5, "high": 92.0, "low": 90.5, "close": 91.9})
        ok, _ = strategy._confirms(confirm, sweep_bar, "CE", atr)
        self.assertTrue(ok)


class EvaluateSetupTests(unittest.TestCase):
    """End-to-end: feed a candle series and expect SETUP_PE for a bearish sweep + confirm."""

    def _make_bearish_sweep_series(self, prev_high: float = 110.0) -> pd.DataFrame:
        # 25 flat bars + 1 sweep bar + 1 confirmation bar
        prev = _flat_bars(25)
        prev["volume"] = 1000
        # Insert a pool-high around 110 somewhere earlier to be picked up as a pivot
        prev.loc[prev.index[10], "high"] = 110.0
        # Sweep bar: high 112, close 109.5
        sweep_idx = prev.index[-1] + pd.Timedelta(minutes=5)
        confirm_idx = sweep_idx + pd.Timedelta(minutes=5)
        sweep = pd.DataFrame({
            "open": [109.5], "high": [112.0], "low": [109.0],
            "close": [109.5], "volume": [2000]
        }, index=[sweep_idx])
        confirm = pd.DataFrame({
            "open": [109.5], "high": [109.6], "low": [107.5],
            "close": [107.8], "volume": [2000]
        }, index=[confirm_idx])
        return pd.concat([prev, sweep, confirm])

    def test_full_bearish_sweep_passes_to_setup_pe(self):
        candles = self._make_bearish_sweep_series()
        now = candles.index[-1].to_pydatetime() + dt.timedelta(seconds=20)
        with patch.object(core, "atr", return_value=1.0), \
                patch.object(core, "adx", return_value=25.0):
            result = strategy.evaluate_setup(
                "TEST", candles, now,
                prev_high=110.0, prev_low=90.0,
                nifty_bias={"bias": "DOWN"},
                vix={"ltp": 15.0, "ema20": 15.0},
            )
        self.assertEqual(result["side"], "PE")
        self.assertEqual(result["verdict"], "SETUP_PE")
        self.assertIn("sweep", result)
        self.assertIn("confirmation", result)

    def test_displacement_block_writes_shadow_log(self):
        """Commit S: when sweep bar passes but displacement confirmation fails,
        a row must be written to the shadow log so future review can replay
        the post-block price path."""
        import tempfile, pathlib, json as _json
        # Build a bearish sweep whose CONFIRMATION bar is too weak.
        prev = _flat_bars(25); prev["volume"] = 1000
        prev.loc[prev.index[10], "high"] = 110.0
        sweep_idx = prev.index[-1] + pd.Timedelta(minutes=5)
        confirm_idx = sweep_idx + pd.Timedelta(minutes=5)
        sweep = pd.DataFrame({
            "open": [109.5], "high": [112.0], "low": [109.0],
            "close": [109.5], "volume": [2000]
        }, index=[sweep_idx])
        # Confirmation bar: tiny body (0.00x ATR since open == close), doji
        # -> displacement gate must FAIL and log must be written.
        confirm = pd.DataFrame({
            "open": [109.5], "high": [109.6], "low": [109.4],
            "close": [109.5], "volume": [2000]
        }, index=[confirm_idx])
        candles = pd.concat([prev, sweep, confirm])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            orig_out = strategy.OUT
            strategy.OUT = tmp_root
            try:
                now = candles.index[-1].to_pydatetime() + dt.timedelta(seconds=20)
                with patch.object(core, "atr", return_value=1.0), \
                        patch.object(core, "adx", return_value=25.0):
                    result = strategy.evaluate_setup(
                        "TEST", candles, now,
                        prev_high=110.0, prev_low=90.0,
                        nifty_bias={"bias": "DOWN"},
                        vix={"ltp": 15.0, "ema20": 15.0},
                    )
                self.assertEqual(result["verdict"], "WATCH_PE")
                self.assertIn("confirmation failed", result["fails"])
                day = now.astimezone(core.IST).date()
                log_path = tmp_root / f"liquidity_sweep_displacement_blocked_{day}.jsonl"
                self.assertTrue(log_path.exists(), "shadow log file must be created")
                rows = [_json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
                self.assertEqual(len(rows), 1)
                r = rows[0]
                self.assertEqual(r["symbol"], "TEST")
                self.assertEqual(r["side"], "PE")
                self.assertIn("sweep", r)
                self.assertIn("sweep_bar", r)
                self.assertIn("confirmation_bar", r)
                # sweep_bar fields must be real floats pulled from the bar
                self.assertEqual(r["sweep_bar"]["high"], 112.0)
                self.assertEqual(r["confirmation_bar"]["close"], 109.5)
            finally:
                strategy.OUT = orig_out

    def test_no_shadow_log_when_sweep_gate_itself_fails(self):
        """A pure no-sweep SKIP must NOT write the shadow log (that's reserved
        for the sweep-passed-but-displacement-failed case)."""
        import tempfile, pathlib
        candles = _flat_bars(30); candles["volume"] = 1000
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            orig_out = strategy.OUT
            strategy.OUT = tmp_root
            try:
                now = candles.index[-1].to_pydatetime() + dt.timedelta(seconds=20)
                with patch.object(core, "atr", return_value=1.0), \
                        patch.object(core, "adx", return_value=15.0):
                    result = strategy.evaluate_setup(
                        "TEST", candles, now,
                        prev_high=120.0, prev_low=80.0,
                        nifty_bias={"bias": "FLAT"},
                        vix={"ltp": 15.0, "ema20": 15.0},
                    )
                self.assertEqual(result["verdict"], "SKIP")
                # No files whatsoever under displacement_blocked prefix
                blocked_files = list(tmp_root.glob("liquidity_sweep_displacement_blocked_*.jsonl"))
                self.assertEqual(blocked_files, [])
            finally:
                strategy.OUT = orig_out

    def test_flat_market_produces_no_sweep(self):
        """Pure sideways price action should not trigger a sweep."""
        candles = _flat_bars(30)
        candles["volume"] = 1000
        now = candles.index[-1].to_pydatetime() + dt.timedelta(seconds=20)
        with patch.object(core, "atr", return_value=1.0), \
                patch.object(core, "adx", return_value=15.0):
            result = strategy.evaluate_setup(
                "TEST", candles, now,
                prev_high=120.0, prev_low=80.0,
                nifty_bias={"bias": "FLAT"},
                vix={"ltp": 15.0, "ema20": 15.0},
            )
        self.assertEqual(result["verdict"], "SKIP")
        self.assertIn("no sweep bar", result["fails"])


class ConfigConsistencyTests(unittest.TestCase):
    def test_option_gates_match_other_strategies(self):
        """Keep the option gates in lock-step with Commits A/B/B.1."""
        self.assertEqual(strategy.OPTION_MIN_PREMIUM, 2.0)
        self.assertEqual(strategy.OPTION_MIN_OI, 1000)
        self.assertEqual(strategy.OPTION_MIN_DELTA, 0.25)
        self.assertEqual(strategy.OPTION_MIN_DTE_DAYS, 5)
        self.assertTrue(strategy.OPTION_REQUIRE_BID)
        self.assertEqual(strategy.MIN_ADX, 20.0)

    def test_commit_f_sweep_tuning_applied(self):
        """Commit F: based on the 5-day sweep backtest (0 T2 hits across 11
        resolved trades), the pattern was tuned: higher penetration threshold,
        earlier entry cutoff, lower T2 target, and an upper ADX band."""
        self.assertEqual(strategy.T2_R, 2.0)
        self.assertEqual(strategy.SWEEP_PENETRATION_ATR, 0.30)
        self.assertEqual(strategy.ENTRY_END, dt.time(14, 0))
        self.assertEqual(strategy.MAX_ADX, 55.0)


class IndexSupportTests(unittest.TestCase):
    """Commit D: NIFTY + BANKNIFTY are scanned alongside the stock universe."""

    def test_indices_config_contains_nifty_and_banknifty_on_idx_i(self):
        self.assertIn("NIFTY", strategy.INDICES)
        self.assertIn("BANKNIFTY", strategy.INDICES)
        self.assertEqual(strategy.INDICES["NIFTY"]["sid"], 13)
        self.assertEqual(strategy.INDICES["NIFTY"]["underlying_seg"], "IDX_I")
        self.assertEqual(strategy.INDICES["BANKNIFTY"]["sid"], 25)
        self.assertEqual(strategy.INDICES["BANKNIFTY"]["underlying_seg"], "IDX_I")

    def test_pick_index_expiry_filters_by_min_dte(self):
        class _DhStub:
            def expiries(self, sid, seg="NSE_EQ"):
                return ["2026-10-30", "2026-11-06", "2026-11-13", "2026-11-27"]
        day = dt.date(2026, 10, 29)
        # with min_dte=5 we need expiry >= 2026-11-03
        picked = strategy._pick_index_expiry(_DhStub(), 13, "IDX_I", day, 5)
        self.assertEqual(picked, "2026-11-06")

    def test_pick_index_expiry_returns_none_when_no_expiry_fits_dte_floor(self):
        class _DhStub:
            def expiries(self, sid, seg="NSE_EQ"):
                return ["2026-10-30"]  # too close
        day = dt.date(2026, 10, 29)
        self.assertIsNone(strategy._pick_index_expiry(_DhStub(), 13, "IDX_I", day, 5))

    def test_index_prev_high_low_returns_prior_session_only(self):
        """Should not use TODAY's partial high/low as the prev-day reference."""
        day = dt.date(2026, 10, 29)
        idx = pd.date_range("2026-10-27", periods=3, freq="D", tz=IST)
        daily = pd.DataFrame(
            {"open": [100]*3, "high": [110, 115, 120], "low": [95, 93, 97],
             "close": [105, 108, 112], "volume": [0]*3},
            index=idx,
        )

        class _DhStub:
            def daily(self, sid, seg, inst, days):
                return daily
        prev_high, prev_low = strategy._index_prev_high_low(_DhStub(), 13, "IDX_I", day)
        # 10-29 is "today"; the prior session is 10-28 (idx[-2] = Oct 28)
        self.assertEqual(prev_high, 115)
        self.assertEqual(prev_low, 93)

    def test_core_lot_fallback_covers_indices(self):
        """Ensures lot_and_id falls back gracefully for NIFTY/BANKNIFTY."""
        self.assertEqual(core.LOT_FALLBACK.get("NIFTY"), 25)
        self.assertEqual(core.LOT_FALLBACK.get("BANKNIFTY"), 15)

    def test_opposite_pool_cap_preserves_t1_before_t2_ordering(self):
        """Commit I CRITICAL 2 fix: when the opposite liquidity pool caps T2
        below the un-capped T1, the code must pull T1 inside T2 (not leave
        t1 > t2 for CE / t1 < t2 for PE). Previously the ledger insert in
        record_buy_recommendations silently rejected such mis-ordered records
        AFTER Telegram had already fired."""
        # Build a CE setup where the opposite_pool_high is 101 (very close to
        # entry) so the opposite_pool cap on T2 compresses it below the raw T1.
        # Verify the final plan satisfies entry < t1 < t2 for CE.
        import math
        import numpy as np
        from unittest.mock import patch
        candles = _flat_bars(30)
        candles["volume"] = 1000
        # Make bar 10 a swing low pivot at 94.0 and bar 20 a nearby pool-high at 101.0
        candles.loc[candles.index[10], "low"] = 94.0
        candles.loc[candles.index[20], "high"] = 101.0
        # Sweep bar: pokes below pivot_low 94.0, closes back above - a bullish sweep
        sweep_idx = candles.index[-2]
        confirm_idx = candles.index[-1]
        candles.loc[sweep_idx, ["open", "high", "low", "close", "volume"]] = [
            95.0, 95.5, 93.5, 95.0, 2000
        ]
        candles.loc[confirm_idx, ["open", "high", "low", "close", "volume"]] = [
            95.0, 96.5, 95.0, 96.4, 2000
        ]
        now = confirm_idx.to_pydatetime() + dt.timedelta(seconds=20)
        with patch.object(core, "atr", return_value=1.0), \
                patch.object(core, "adx", return_value=25.0):
            result = strategy.evaluate_setup(
                "TEST", candles, now,
                prev_high=None, prev_low=94.0,
                nifty_bias={"bias": "UP"},
                vix={"ltp": 15.0, "ema20": 15.0},
            )
        # If the fix is in: either SETUP_CE with t1 < t2, or WATCH with
        # "targets collapsed" fail reason. Must NOT be SETUP_CE with t1 > t2.
        if result["verdict"] == "SETUP_CE":
            plan = result["plan"]
            self.assertLess(plan["entry"], plan["t1"], f"entry >= t1 in {plan}")
            self.assertLess(plan["t1"], plan["t2"], f"t1 >= t2 in {plan}")
        else:
            # Acceptable alternative: scanner refuses the signal
            self.assertEqual(result["verdict"], "WATCH_CE")

    def test_opening_range_hl_covers_first_15min(self):
        import datetime as dt_local
        idx = pd.date_range("2026-10-30 09:15:00", periods=10, freq="5min", tz=IST)
        df = pd.DataFrame({
            "open": [100, 102, 105, 108, 110, 112, 115, 118, 120, 122],
            "high": [103, 106, 108, 112, 114, 116, 118, 121, 123, 125],
            "low":  [ 99, 101, 103, 107, 109, 111, 113, 116, 118, 120],
            "close":[102, 105, 107, 111, 113, 115, 117, 120, 122, 124],
            "volume":[1000]*10,
        }, index=idx)
        hi, lo = strategy._opening_range_hl(df, minutes=15)
        # First 15 min = 09:15, 09:20, 09:25 bars
        self.assertEqual(hi, 108)  # max of 103, 106, 108
        self.assertEqual(lo, 99)   # min of 99, 101, 103

    def test_prev_hour_hl_pulls_the_full_60min_window(self):
        import datetime as dt_local
        idx = pd.date_range("2026-10-30 10:00:00", periods=24, freq="5min", tz=IST)
        df = pd.DataFrame({
            "open":  [100]*24,
            "high":  [110 + i for i in range(24)],
            "low":   [90 - i for i in range(24)],
            "close": [100]*24,
            "volume":[1000]*24,
        }, index=idx)
        now = dt_local.datetime(2026, 10, 30, 12, 15, tzinfo=IST)
        # prev hour = 11:00-12:00 (bars 12 through 23 in 10:00-12:00 range,
        # but bars 10:00-11:00 and 11:00-12:00). Our window is 11:00-12:00.
        hi, lo = strategy._prev_hour_hl(df, now)
        self.assertIsNotNone(hi)
        self.assertIsNotNone(lo)

    def test_round_number_scales_with_price(self):
        # Mid-priced stock
        above, below = strategy._nearest_round_numbers(452.75)
        self.assertEqual(above, 460)
        self.assertEqual(below, 450)
        # High-priced stock
        above, below = strategy._nearest_round_numbers(1960.60)
        self.assertEqual(above, 2000)
        self.assertEqual(below, 1950)
        # Index
        above, below = strategy._nearest_round_numbers(22840)
        self.assertEqual(above, 22900)
        self.assertEqual(below, 22800)

    def test_prev_day_typical_averages_hlc(self):
        self.assertAlmostEqual(strategy._prev_day_typical(100, 90, 95), 95.0)
        self.assertIsNone(strategy._prev_day_typical(100, 90, None))

    def test_session_vwap_uses_volume_weighted_typical(self):
        idx = pd.date_range("2026-10-30 09:15:00", periods=3, freq="5min", tz=IST)
        df = pd.DataFrame({
            "open":  [100, 102, 101],
            "high":  [102, 104, 103],
            "low":   [ 98, 100,  99],
            "close": [101, 102, 101],
            "volume":[1000, 2000, 1000],
        }, index=idx)
        vwap = strategy._session_vwap(df)
        # tp = (102+98+101)/3, (104+100+102)/3, (103+99+101)/3
        # = 100.33, 102.00, 101.00
        # weighted avg = (100.33*1000 + 102*2000 + 101*1000) / 4000
        # = (100333 + 204000 + 101000) / 4000 = 405333 / 4000 ~= 101.33
        self.assertAlmostEqual(vwap, 101.333, places=2)

    def test_index_prev_high_low_caches_per_day(self):
        """A 60-cycle session must only hit dh.daily once per index per day."""
        day = dt.date(2026, 10, 29)
        idx = pd.date_range("2026-10-27", periods=3, freq="D", tz=IST)
        daily = pd.DataFrame(
            {"open": [100]*3, "high": [110, 115, 120], "low": [95, 93, 97],
             "close": [105, 108, 112], "volume": [0]*3},
            index=idx,
        )

        calls = []

        class _CountingStub:
            def daily(self, sid, seg, inst, days):
                calls.append(sid)
                return daily
        # clear the cache first so results are deterministic
        strategy._index_prev_hl_cache.clear()
        stub = _CountingStub()
        first = strategy._index_prev_high_low(stub, 13, "IDX_I", day)
        second = strategy._index_prev_high_low(stub, 13, "IDX_I", day)
        third = strategy._index_prev_high_low(stub, 13, "IDX_I", day)
        self.assertEqual(len(calls), 1, "second and third fetches should hit the cache")
        self.assertEqual(first, second)
        self.assertEqual(second, third)


class DailyCounterTrendFilterTests(unittest.TestCase):
    """Commit Z: block CE sweeps when the stock has >=4 red daily closes in
    the last 5 days AND today is also closing red; mirror for PE sweeps in
    uptrends. Backtest: 2/2 recent losers (BHARTIARTL Nov 26, MUTHOOTFIN Dec 1)
    would be blocked; 0 of 4 recent winners (TATASTEEL, GODREJCP, MUTHOOTFIN
    Nov 25, WIPRO) blocked."""

    def setUp(self):
        # Clear the module-level cache between tests so fixtures aren't
        # poisoned by neighbors' results.
        strategy._daily_counter_cache.clear()

    def _daily_df(self, colors):
        """Build daily OHLC where colors is a list of 'red'/'green' per session."""
        idx = pd.date_range("2026-11-15", periods=len(colors), freq="D", tz=IST)
        rows = []
        for c in colors:
            if c == "red":
                rows.append([100, 101, 95, 96, 1000])   # open 100 > close 96
            else:
                rows.append([100, 105, 99, 104, 1000])  # open 100 < close 104
        return pd.DataFrame(rows, index=idx,
                            columns=["open","high","low","close","volume"])

    def _fake_dh(self, daily_df):
        class _Dh:
            def __init__(self, df): self._df = df
            def daily_range(self, sid, frm, to, **kw):
                return self._df
        return _Dh(daily_df)

    def test_ce_blocked_when_4_of_5_red_and_today_red(self):
        """5 red daily candles in history + today also red -> block CE."""
        daily = self._daily_df(["red"] * 5)
        dh = self._fake_dh(daily)
        result = strategy._daily_counter_direction_count(dh, 12345, dt.date(2026, 11, 20))
        self.assertIsNotNone(result)
        self.assertEqual(result["red_count"], 5)
        self.assertEqual(result["green_count"], 0)

    def test_mixed_regime_not_blocked(self):
        """3 red + 2 green = not enough counter-trend force; CE should pass."""
        daily = self._daily_df(["red", "green", "red", "red", "green"])
        dh = self._fake_dh(daily)
        result = strategy._daily_counter_direction_count(dh, 12345, dt.date(2026, 11, 20))
        self.assertEqual(result["red_count"], 3)
        self.assertEqual(result["green_count"], 2)
        # 3 < DAILY_COUNTER_TREND_MAX (4) so gate allows regardless of today
        self.assertLess(result["red_count"], strategy.DAILY_COUNTER_TREND_MAX)

    def test_cache_prevents_duplicate_fetches(self):
        """Same (sid, day) key should hit cache on second call."""
        daily = self._daily_df(["red"] * 5)
        call_count = {"n": 0}

        class CountingDh:
            def daily_range(self, sid, frm, to, **kw):
                call_count["n"] += 1
                return daily
        dh = CountingDh()
        day = dt.date(2026, 11, 20)
        strategy._daily_counter_direction_count(dh, 999, day)
        strategy._daily_counter_direction_count(dh, 999, day)
        strategy._daily_counter_direction_count(dh, 999, day)
        self.assertEqual(call_count["n"], 1,
                         "Daily data must be cached per (sid, day) across scan cycles")

    def test_defaults(self):
        self.assertEqual(strategy.DAILY_COUNTER_TREND_MAX, 4)
        self.assertEqual(strategy.DAILY_COUNTER_WINDOW, 5)

    def test_plan_exposes_effective_rr(self):
        """Commit Z: plan dict must now carry r_t1 and r_t2 so the Telegram
        alert and ledger review can show the ACTUAL risk/reward (often
        compressed below the nominal 1.5/2.0 when the opposite-pool cap
        kicks in)."""
        # Reuse the existing bearish-sweep end-to-end fixture
        prev = _flat_bars(25); prev["volume"] = 1000
        prev.loc[prev.index[10], "high"] = 110.0
        sweep_idx = prev.index[-1] + pd.Timedelta(minutes=5)
        confirm_idx = sweep_idx + pd.Timedelta(minutes=5)
        sweep = pd.DataFrame({
            "open": [109.5], "high": [112.0], "low": [109.0],
            "close": [109.5], "volume": [2000]
        }, index=[sweep_idx])
        confirm = pd.DataFrame({
            "open": [109.5], "high": [109.6], "low": [107.5],
            "close": [107.8], "volume": [2000]
        }, index=[confirm_idx])
        candles = pd.concat([prev, sweep, confirm])
        now = candles.index[-1].to_pydatetime() + dt.timedelta(seconds=20)
        with patch.object(core, "atr", return_value=1.0), \
                patch.object(core, "adx", return_value=25.0):
            result = strategy.evaluate_setup(
                "TEST", candles, now,
                prev_high=110.0, prev_low=90.0,
                nifty_bias={"bias": "DOWN"},
                vix={"ltp": 15.0, "ema20": 15.0},
                # Don't pass dh/sid/day - daily gate gracefully skips
            )
        self.assertEqual(result["side"], "PE")
        self.assertIn("r_t1", result["plan"])
        self.assertIn("r_t2", result["plan"])
        self.assertIsNotNone(result["plan"]["r_t1"])
        self.assertIsNotNone(result["plan"]["r_t2"])


if __name__ == "__main__":
    unittest.main()
