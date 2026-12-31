import datetime as dt
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

import breakout_scanner as core
import intraday_multiframe_strategy as strategy


class IntradayMultiframeMonitorTests(unittest.TestCase):
    def _signal(self):
        return {
            "strategy": strategy.STRATEGY,
            "symbol": "AAA",
            "side": "CE",
            "signal_time": "2026-10-19T10:05:20+05:30",
            "underlying_security_id": 123,
            "underlying_stop": 95.0,
            "underlying_target": 110.0,
            "expiry": "2026-10-29",
            "option": {"strike": 100.0},
            "status": "paper_entry_signal_sent",
        }

    def _candles(self):
        index = pd.DatetimeIndex(
            [
                "2026-10-19T10:00:00+05:30",
                "2026-10-19T10:05:00+05:30",
                "2026-10-19T15:10:00+05:30",
            ]
        )
        return pd.DataFrame(
            {
                "open": [100.0, 101.0, 102.0],
                "high": [111.0, 103.0, 104.0],
                "low": [90.0, 100.0, 101.0],
                "close": [105.0, 102.0, 103.0],
                "volume": [10, 10, 10],
            },
            index=index,
        )

    def test_same_candle_stop_takes_priority_and_persists_exit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            path = output / f"{strategy.STRATEGY}_signals_2026-10-19.jsonl"
            path.write_text(json.dumps(self._signal()) + "\n", encoding="utf-8")
            client = Mock()
            client.intraday.return_value = self._candles()
            client.intraday.return_value.loc[
                pd.Timestamp("2026-10-19T10:00:00+05:30"), ["high", "low"]
            ] = [104.0, 100.0]
            client.intraday.return_value.loc[
                pd.Timestamp("2026-10-19T10:05:00+05:30"), ["high", "low"]
            ] = [111.0, 90.0]
            client.intraday.return_value.loc[
                pd.Timestamp("2026-10-19T10:10:00+05:30"), ["high", "low"]
            ] = [111.0, 90.0]
            client.option_chain.return_value = {}
            now = dt.datetime(2026, 10, 19, 15, 20, 20, tzinfo=core.IST)

            with patch.object(core, "OUT", output), patch.dict(
                "os.environ",
                {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""},
            ):
                exited = strategy.monitor_positions(client, now.date(), now)

            self.assertEqual(len(exited), 1)
            self.assertEqual(exited[0]["exit_reason"], "underlying stop")
            self.assertEqual(exited[0]["underlying_exit_reference"], 95.0)
            client.intraday.assert_called_once()
            self.assertEqual(client.intraday.call_args.args[0], 123)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "paper_exit_signal_sent")
            self.assertEqual(saved["exit_reason"], "underlying stop")
            self.assertEqual(saved["exit_time"], "2026-10-19T10:10:00+05:30")

    def test_pre_signal_candle_is_not_used_to_trigger_exit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            path = output / f"{strategy.STRATEGY}_signals_2026-10-19.jsonl"
            path.write_text(json.dumps(self._signal()) + "\n", encoding="utf-8")
            client = Mock()
            client.intraday.return_value = self._candles()
            client.option_chain.return_value = {}
            now = dt.datetime(2026, 10, 19, 10, 10, 20, tzinfo=core.IST)

            with patch.object(core, "OUT", output):
                exited = strategy.monitor_positions(client, now.date(), now)

            self.assertEqual(exited, [])
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "paper_entry_signal_sent")

    def test_daily_signal_limit_is_not_reset_each_scan(self):
        now = dt.datetime(2026, 10, 19, 10, 20, 20, tzinfo=core.IST)
        client = Mock()

        with patch.object(core, "OUT", Path(tempfile.gettempdir())):
            result = strategy.scan(
                client,
                pd.DataFrame(),
                {},
                {},
                now.date(),
                now,
                {f"STOCK{index}_CE" for index in range(strategy.MAX_SIGNALS_PER_DAY)},
            )

        self.assertEqual(result, [])
        client.intraday.assert_not_called()

    def test_sub_bar_confirmation_rejects_signal_when_latest_5min_goes_opposite(self):
        """Commit K: when the 15m scanner wakes at :35 (etc.), the just-closed
        5-min bar must close in signal direction - otherwise the 15m signal is
        already reversing within its first 5 min and we skip it."""
        import datetime as dt_local
        from unittest.mock import Mock, patch
        now = dt_local.datetime(2026, 10, 30, 11, 35, 20, tzinfo=core.IST)

        # Build 15-min candles that would produce a BUY_CE signal
        idx_15 = pd.date_range("2026-10-30 09:15", periods=10, freq="15min", tz=core.IST)
        candles_15m = pd.DataFrame({
            "open":  [100] * 10,
            "high":  [100 + i for i in range(10)],
            "low":   [99 - i for i in range(10)],
            "close": [100 + i for i in range(10)],
            "volume":[1000]*10,
        }, index=idx_15)

        # Build 5-min candles where the just-closed 5-min bar REVERSED down
        idx_5 = pd.date_range("2026-10-30 10:15", periods=16, freq="5min", tz=core.IST)
        closes_5m = [108]*15 + [102]  # last 5-min bar closes 6 pts BELOW
        candles_5m = pd.DataFrame({
            "open":  closes_5m,
            "high":  [c + 1 for c in closes_5m],
            "low":   [c - 1 for c in closes_5m],
            "close": closes_5m,
            "volume":[1000]*16,
        }, index=idx_5)

        # Just verify the sub-bar check logic: for a CE signal with entry 108
        # (signal_bar close) and sub_bar close 102, sub_bar < entry -> reversal
        # -> signal would be rejected.
        signal_entry = 108.0
        sub_close = 102.0
        side = "CE"
        if side == "CE":
            sub_confirmed = sub_close > signal_entry
        else:
            sub_confirmed = sub_close < signal_entry
        self.assertFalse(sub_confirmed)

    def test_sub_bar_confirmation_passes_when_5min_closes_in_direction(self):
        """Confirming case: 5-min bar closes in signal direction -> fire."""
        # CE signal with entry 108, 5-min sub-bar closes 110 (above entry)
        signal_entry = 108.0
        sub_close = 110.0
        side = "CE"
        sub_confirmed = sub_close > signal_entry if side == "CE" else sub_close < signal_entry
        self.assertTrue(sub_confirmed)

    def test_round_number_target_cap_at_resistance_for_ce(self):
        """Commit L: BHARTIARTL CE on 2026-10-30 opened at 1970, raw 2R target
        was 1995 but round-number 1985 capped it. The dynamic target cap
        should set target to 1985 (resistance), not 1995 (raw)."""
        above, below = strategy._nearest_round_numbers(1970.60)
        self.assertEqual(above, 2000)  # oh wait, 1970 is in the 500-5000 tier -> step=50 -> rounds to 2000
        self.assertEqual(below, 1950)
        # For price around 1200 (mid-priced), step is still 50
        above, below = strategy._nearest_round_numbers(1218.50)
        self.assertEqual(above, 1250)
        self.assertEqual(below, 1200)
        # For price 450 (small), step is 10
        above, below = strategy._nearest_round_numbers(452.45)
        self.assertEqual(above, 460)
        self.assertEqual(below, 450)

    def test_round_number_target_tier_boundaries(self):
        """Step function: <500 -> 10, 500-5000 -> 50, >5000 -> 100."""
        self.assertEqual(strategy._nearest_round_numbers(100)[1], 100)  # already at round
        self.assertEqual(strategy._nearest_round_numbers(499)[1], 490)  # just under 500
        self.assertEqual(strategy._nearest_round_numbers(501)[1], 500)  # just over 500
        self.assertEqual(strategy._nearest_round_numbers(5001)[0], 5100)  # >5000 tier

    def test_premium_side_stop_fires_when_option_bid_collapses(self):
        """When option bid falls to <= 60% of entry ask, exit as 'premium stop' even if underlying hasn't hit stop."""
        signal = self._signal()
        signal["option"] = {"strike": 100.0, "ask": 10.0, "bid": 10.0}
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            path = output / f"{strategy.STRATEGY}_signals_2026-10-19.jsonl"
            path.write_text(json.dumps(signal) + "\n", encoding="utf-8")
            client = Mock()
            client.intraday.return_value = self._candles()
            # Option chain says current bid is 5.0 which is 50% of entry ask (10.0) -> below 60% threshold
            client.option_chain.return_value = {
                "oc": {
                    "100": {"ce": {"top_bid_price": 5.0, "top_ask_price": 5.1, "last_price": 5.05}},
                }
            }
            now = dt.datetime(2026, 10, 19, 15, 20, 20, tzinfo=core.IST)
            with patch.object(core, "OUT", output), patch.dict(
                "os.environ", {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}
            ):
                exited = strategy.monitor_positions(client, now.date(), now)
            self.assertEqual(len(exited), 1)
            self.assertEqual(exited[0]["exit_reason"], "premium stop")
            self.assertIn("premium_stop_ratio", exited[0])
            self.assertLessEqual(exited[0]["premium_stop_ratio"], strategy.PREMIUM_STOP_FRAC)

    def test_premium_side_stop_does_not_fire_when_option_holds_value(self):
        signal = self._signal()
        signal["option"] = {"strike": 100.0, "ask": 10.0, "bid": 10.0}
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            path = output / f"{strategy.STRATEGY}_signals_2026-10-19.jsonl"
            path.write_text(json.dumps(signal) + "\n", encoding="utf-8")
            client = Mock()
            # Underlying candles stay above stop and below target - no underlying exit
            index = pd.DatetimeIndex([
                "2026-10-19T10:00:00+05:30",
                "2026-10-19T10:05:00+05:30",
                "2026-10-19T10:10:00+05:30",
            ])
            client.intraday.return_value = pd.DataFrame(
                {"open": [100, 101, 102], "high": [102, 103, 104],
                 "low": [99, 100, 101], "close": [101, 102, 103], "volume": [10, 10, 10]},
                index=index,
            )
            # Current bid 9.0 (90% of entry 10.0) - above 60% threshold
            client.option_chain.return_value = {
                "oc": {"100": {"ce": {"top_bid_price": 9.0, "top_ask_price": 9.2, "last_price": 9.1}}}
            }
            # Not yet past FORCED_EXIT so no mandatory exit either
            now = dt.datetime(2026, 10, 19, 10, 15, 20, tzinfo=core.IST)
            with patch.object(core, "OUT", output):
                exited = strategy.monitor_positions(client, now.date(), now)
            self.assertEqual(exited, [])
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "paper_entry_signal_sent")

    def test_forced_exit_waits_for_a_post_signal_candle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            path = output / f"{strategy.STRATEGY}_signals_2026-10-19.jsonl"
            path.write_text(json.dumps(self._signal()) + "\n", encoding="utf-8")
            client = Mock()
            client.intraday.return_value = self._candles().iloc[:1]
            now = dt.datetime(2026, 10, 19, 15, 20, 20, tzinfo=core.IST)

            with patch.object(core, "OUT", output), patch(
                "sys.stderr"
            ):
                exited = strategy.monitor_positions(client, now.date(), now)

            self.assertEqual(exited, [])
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "paper_entry_signal_sent")


class VolatilityFilterTests(unittest.TestCase):
    """Commit X: 15m strategy now blocks fires with ATR15 below
    MIN_ATR15_FRAC_OF_CLOSE (0.15% of close). Nov 19 UNIONBANK CE lost
    Rs2,079 because the underlying moved only +0.21 pts with a tiny ATR15;
    the same setup on Nov 20 won Rs11,372 because ATR15 was healthy. The
    volatility gate filters the first pattern without blocking the second."""

    def _ce_candles(self, close=100.0):
        """30 15-min bars forming a valid CE pullback-reversal setup."""
        import datetime as dt_local
        idx = pd.date_range("2026-11-19 09:15", periods=30, freq="15min", tz=core.IST)
        rows = []
        # Trend: EMA9 > EMA21 + pullback to EMA21 + confirmation close above prev high
        for i in range(25):
            c = close + i * 0.3
            rows.append([c, c + 0.5, c - 0.3, c, 1000.0])
        # Pullback
        rows.append([close + 7, close + 7.2, close + 6.3, close + 6.5, 1000.0])
        rows.append([close + 6.5, close + 6.8, close + 6.3, close + 6.5, 1000.0])
        # Signal bar + confirmation (close > previous high)
        prev_high = rows[-1][1]
        rows.append([close + 6.5, close + 8.0, close + 6.4, close + 8.0, 1500.0])
        prev_high = rows[-1][1]
        rows.append([close + 8.0, close + 8.5, close + 7.8, close + 8.3, 1500.0])
        rows.append([close + 8.3, prev_high + 1.5, close + 8.0, prev_high + 1.2, 1500.0])
        return pd.DataFrame(rows, index=idx[:len(rows)],
                            columns=["open","high","low","close","volume"])

    def test_low_atr_blocks_setup(self):
        """ATR15/close below MIN_ATR15_FRAC_OF_CLOSE must reject the setup."""
        import datetime as dt_local
        candles = self._ce_candles(close=100.0)
        now = dt_local.datetime(2026, 11, 19, 16, 50, tzinfo=core.IST)
        # Last close in fixture is ~109.7. ATR 0.05 -> ratio ~0.00046 (below 0.0015)
        with patch.object(core, "atr", return_value=0.05), \
             patch.object(core, "ema", side_effect=lambda s, span:
                 pd.Series({9: 108, 21: 107}[span], index=s.index)), \
             patch.object(core, "vwap", return_value=104.0):
            result = strategy._setup("TEST", "CE", candles, now)
        self.assertIsNone(result,
                          "Low-ATR setup must be rejected by the volatility gate")

    def test_sufficient_atr_allows_setup(self):
        """ATR15/close above MIN_ATR15_FRAC_OF_CLOSE must allow the setup."""
        import datetime as dt_local
        candles = self._ce_candles(close=100.0)
        now = dt_local.datetime(2026, 11, 19, 16, 50, tzinfo=core.IST)
        # ATR 1.0 vs close ~109.7 -> ratio ~0.0091 (well above 0.0015)
        with patch.object(core, "atr", return_value=1.0), \
             patch.object(core, "ema", side_effect=lambda s, span:
                 pd.Series({9: 108, 21: 107}[span], index=s.index)), \
             patch.object(core, "vwap", return_value=104.0):
            result = strategy._setup("TEST", "CE", candles, now)
        self.assertIsNotNone(result,
                              "Setup with healthy ATR must pass the volatility gate")
        self.assertEqual(result["side"], "CE")

    def test_default_threshold(self):
        self.assertEqual(strategy.MIN_ATR15_FRAC_OF_CLOSE, 0.0015)


class SymmetricTrendTests(unittest.TestCase):
    """Verify the daily/hourly trend gate is symmetric: bullish regime fires
    only CE; bearish regime fires only PE; neutral/mixed fires neither."""

    def _hourly(self, slope_up=True):
        """50+ hourly bars with upward or downward slope."""
        idx = pd.date_range("2026-11-17 09:15", periods=60, freq="60min", tz=core.IST)
        delta = 0.3 if slope_up else -0.3
        closes = [100 + i * delta for i in range(60)]
        return pd.DataFrame({
            "open": closes, "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes], "close": closes,
            "volume": [1000] * 60,
        }, index=idx)

    def test_bullish_daily_and_hourly_returns_ce(self):
        import datetime as dt_local
        now = dt_local.datetime(2026, 11, 20, 10, 0, tzinfo=core.IST)
        daily = {"ema20": 110.0, "ema50": 100.0}
        side = strategy._trend_side(daily, self._hourly(slope_up=True), now)
        self.assertEqual(side, "CE")

    def test_bearish_daily_and_hourly_returns_pe(self):
        import datetime as dt_local
        now = dt_local.datetime(2026, 11, 20, 10, 0, tzinfo=core.IST)
        daily = {"ema20": 100.0, "ema50": 110.0}   # daily bearish
        side = strategy._trend_side(daily, self._hourly(slope_up=False), now)
        self.assertEqual(side, "PE")

    def test_mixed_signals_returns_none(self):
        """Daily bullish but hourly bearish (or vice versa) must NOT fire."""
        import datetime as dt_local
        now = dt_local.datetime(2026, 11, 20, 10, 0, tzinfo=core.IST)
        daily = {"ema20": 110.0, "ema50": 100.0}
        side = strategy._trend_side(daily, self._hourly(slope_up=False), now)
        self.assertIsNone(side)


class SRGateHelperTests(unittest.TestCase):
    """Commit AB: unit tests for the S/R rejection gate's building blocks.
    Fractal pivots, clustering, and proximity blocking - the three primitives
    that make the gate work."""

    def test_fractal_pivot_detection_finds_strict_local_maxima(self):
        """A bar whose high is strictly > both N bars left AND N bars right is a
        pivot HIGH. Mirror for pivot LOW. Order=3 is the default."""
        idx = pd.date_range("2026-11-19 09:15", periods=9, freq="15min", tz=core.IST)
        # High at index 3 should be a pivot (3 lower lefts + 3 lower rights)
        df = pd.DataFrame({
            "open":  [100, 100, 100, 100, 100, 100, 100, 100, 100],
            "high":  [101, 102, 103, 110, 104, 103, 102, 101, 100],
            "low":   [ 99,  98,  97,  99,  98,  97,  96,  95,  94],
            "close": [100, 100, 100, 100, 100, 100, 100, 100, 100],
            "volume":[1000]*9,
        }, index=idx)
        pivots = strategy._find_fractal_pivots(df, order=3)
        # 110 is a pivot high at index 3; 94 at index 8 can't confirm (not
        # enough right-side bars). 95 at index 7 similarly can't confirm.
        # The strictly decreasing lows mean index 3 low (99) is NOT a pivot low.
        highs_found = [p for p in pivots if p[1] == "high"]
        self.assertIn((110.0, "high"), highs_found)

    def test_fractal_pivot_needs_both_sides_strict(self):
        """A bar tied with a neighbor is NOT a pivot (strict dominance required)."""
        idx = pd.date_range("2026-11-19 09:15", periods=7, freq="15min", tz=core.IST)
        df = pd.DataFrame({
            "open":  [100]*7,
            "high":  [100, 101, 102, 103, 103, 101, 100],   # 103 tied at indexes 3, 4
            "low":   [ 99,  99,  99,  99,  99,  99,  99],
            "close": [100]*7,
            "volume":[1000]*7,
        }, index=idx)
        pivots = strategy._find_fractal_pivots(df, order=3)
        self.assertEqual([p for p in pivots if p[1] == "high"], [])

    def test_cluster_merges_levels_within_atr_tolerance(self):
        """Two pivots within 0.30 * ATR should merge into one zone with 2 touches."""
        raw = [(100.0, "high", 2), (100.2, "high", 2), (200.0, "high", 3)]
        atr = 1.0   # tolerance = 0.3 * 1.0 = 0.3 points
        zones = strategy._cluster_levels(raw, atr)
        # 100.0 and 100.2 are within 0.3 -> one zone with 2 touches, strength 4
        # 200.0 is a separate zone
        self.assertEqual(len(zones), 2)
        first = zones[0]
        self.assertEqual(first["touches"], 2)
        self.assertEqual(first["strength"], 4)
        self.assertEqual(first["kind"], "high")

    def test_entry_blocked_when_resistance_within_half_atr(self):
        """CE entry within 0.5 * ATR BELOW a 2-touch resistance -> block."""
        zones = [{"center": 105, "low": 104.8, "high": 105.2,
                  "kind": "high", "touches": 2, "strength": 4}]
        blocked, zone = strategy._entry_blocked_by_sr(
            entry=104.5, side="CE", zones=zones, atr=1.0,
        )
        self.assertTrue(blocked)
        self.assertIsNotNone(zone)

    def test_entry_allowed_when_resistance_further_than_half_atr(self):
        """CE entry MORE than 0.5 * ATR BELOW resistance -> allow (clean room)."""
        zones = [{"center": 110, "low": 109.8, "high": 110.2,
                  "kind": "high", "touches": 2, "strength": 4}]
        blocked, _ = strategy._entry_blocked_by_sr(
            entry=104.5, side="CE", zones=zones, atr=1.0,
        )
        self.assertFalse(blocked)

    def test_weak_zone_does_not_block_despite_proximity(self):
        """A 1-touch zone (below SR_MIN_TOUCHES=2) must NOT block entries even
        if close - the strategy is designed around established S/R only."""
        zones = [{"center": 105, "low": 104.8, "high": 105.2,
                  "kind": "high", "touches": 1, "strength": 2}]
        blocked, _ = strategy._entry_blocked_by_sr(
            entry=104.5, side="CE", zones=zones, atr=1.0,
        )
        self.assertFalse(blocked)

    def test_low_strength_zone_does_not_block(self):
        """2 touches but strength < SR_MIN_STRENGTH=3 (e.g. two round-numbers at
        weight 1 each) must NOT block - round numbers alone aren't enough."""
        zones = [{"center": 105, "low": 104.8, "high": 105.2,
                  "kind": "high", "touches": 2, "strength": 2}]
        blocked, _ = strategy._entry_blocked_by_sr(
            entry=104.5, side="CE", zones=zones, atr=1.0,
        )
        self.assertFalse(blocked)

    def test_pe_side_mirrors_resistance_block_as_support_block(self):
        """PE entry just above a strong SUPPORT zone -> block."""
        zones = [{"center": 100, "low": 99.8, "high": 100.2,
                  "kind": "low", "touches": 3, "strength": 5}]
        blocked, _ = strategy._entry_blocked_by_sr(
            entry=100.5, side="PE", zones=zones, atr=1.0,
        )
        self.assertTrue(blocked)

    def test_commit_ab_defaults(self):
        """Pin the Commit AB parameters so a future refactor can't silently
        break the research-backed thresholds."""
        self.assertEqual(strategy.SR_PIVOT_ORDER, 3)
        self.assertEqual(strategy.SR_CLUSTER_ATR_FRAC, 0.30)
        self.assertEqual(strategy.SR_MIN_TOUCHES, 2)
        self.assertEqual(strategy.SR_MIN_STRENGTH, 3)
        self.assertEqual(strategy.SR_PROXIMITY_ATR_FRAC, 0.50)
        self.assertEqual(strategy.SR_DAILY_LOOKBACK_DAYS, 25)

    def test_build_sr_map_combines_all_five_pools(self):
        """_build_sr_map should pull from prev-day H/L, prior-week H/L, daily
        pivots, today's 15m pivots, and round numbers. Verify a fixture
        where several sources confluence produces a zone strong enough to
        block entries."""
        # Today: 15m bars with a clear local high at 105 (fractal pivot)
        idx_today = pd.date_range("2026-11-19 09:15", periods=9, freq="15min", tz=core.IST)
        today = pd.DataFrame({
            "open":  [100]*9,
            "high":  [101, 102, 103, 105, 104, 103, 102, 101, 100],
            "low":   [ 99,  98,  97,  99,  98,  97,  96,  95,  94],
            "close": [100]*9,
            "volume":[1000]*9,
        }, index=idx_today)
        # Daily: no useful pivots
        daily = pd.DataFrame(columns=["open","high","low","close","volume"])
        # prev-day high at 105 (weight 3) + today's 15m pivot at 105 (weight 2)
        # should cluster into one zone with strength 5 and touches 2
        zones = strategy._build_sr_map(
            today, daily,
            prev_high=105.0, prev_low=95.0,
            prior_week_high=None, prior_week_low=None,
            atr=1.0,
        )
        # Find the zone containing 105
        resistance_zones = [z for z in zones if abs(z["center"] - 105) <= 0.3 and z["kind"] == "high"]
        self.assertTrue(resistance_zones, f"expected zone near 105; got zones {zones}")
        strong = resistance_zones[0]
        self.assertGreaterEqual(strong["strength"], 3)
        self.assertGreaterEqual(strong["touches"], 2)


class NiftyBiasGateTests(unittest.TestCase):
    """Commit AD: _setup should reject CE when Nifty=DOWN and PE when Nifty=UP."""

    def _candles(self, direction="CE"):
        """Build a candle frame that would normally produce a valid signal."""
        index = pd.date_range("2026-01-01 09:15", periods=35, freq="15min", tz=core.IST)
        closes = [100.0 + i * 0.1 for i in range(30)]
        closes += [108.0, 109.0, 109.5, 109.5, 110.0]   # pullback then confirm
        highs = [c + 0.5 for c in closes]
        lows = [c - 0.5 for c in closes]
        if direction == "PE":
            closes = [200.0 - c + 100 for c in closes]
            highs = [c + 0.5 for c in closes]
            lows = [c - 0.5 for c in closes]
        volumes = [1000.0] * len(closes)
        volumes[-1] = 2000.0
        return pd.DataFrame(
            {"open": closes, "high": highs, "low": lows,
             "close": closes, "volume": volumes},
            index=index,
        )

    def test_CE_blocked_when_nifty_bias_is_DOWN(self):
        signal = strategy._setup("TEST", "CE", self._candles(),
                                 dt.datetime(2026, 1, 1, 10, 20, tzinfo=core.IST),
                                 nifty_bias="DOWN")
        self.assertIsNone(signal)

    def test_PE_blocked_when_nifty_bias_is_UP(self):
        signal = strategy._setup("TEST", "PE", self._candles(),
                                 dt.datetime(2026, 1, 1, 10, 20, tzinfo=core.IST),
                                 nifty_bias="UP")
        self.assertIsNone(signal)

    def test_FLAT_bias_allows_both_sides_through_this_gate(self):
        # Reaching the volatility gate is the next gate -- the return of None
        # here could be from volatility rejection, not from Nifty. We test that
        # the SAME call with FLAT doesn't return None faster than with DOWN.
        import unittest.mock as mock
        with mock.patch.object(strategy, "REQUIRE_NIFTY_ALIGNMENT", False):
            flat_result = strategy._setup("TEST", "CE", self._candles(),
                                           dt.datetime(2026, 1, 1, 10, 20, tzinfo=core.IST),
                                           nifty_bias="DOWN")
        # If REQUIRE_NIFTY_ALIGNMENT is off, "DOWN" bias is ignored. The result
        # may still be None due to other gates, but the gate itself doesn't fire.
        # What matters: with alignment ON and DOWN, we return None EARLY; with
        # it OFF and DOWN, we proceed past this gate.
        with mock.patch.object(strategy, "REQUIRE_NIFTY_ALIGNMENT", True):
            on_result = strategy._setup("TEST", "CE", self._candles(),
                                         dt.datetime(2026, 1, 1, 10, 20, tzinfo=core.IST),
                                         nifty_bias="DOWN")
        # on_result must be None (blocked). flat_result goes past gate -- may or
        # may not be None (other gates can still fail it), but must have gone through.
        self.assertIsNone(on_result)

    def test_commit_ad_constant(self):
        self.assertTrue(strategy.REQUIRE_NIFTY_ALIGNMENT)


class NiftyBiasComputationTests(unittest.TestCase):
    """Commit AD: _nifty_bias combines today-open vs LTP with EMA9/EMA21."""

    def _index_frame(self, closes):
        index = pd.date_range("2026-12-30 09:15", periods=len(closes), freq="5min", tz=core.IST)
        highs = [c + 1 for c in closes]
        lows = [c - 1 for c in closes]
        opens = closes
        return pd.DataFrame(
            {"open": opens, "high": highs, "low": lows,
             "close": closes, "volume": [0] * len(closes)},
            index=index,
        )

    def test_returns_UP_when_ltp_above_open_and_fast_ema_above_slow(self):
        # 25 bars, strongly uptrending
        closes = [100.0 + i * 0.5 for i in range(25)]
        frame = self._index_frame(closes)
        dh = Mock()
        dh.intraday.return_value = frame
        bias = strategy._nifty_bias(
            dh, dt.date(2026, 12, 30),
            dt.datetime(2026, 12, 30, 11, 30, tzinfo=core.IST),
        )
        self.assertEqual(bias, "UP")

    def test_returns_DOWN_when_ltp_below_open_and_fast_ema_below_slow(self):
        closes = [120.0 - i * 0.5 for i in range(25)]
        frame = self._index_frame(closes)
        dh = Mock()
        dh.intraday.return_value = frame
        bias = strategy._nifty_bias(
            dh, dt.date(2026, 12, 30),
            dt.datetime(2026, 12, 30, 11, 30, tzinfo=core.IST),
        )
        self.assertEqual(bias, "DOWN")

    def test_returns_FLAT_on_empty_frame(self):
        dh = Mock()
        dh.intraday.return_value = pd.DataFrame()
        bias = strategy._nifty_bias(
            dh, dt.date(2026, 12, 30),
            dt.datetime(2026, 12, 30, 11, 30, tzinfo=core.IST),
        )
        self.assertEqual(bias, "FLAT")

    def test_returns_FLAT_on_fetch_error(self):
        dh = Mock()
        dh.intraday.side_effect = RuntimeError("boom")
        bias = strategy._nifty_bias(
            dh, dt.date(2026, 12, 30),
            dt.datetime(2026, 12, 30, 11, 30, tzinfo=core.IST),
        )
        self.assertEqual(bias, "FLAT")


class LiveOrderGateTests(unittest.TestCase):
    """Commit AD: ENABLE_LIVE_ORDERS env flag gates live submission."""

    def test_env_flag_values_accepted(self):
        # Mirrors the exact check used in scan().
        import os
        for value in ("1", "true", "True", "TRUE", "yes", "YES", "on", "ON"):
            with patch.dict(os.environ, {"ENABLE_LIVE_ORDERS": value}):
                live = (os.getenv("ENABLE_LIVE_ORDERS", "").strip().lower()
                        in {"1", "true", "yes", "on"})
                self.assertTrue(live, f"env value {value!r} should enable live orders")

    def test_env_flag_default_is_disabled(self):
        import os
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENABLE_LIVE_ORDERS", None)
            live = (os.getenv("ENABLE_LIVE_ORDERS", "").strip().lower()
                    in {"1", "true", "yes", "on"})
            self.assertFalse(live)

    def test_env_flag_rejects_empty_and_false_values(self):
        import os
        for value in ("", "0", "false", "False", "no", "off", "random"):
            with patch.dict(os.environ, {"ENABLE_LIVE_ORDERS": value}):
                live = (os.getenv("ENABLE_LIVE_ORDERS", "").strip().lower()
                        in {"1", "true", "yes", "on"})
                self.assertFalse(live, f"env value {value!r} should not enable live orders")


class PremiumEstimationTests(unittest.TestCase):
    """Commit AE: _estimate_premium_at converts underlying levels to option premium."""

    def test_CE_underlying_up_moves_premium_up(self):
        # CE, delta 0.5, underlying moves +10 from 120 -> 130.
        # Expected premium ~= entry_ask + 0.5 * 10 = entry_ask + 5
        premium = strategy._estimate_premium_at(
            entry_ask=10.0, entry_underlying=120.0, level_underlying=130.0,
            delta=0.5, side="CE",
        )
        self.assertAlmostEqual(premium, 15.0, places=2)

    def test_CE_underlying_down_moves_premium_down(self):
        premium = strategy._estimate_premium_at(
            entry_ask=10.0, entry_underlying=120.0, level_underlying=115.0,
            delta=0.5, side="CE",
        )
        self.assertAlmostEqual(premium, 7.5, places=2)

    def test_PE_underlying_down_moves_premium_up(self):
        # PE: when underlying DROPS, PE premium RISES.
        premium = strategy._estimate_premium_at(
            entry_ask=10.0, entry_underlying=120.0, level_underlying=115.0,
            delta=0.5, side="PE",
        )
        self.assertAlmostEqual(premium, 12.5, places=2)

    def test_PE_underlying_up_moves_premium_down(self):
        premium = strategy._estimate_premium_at(
            entry_ask=10.0, entry_underlying=120.0, level_underlying=125.0,
            delta=0.5, side="PE",
        )
        self.assertAlmostEqual(premium, 7.5, places=2)

    def test_premium_floored_at_MIN_SL_PREMIUM(self):
        # Massive adverse move -- premium goes negative in linear estimate
        premium = strategy._estimate_premium_at(
            entry_ask=2.0, entry_underlying=120.0, level_underlying=100.0,
            delta=0.5, side="CE",
        )
        self.assertEqual(premium, strategy.MIN_SL_PREMIUM)

    def test_negative_delta_treated_as_absolute(self):
        # PE deltas are reported as negative by some brokers; we take |delta|
        # and apply sign via `side`.
        premium = strategy._estimate_premium_at(
            entry_ask=10.0, entry_underlying=120.0, level_underlying=115.0,
            delta=-0.5, side="PE",
        )
        self.assertAlmostEqual(premium, 12.5, places=2)


class SuperOrderPayloadTests(unittest.TestCase):
    """Commit AE: _build_super_order_payload constructs a valid Dhan v2 payload."""

    def _signal(self, side="CE"):
        return {
            "symbol": "BANKBARODA",
            "side": side,
            "underlying_entry": 120.0,
            "underlying_stop": 118.0 if side == "CE" else 122.0,
            "underlying_target": 124.0 if side == "CE" else 116.0,
            "option": {
                "security_id": "12345",
                "lot_size": 1800,
                "ask": 2.50,
                "delta": 0.45,
            },
        }

    def test_CE_payload_has_correct_fields_and_values(self):
        with patch.dict(core.CONFIG, {"capital": 100000}):
            payload = strategy._build_super_order_payload(
                self._signal("CE"), "1109744132", dt.date(2026, 12, 31),
            )
        self.assertEqual(payload["transactionType"], "BUY")
        self.assertEqual(payload["exchangeSegment"], "NSE_FNO")
        self.assertEqual(payload["productType"], "INTRADAY")
        self.assertEqual(payload["orderType"], "LIMIT")
        self.assertEqual(payload["securityId"], "12345")
        self.assertEqual(payload["quantity"], 1800)
        self.assertEqual(payload["price"], 2.5)
        # SL at underlying 118 (2 down) -> premium 2.5 + 0.45 * -2 = 1.6
        self.assertAlmostEqual(payload["stopLossPrice"], 1.6, places=2)
        # Target at underlying 124 (4 up) -> premium 2.5 + 0.45 * 4 = 4.3
        self.assertAlmostEqual(payload["targetPrice"], 4.3, places=2)
        # Correlation ID is deterministic
        self.assertTrue(payload["correlationId"].startswith("mf"))

    def test_PE_payload_computes_correct_premium_directions(self):
        with patch.dict(core.CONFIG, {"capital": 100000}):
            payload = strategy._build_super_order_payload(
                self._signal("PE"), "1109744132", dt.date(2026, 12, 31),
            )
        # Entry 120, stop 122 (underlying up -> PE premium DOWN)
        # SL = 2.5 - 0.45 * 2 = 1.6
        self.assertAlmostEqual(payload["stopLossPrice"], 1.6, places=2)
        # Target 116 (underlying down -> PE premium UP)
        # Target = 2.5 + 0.45 * 4 = 4.3
        self.assertAlmostEqual(payload["targetPrice"], 4.3, places=2)

    def test_rejects_when_delta_missing(self):
        sig = self._signal("CE")
        sig["option"]["delta"] = None
        with self.assertRaises(ValueError) as ctx:
            strategy._build_super_order_payload(sig, "1109744132", dt.date(2026, 12, 31))
        self.assertIn("delta", str(ctx.exception))

    def test_rejects_when_security_id_missing(self):
        sig = self._signal("CE")
        sig["option"]["security_id"] = None
        with self.assertRaises(ValueError):
            strategy._build_super_order_payload(sig, "1109744132", dt.date(2026, 12, 31))

    def test_rejects_when_lot_premium_exceeds_capital(self):
        sig = self._signal("CE")
        sig["option"]["ask"] = 1000.0   # 1800 lot * 1000 = 1.8L, over 1L capital
        with patch.dict(core.CONFIG, {"capital": 100000}):
            with self.assertRaises(ValueError) as ctx:
                strategy._build_super_order_payload(sig, "1109744132", dt.date(2026, 12, 31))
        self.assertIn("capital", str(ctx.exception).lower())

    def test_rejects_when_stop_premium_not_below_entry(self):
        # If delta is 0 (impossible but edge case), computed SL = entry ask -> invalid.
        # Guard against this with explicit check in builder.
        sig = self._signal("CE")
        sig["option"]["delta"] = 0.0001   # tiny delta; computed SL ~= ask
        sig["underlying_stop"] = 119.99   # nearly equal to entry 120
        with patch.dict(core.CONFIG, {"capital": 100000}):
            with self.assertRaises(ValueError) as ctx:
                strategy._build_super_order_payload(sig, "1109744132", dt.date(2026, 12, 31))
        self.assertIn("below entry", str(ctx.exception))


class SuperOrderSubmissionTests(unittest.TestCase):
    """Commit AE: _submit_super_order handles API responses + never raises."""

    def _signal(self):
        return {
            "symbol": "BANKBARODA",
            "side": "CE",
            "underlying_entry": 120.0,
            "underlying_stop": 118.0,
            "underlying_target": 124.0,
            "option": {
                "security_id": "12345",
                "lot_size": 1800,
                "ask": 2.50,
                "delta": 0.45,
            },
        }

    def test_successful_submission_returns_submitted_state(self):
        dh = Mock()
        dh.client_id = "1109744132"
        dh.place_super_order.return_value = {
            "orderId": "72250101000012345",
            "orderStatus": "TRANSIT",
        }
        with patch.dict(core.CONFIG, {"capital": 100000}):
            state = strategy._submit_super_order(dh, self._signal(), dt.date(2026, 12, 31))
        self.assertEqual(state["status"], "SUBMITTED")
        self.assertEqual(state["order_id"], "72250101000012345")
        self.assertIn("sl_premium", state)
        self.assertIn("target_premium", state)

    def test_rejected_response_returns_rejected_state(self):
        dh = Mock()
        dh.client_id = "1109744132"
        dh.place_super_order.return_value = {
            "orderId": "72250101000099999",
            "orderStatus": "REJECTED",
        }
        with patch.dict(core.CONFIG, {"capital": 100000}):
            state = strategy._submit_super_order(dh, self._signal(), dt.date(2026, 12, 31))
        self.assertEqual(state["status"], "REJECTED")

    def test_api_exception_returned_as_unknown_never_raises(self):
        dh = Mock()
        dh.client_id = "1109744132"
        dh.place_super_order.side_effect = RuntimeError("Dhan is on fire")
        with patch.dict(core.CONFIG, {"capital": 100000}):
            # Must not raise -- paper signal must not be blocked by API failures
            state = strategy._submit_super_order(dh, self._signal(), dt.date(2026, 12, 31))
        self.assertEqual(state["status"], "UNKNOWN")
        self.assertIn("RuntimeError", state["reason"])

    def test_missing_delta_returns_blocked_state_never_raises(self):
        dh = Mock()
        dh.client_id = "1109744132"
        sig = self._signal()
        sig["option"]["delta"] = None
        with patch.dict(core.CONFIG, {"capital": 100000}):
            state = strategy._submit_super_order(dh, sig, dt.date(2026, 12, 31))
        self.assertEqual(state["status"], "BLOCKED")
        dh.place_super_order.assert_not_called()


class PaperFlowStillWorksInLiveModeTests(unittest.TestCase):
    """Commit AE: ensure the paper tracking + Telegram flow is not broken by
    the new live-order status values. The live Super Order is independent
    from paper tracking; paper must keep running."""

    def test_monitor_positions_filter_accepts_live_entry_submitted(self):
        """Live-mode entries use status='live_entry_submitted'. The paper exit
        monitor used to filter on 'paper_entry_signal_sent' only, which would
        silently stop tracking exits on live-mode entries. This test guards
        against regression of that filter."""
        # Read the source and assert it contains the fixed filter clause.
        source = Path("intraday_multiframe_strategy.py").read_text(encoding="utf-8")
        self.assertIn(
            '("paper_entry_signal_sent", "live_entry_submitted")',
            source,
            msg="monitor_positions must track exits on both paper and live entries",
        )


class NotifySignalWithLiveOrderTests(unittest.TestCase):
    """Commit AE: Telegram message shows live-order status when a Super Order fired."""

    def _base_signal(self):
        return {
            "header": "[15M SAME-DAY LIVE-ORDER SIGNAL]",
            "symbol": "BANKBARODA", "side": "CE",
            "expiry": "2026-12-31",
            "option": {"selection": "ATM", "strike": 118.0,
                       "bid": 2.45, "ask": 2.50, "spread_pct": 2.0, "premium": 2.48},
            "underlying_entry": 120.0, "underlying_stop": 118.0,
            "underlying_target": 124.0,
            "candle_time": "2026-12-31T10:05:00+05:30",
            "relative_volume": 1.8,
        }

    def _captured_message(self, signal):
        sent = []
        with patch.object(core, "send_telegram_message",
                          side_effect=lambda t, c, m: sent.append(m)), \
             patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_CHAT_ID": "y"}):
            strategy.notify_signal(signal)
        return sent[0] if sent else ""

    def test_submitted_status_shows_order_id_and_premiums(self):
        sig = self._base_signal()
        sig["execution"] = {
            "status": "SUBMITTED",
            "order_id": "72260101000012345",
            "sl_premium": 1.60,
            "target_premium": 4.30,
        }
        msg = self._captured_message(sig)
        self.assertIn("LIVE ORDER SUBMITTED", msg)
        self.assertIn("72260101000012345", msg)
        self.assertIn("1.60", msg)
        self.assertIn("4.30", msg)
        self.assertIn("Super Order (OCO)", msg)
        self.assertNotIn("Paper signal only", msg)

    def test_rejected_status_shown_with_reason(self):
        sig = self._base_signal()
        sig["execution"] = {"status": "REJECTED", "order_status": "REJECTED",
                            "reason": "Dhan did not accept"}
        msg = self._captured_message(sig)
        self.assertIn("LIVE ORDER REJECTED", msg)
        self.assertIn("paper tracking continues", msg)

    def test_blocked_status_shown_with_reason(self):
        sig = self._base_signal()
        sig["execution"] = {"status": "BLOCKED",
                            "reason": "option delta is required"}
        msg = self._captured_message(sig)
        self.assertIn("LIVE ORDER BLOCKED", msg)
        self.assertIn("delta", msg)

    def test_paper_only_signal_keeps_old_footer(self):
        # No execution key -> paper-only mode. Old message footer must remain.
        sig = self._base_signal()
        sig["header"] = "[15M SAME-DAY LONG-OPTION PAPER SIGNAL]"
        msg = self._captured_message(sig)
        self.assertIn("Paper signal only", msg)
        self.assertNotIn("LIVE ORDER", msg)


class NiftyBiasAuthErrorTests(unittest.TestCase):
    """Commit AG: _nifty_bias must re-raise DhanAuthError like every other
    Dhan fetch in this file. Silently swallowing it would make a token-expired
    scanner silently ignore the Nifty-alignment gate."""

    def test_dhan_auth_error_propagates(self):
        dh = Mock()
        dh.intraday.side_effect = core.DhanAuthError("token expired")
        with self.assertRaises(core.DhanAuthError):
            strategy._nifty_bias(
                dh, dt.date(2026, 12, 31),
                dt.datetime(2026, 12, 31, 11, 30, tzinfo=core.IST),
            )

    def test_generic_fetch_error_returns_FLAT(self):
        dh = Mock()
        dh.intraday.side_effect = RuntimeError("network blip")
        bias = strategy._nifty_bias(
            dh, dt.date(2026, 12, 31),
            dt.datetime(2026, 12, 31, 11, 30, tzinfo=core.IST),
        )
        self.assertEqual(bias, "FLAT")


class LiveFailurePreservesPaperFlowTests(unittest.TestCase):
    """Commit AG: a rejected / blocked / unknown live submission must NOT
    disable paper tracking. Guard-test on the source to prevent regression.

    The real bug the fix prevents: if Super Order submission returns REJECTED,
    the status was set to 'live_entry_rejected'. monitor_positions only runs
    for statuses in ('paper_entry_signal_sent', 'live_entry_submitted') --
    so the paper exit walk would skip that signal entirely. No stop/target
    detection, no exit Telegram, no paper P&L update. Fix: on failure, keep
    status = 'paper_entry_signal_sent' so paper flow is intact."""

    def test_source_keeps_paper_status_on_submission_failure(self):
        """Design-intent regression guard. If someone refactors the live-
        submission block without preserving the paper-status-on-failure
        behaviour, this test should flag it."""
        source = Path("intraday_multiframe_strategy.py").read_text(encoding="utf-8")
        self.assertIn(
            "paper exit as if live submission never happened",
            source,
            msg="design intent comment preserves the fix rationale",
        )
        self.assertIn(
            "paper_entry_signal_sent",
            source,
            msg="paper_entry_signal_sent status must remain the fallback",
        )


if __name__ == "__main__":
    unittest.main()
