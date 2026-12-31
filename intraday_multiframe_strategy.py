"""Paper-only daily/hourly trend filter with completed 15-minute option entries."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import sys

import pandas as pd

import breakout_scanner as core


STRATEGY = "daily_hourly_15m"
ENTRY_CUTOFF = dt.time(14, 0)
FORCED_EXIT = dt.time(15, 15)
MAX_SIGNALS_PER_DAY = 4
MAX_OPTION_CANDIDATES = 12
MAX_OPTION_SPREAD_PCT = 3.0
OPTION_MIN_PREMIUM = 2.0
OPTION_MIN_OI = 1000
OPTION_MIN_DELTA = 0.25
OPTION_MIN_DTE_DAYS = 5
OPTION_REQUIRE_BID = True
# Exit the option if its live mid-price has dropped below PREMIUM_STOP_FRAC of the
# entry mid. Caps the gamma / vega bleed when the underlying wanders without hitting
# the stop level. Independent of the underlying-stop and underlying-target rules.
PREMIUM_STOP_FRAC = 0.60
RISK_REWARD = 2.0
PULLBACK_ATR = 0.35
# Commit X: volatility gate. Nov 19 UNIONBANK CE lost Rs2,079 because the
# underlying moved only +0.21 pts after fire (ATR15 ~= 0.4, ratio ~= 0.2%)
# while the option premium bled theta. Same symbol Nov 20 moved +5.54 pts
# and the same setup won Rs11,372. The deciding factor was 15-min volatility.
# Block fires where ATR15 is below this fraction of underlying close - keeps
# only setups with enough intrabar movement to overcome premium decay.
MIN_ATR15_FRAC_OF_CLOSE = 0.0015    # 0.15% of close - roughly 2x typical
                                     # option mid-to-ask spread at ATM

# Commit AB: multi-timeframe S/R rejection gate. Dec 5-16 2026 showed a 23%
# win rate on 15m across 30 trades (7W / 23L, net -Rs49,940). Pattern across
# losers: entry fired within 0.2-0.4 ATR of a tested resistance (CE) or
# support (PE) and market rejected. Research sources (LuxAlgo, fintech-
# algorithms, ICT): quantify S/R using fractal pivots clustered in volatility-
# adjusted bands, require >= 2 touches for "established", block entries
# within proximity of any strong zone in the trade direction.
SR_PIVOT_ORDER = 3                   # fractal: N bars left + N right (N=3 standard for 15m)
SR_CLUSTER_ATR_FRAC = 0.30           # merge pivots within 0.30 * ATR into one zone
SR_MIN_TOUCHES = 2                   # zone must have >= this many pivot touches
SR_MIN_STRENGTH = 3                  # total weighted strength to count as "strong"
SR_PROXIMITY_ATR_FRAC = 0.50         # block entry within this * ATR of next strong zone
SR_DAILY_LOOKBACK_DAYS = 25          # daily pivots sourced from this window

# Commit AD: Nifty-bias alignment gate. Post-AB data (Dec 19-31 2026): CE
# scored 20% WR (1W/4L, net -Rs3,231) vs PE at 56% WR (9W/7L, net +Rs15,439)
# during a PE-dominant regime. All CE losses were time-exits (not stops) --
# setups fired into weak uptrends without conviction. Reject CE when Nifty
# daily is biased DOWN, reject PE when Nifty is biased UP. FLAT = allow both.
REQUIRE_NIFTY_ALIGNMENT = True

_hourly_cache: dict[tuple[str, int], tuple[pd.Timestamp, pd.DataFrame]] = {}
# Commit AB: daily bars cached per (sid, session date) - fetched once per
# session per symbol, reused across the 4 daily scan cycles.
_daily_sr_cache: dict[tuple[int, str], pd.DataFrame] = {}


def _completed(frame: pd.DataFrame, interval: int, now: dt.datetime) -> pd.DataFrame:
    if frame.empty:
        return frame
    close_through = (
        pd.Timestamp(now).floor(f"{interval}min")
        - dt.timedelta(minutes=interval)
    )
    return frame.loc[frame.index <= close_through]


def _nifty_bias(dh, day: dt.date, now: dt.datetime) -> str:
    """Commit AD: lightweight Nifty daily bias using 5-min bars.
    Returns 'UP' / 'DOWN' / 'FLAT'. On any NON-auth fetch error returns 'FLAT'
    so the 15m scanner degrades to not-blocking rather than halting entirely.
    DhanAuthError is re-raised so the main loop can handle token expiry
    consistently with the rest of this module."""
    try:
        start = dt.datetime.combine(day - dt.timedelta(days=4), dt.time(9, 15), core.IST)
        n5 = dh.intraday(core.NIFTY_ID, start, now,
                         seg="IDX_I", inst="INDEX", interval=5)
    except core.DhanAuthError:
        raise
    except Exception:  # noqa: BLE001
        return "FLAT"
    if n5 is None or n5.empty or len(n5) < 22:
        return "FLAT"
    today = n5[n5.index.date == day]
    if today.empty:
        return "FLAT"
    try:
        today_open = float(today["open"].iloc[0])
        ltp = float(n5["close"].iloc[-1])
        e9 = float(core.ema(n5["close"], 9).iloc[-1])
        e21 = float(core.ema(n5["close"], 21).iloc[-1])
    except (ValueError, TypeError, KeyError, IndexError):
        return "FLAT"
    if ltp > today_open and e9 > e21:
        return "UP"
    if ltp < today_open and e9 < e21:
        return "DOWN"
    return "FLAT"


def _trend_side(daily: dict, hourly: pd.DataFrame, now: dt.datetime) -> str | None:
    daily_ema20 = daily.get("ema20")
    daily_ema50 = daily.get("ema50")
    hourly = _completed(hourly, 60, now)
    if daily_ema20 is None or daily_ema50 is None or len(hourly) < 50:
        return None
    closes = hourly["close"].astype(float)
    ema20 = core.ema(closes, 20)
    ema50 = core.ema(closes, 50)
    slope = float(ema20.iloc[-1] - ema20.iloc[-6])
    if daily_ema20 > daily_ema50 and ema20.iloc[-1] > ema50.iloc[-1] and slope > 0:
        return "CE"
    if daily_ema20 < daily_ema50 and ema20.iloc[-1] < ema50.iloc[-1] and slope < 0:
        return "PE"
    return None


def _find_fractal_pivots(bars: pd.DataFrame, order: int = SR_PIVOT_ORDER
                          ) -> list[tuple[float, str]]:
    """Commit AB: Williams-fractal pivot detection. A bar is a pivot HIGH if its
    high is strictly greater than the highs of the `order` bars on either side;
    pivot LOW is the mirror. Returns list of (price, 'high'|'low') for every
    pivot CONFIRMED in `bars` (i.e. excludes the final `order` bars which
    can't yet be confirmed one way or the other). order=3 is standard for 15m
    bars per fractal-pivot literature (TA-Lib issue #371)."""
    if bars is None or bars.empty or len(bars) < 2 * order + 1:
        return []
    highs = bars["high"].astype(float).to_numpy()
    lows = bars["low"].astype(float).to_numpy()
    pivots: list[tuple[float, str]] = []
    for i in range(order, len(bars) - order):
        left_hi = highs[i - order:i]
        right_hi = highs[i + 1:i + order + 1]
        if highs[i] > left_hi.max() and highs[i] > right_hi.max():
            pivots.append((float(highs[i]), "high"))
        left_lo = lows[i - order:i]
        right_lo = lows[i + 1:i + order + 1]
        if lows[i] < left_lo.min() and lows[i] < right_lo.min():
            pivots.append((float(lows[i]), "low"))
    return pivots


def _cluster_levels(raw_levels: list[tuple[float, str, int]], atr: float,
                     tolerance_frac: float = SR_CLUSTER_ATR_FRAC) -> list[dict]:
    """Commit AB: cluster raw (price, kind, weight) tuples into zones within
    `tolerance_frac * atr` of each other. Returns zone dicts with keys:
      center     - mean price of contributing levels
      low / high - zone edges (center +/- half-tolerance)
      kind       - 'high' (resistance) or 'low' (support) - majority wins
      touches    - count of raw levels in the zone
      strength   - sum of weights of contributing levels

    Clustering tolerance is volatility-adjusted (fraction of ATR) per
    fintech-algorithms docs: 'Clustering in basis points rather than absolute
    price is what makes the result meaningful across instruments.'"""
    if not raw_levels or atr <= 0:
        return []
    tolerance = tolerance_frac * atr
    sorted_levels = sorted(raw_levels, key=lambda x: x[0])
    zones: list[dict] = []
    current = [sorted_levels[0]]
    for lvl in sorted_levels[1:]:
        if lvl[0] - current[0][0] <= tolerance:
            current.append(lvl)
        else:
            zones.append(_make_zone(current, tolerance))
            current = [lvl]
    zones.append(_make_zone(current, tolerance))
    return zones


def _make_zone(members: list[tuple[float, str, int]], tolerance: float) -> dict:
    prices = [m[0] for m in members]
    kinds = [m[1] for m in members]
    weights = [m[2] for m in members]
    center = sum(prices) / len(prices)
    high_count = kinds.count("high")
    low_count = kinds.count("low")
    kind = "high" if high_count >= low_count else "low"
    return {
        "center": round(center, 4),
        "low": round(center - tolerance / 2, 4),
        "high": round(center + tolerance / 2, 4),
        "kind": kind,
        "touches": len(members),
        "strength": sum(weights),
    }


def _build_sr_map(today_bars: pd.DataFrame, daily_bars: pd.DataFrame | None,
                   prev_high: float | None, prev_low: float | None,
                   prior_week_high: float | None, prior_week_low: float | None,
                   atr: float) -> list[dict]:
    """Commit AB: assemble raw S/R levels from 5 pools weighted by source
    quality (research: ICT/SMC + fintech-algorithms), cluster into zones.

      Weight 3: prev-day H/L (psychological + intraday anchor, visited ~70% of days)
      Weight 2: prior-week H/L (weekly swing pivots)
      Weight 2: daily swing pivots over last ~25 sessions (fractal N=3)
      Weight 2: today's 15-min pivots (tactical rejections)
      Weight 1: nearest round numbers (psychological magnet)

    A zone's total strength is the sum of weights of levels in it. A zone
    with >= SR_MIN_TOUCHES pivots AND >= SR_MIN_STRENGTH weight = 'strong'."""
    raw: list[tuple[float, str, int]] = []
    # Pool 1: prev-day H/L (weight 3)
    if prev_high is not None:
        raw.append((float(prev_high), "high", 3))
    if prev_low is not None:
        raw.append((float(prev_low), "low", 3))
    # Pool 2: prior-week H/L (weight 2)
    if prior_week_high is not None:
        raw.append((float(prior_week_high), "high", 2))
    if prior_week_low is not None:
        raw.append((float(prior_week_low), "low", 2))
    # Pool 3: daily swing pivots from the last ~25 sessions (weight 2)
    if daily_bars is not None and not daily_bars.empty:
        for price, kind in _find_fractal_pivots(daily_bars, order=SR_PIVOT_ORDER):
            raw.append((price, kind, 2))
    # Pool 4: today's 15-min swing pivots (weight 2 per touch)
    if today_bars is not None and not today_bars.empty:
        for price, kind in _find_fractal_pivots(today_bars, order=SR_PIVOT_ORDER):
            raw.append((price, kind, 2))
    # Pool 5: nearest round numbers (weight 1 each)
    if today_bars is not None and not today_bars.empty:
        ref_price = float(today_bars["close"].iloc[-1])
        rn_above, rn_below = _nearest_round_numbers(ref_price)
        raw.append((rn_above, "high", 1))
        raw.append((rn_below, "low", 1))
    return _cluster_levels(raw, atr)


def _entry_blocked_by_sr(entry: float, side: str, zones: list[dict],
                          atr: float,
                          proximity_frac: float = SR_PROXIMITY_ATR_FRAC,
                          min_touches: int = SR_MIN_TOUCHES,
                          min_strength: int = SR_MIN_STRENGTH) -> tuple[bool, dict | None]:
    """Commit AB: return (True, blocking_zone) if entry is within
    proximity_frac * atr of a strong zone in the trade direction.
    'Strong' = touches >= min_touches AND strength >= min_strength.

    For CE: block if nearest strong RESISTANCE zone above entry is too close.
    For PE: block if nearest strong SUPPORT zone below entry is too close."""
    if not zones or atr <= 0:
        return False, None
    proximity = proximity_frac * atr
    if side == "CE":
        candidates = [z for z in zones
                      if z["kind"] == "high"
                      and z["touches"] >= min_touches
                      and z["strength"] >= min_strength
                      and z["low"] > entry]
        if not candidates:
            return False, None
        nearest = min(candidates, key=lambda z: z["low"] - entry)
        if (nearest["low"] - entry) < proximity:
            return True, nearest
    else:  # PE
        candidates = [z for z in zones
                      if z["kind"] == "low"
                      and z["touches"] >= min_touches
                      and z["strength"] >= min_strength
                      and z["high"] < entry]
        if not candidates:
            return False, None
        nearest = min(candidates, key=lambda z: entry - z["high"])
        if (entry - nearest["high"]) < proximity:
            return True, nearest
    return False, None


def _get_daily_bars(dh, security_id: int, day: dt.date,
                    lookback: int = SR_DAILY_LOOKBACK_DAYS) -> pd.DataFrame | None:
    """Commit AB: fetch stock's daily bars with per-session caching. Returns
    None on any fetch error - the S/R gate falls back to allow in that case."""
    key = (int(security_id), day.isoformat())
    if key in _daily_sr_cache:
        return _daily_sr_cache[key]
    try:
        start = day - dt.timedelta(days=lookback * 2)   # calendar buffer for weekends
        daily = dh.daily_range(security_id, start, day)
    except core.DhanAuthError:
        raise
    except Exception:   # noqa: BLE001
        _daily_sr_cache[key] = None   # type: ignore[assignment]
        return None
    if daily is None or daily.empty:
        _daily_sr_cache[key] = None   # type: ignore[assignment]
        return None
    # Trim to last `lookback` trading days
    daily = daily.sort_index().tail(lookback)
    _daily_sr_cache[key] = daily
    return daily


def _setup(symbol: str, side: str, candles: pd.DataFrame, now: dt.datetime,
           daily_bars: pd.DataFrame | None = None,
           prev_high: float | None = None, prev_low: float | None = None,
           prior_week_high: float | None = None,
           prior_week_low: float | None = None,
           nifty_bias: str = "FLAT") -> dict | None:
    # Commit AD: reject before any expensive computation when regime disagrees.
    if REQUIRE_NIFTY_ALIGNMENT:
        if side == "CE" and nifty_bias == "DOWN":
            return None
        if side == "PE" and nifty_bias == "UP":
            return None
    candles = _completed(candles, 15, now)
    if len(candles) < 30:
        return None
    sign = 1 if side == "CE" else -1
    close = candles["close"].astype(float)
    volume = candles["volume"].astype(float)
    e9 = core.ema(close, 9)
    e21 = core.ema(close, 21)
    atr = core.atr(candles, 14)
    if atr <= 0:
        return None
    previous = candles.iloc[-2]
    last = candles.iloc[-1]
    recent = candles.tail(5)
    if side == "CE":
        pullback = bool((recent["low"].astype(float) <=
                         e21.loc[recent.index] + PULLBACK_ATR * atr).any())
        confirmed = float(last["close"]) > float(previous["high"]) and float(last["close"]) > e9.iloc[-1]
        stop = float(recent["low"].min()) - 0.1 * atr
    else:
        pullback = bool((recent["high"].astype(float) >=
                         e21.loc[recent.index] - PULLBACK_ATR * atr).any())
        confirmed = float(last["close"]) < float(previous["low"]) and float(last["close"]) < e9.iloc[-1]
        stop = float(recent["high"].max()) + 0.1 * atr
    trend = float(e9.iloc[-1]) > float(e21.iloc[-1]) if side == "CE" else float(e9.iloc[-1]) < float(e21.iloc[-1])
    volume_base = float(volume.iloc[-4:-1].mean())
    volume_ratio = float(last["volume"]) / volume_base if volume_base > 0 else 0
    vwap = core.vwap(candles.loc[candles.index.date == now.date()])
    vwap_ok = float(last["close"]) > vwap if side == "CE" else float(last["close"]) < vwap
    risk = sign * (float(last["close"]) - stop)
    # Commit X: volatility gate. Filter out setups where the 15-min ATR is
    # too small relative to price - these are the UNIONBANK Nov 19 pattern
    # where the option bleeds theta faster than the underlying moves.
    entry_price = float(last["close"])
    volatility_ok = (entry_price > 0
                     and (float(atr) / entry_price) >= MIN_ATR15_FRAC_OF_CLOSE)
    if not (trend and pullback and confirmed and volume_ratio >= 1.0
            and vwap_ok and risk > 0 and volatility_ok):
        return None

    # Commit AB: S/R rejection gate. Reject the fire if entry sits within
    # SR_PROXIMITY_ATR_FRAC * ATR of a tested resistance (CE) / support (PE)
    # that has at least SR_MIN_TOUCHES pivot touches AND SR_MIN_STRENGTH
    # weighted score. The S/R map combines prev-day H/L, prior-week H/L,
    # ~25-day daily swing pivots, today's 15-min pivots, and nearest round
    # numbers. Research-backed (fintech-algorithms, LuxAlgo, ICT); addresses
    # the Dec 5-16 2026 bleed pattern where 15m fired CE into a tested
    # resistance that had rejected 2-3 times already.
    today_bars = candles[candles.index.date == now.date()]
    sr_zones = _build_sr_map(
        today_bars, daily_bars,
        prev_high, prev_low, prior_week_high, prior_week_low,
        float(atr),
    )
    blocked, blocking_zone = _entry_blocked_by_sr(
        entry_price, side, sr_zones, float(atr),
    )
    if blocked:
        return None
    raw_target = float(last["close"]) + sign * RISK_REWARD * risk

    # Commit L: dynamic target cap against the nearest round-number resistance
    # (CE) or support (PE). On 2026-10-30 BHARTIARTL CE's raw 2R target was
    # 1995 but the stock capped at round-number 1985 and faded. Capping T2 at
    # the round-number level (or the halfway-to-raw if that's closer to entry
    # than 1R) would have let the trade hit T1 and exit profitably.
    entry = float(last["close"])
    rn_above, rn_below = _nearest_round_numbers(entry)
    if side == "CE":
        # Resistance is the nearest round above entry
        resistance = rn_above
        # Only cap if resistance is BELOW raw target AND at least 1R past entry
        if entry < resistance < raw_target and (resistance - entry) >= risk:
            target = resistance
        else:
            target = raw_target
    else:
        support = rn_below
        if raw_target < support < entry and (entry - support) >= risk:
            target = support
        else:
            target = raw_target
    target_was_capped = target != raw_target

    return {
        "strategy": STRATEGY,
        "symbol": symbol,
        "side": side,
        "candle_time": candles.index[-1].isoformat(),
        "signal_time": now.isoformat(),
        "underlying_entry": round(entry, 2),
        "underlying_stop": round(stop, 2),
        "underlying_target": round(target, 2),
        "underlying_target_raw_2r": round(raw_target, 2),
        "target_capped_at_round_number": target_was_capped,
        "risk_reward": f"1:{round(sign*(target-entry)/risk, 2)}",
        "atr_15m": round(float(atr), 3),
        "relative_volume": round(volume_ratio, 2),
        "vwap": round(float(vwap), 2),
        "forced_exit_ist": FORCED_EXIT.strftime("%H:%M"),
        "exit_rule": "Underlying stop or dynamic target; otherwise exit option by 15:15 IST. No overnight holding.",
    }


def _nearest_round_numbers(price: float) -> tuple[float, float]:
    """Nearest round numbers (above, below). Step scales with price tier:
    10 for <500, 50 for 500-5000, 100 above."""
    if price < 500:
        step = 10
    elif price < 5000:
        step = 50
    else:
        step = 100
    below = (int(price) // step) * step
    above = below + step
    return float(above), float(below)


def _select_option(chain: dict, side: str, spot: float, symbol: str,
                   expiry: str, master: pd.DataFrame,
                   day: dt.date | None = None) -> dict | None:
    leg_name = "ce" if side == "CE" else "pe"
    contracts = []
    for raw_strike, legs in (chain.get("oc") or {}).items():
        try:
            strike = float(raw_strike)
        except (TypeError, ValueError):
            continue
        itm = strike < spot if side == "CE" else strike > spot
        distance = abs(spot - strike)
        contracts.append((distance, itm, strike, (legs or {}).get(leg_name) or {}))
    if not contracts:
        return None
    atm = min(contracts, key=lambda row: row[0])
    itm_options = [row for row in contracts if row[1]]
    choices = [("ATM", atm)]
    if itm_options:
        nearest_itm = min(itm_options, key=lambda row: row[0])
        if nearest_itm[2] != atm[2]:
            choices.append(("slightly_ITM", nearest_itm))
    dte_days = None
    if day is not None and expiry:
        try:
            dte_days = (dt.date.fromisoformat(expiry) - day).days
        except (TypeError, ValueError):
            dte_days = None
    if dte_days is not None and dte_days < OPTION_MIN_DTE_DAYS:
        return None
    eligible = []
    for label, (_, _, strike, quote) in choices:
        bid = float(quote.get("top_bid_price") or 0)
        ask = float(quote.get("top_ask_price") or 0)
        mid = (bid + ask) / 2 if bid > 0 and ask >= bid else 0
        spread = (100 * (ask - bid) / mid) if mid > 0 else None
        premium = float(quote.get("last_price") or 0)
        oi_value = int(float(quote.get("oi") or 0))
        volume_value = float(quote.get("volume") or 0)
        delta_raw = (quote.get("greeks") or {}).get("delta")
        delta_abs = abs(float(delta_raw)) if delta_raw is not None else None
        lot, security_id = core.lot_and_id(master, symbol, expiry, strike, side)
        if not (
            premium >= OPTION_MIN_PREMIUM
            and oi_value >= OPTION_MIN_OI
            and volume_value > 0
            and (not OPTION_REQUIRE_BID or bid > 0)
            and spread is not None
            and spread <= MAX_OPTION_SPREAD_PCT
            and delta_abs is not None
            and delta_abs >= OPTION_MIN_DELTA
            and lot and security_id
        ):
            continue
        eligible.append({
            "selection": label,
            "strike": strike,
            "security_id": security_id,
            "premium": premium,
            "bid": bid,
            "ask": ask,
            "spread_pct": round(spread, 3),
            "oi": quote.get("oi"),
            "volume": quote.get("volume"),
            "delta": round(delta_abs, 3),
            "dte_days": dte_days,
            "lot_size": lot,
            "cost_per_lot": round(premium * lot, 2),
        })
    return min(eligible, key=lambda row: (row["spread_pct"], -float(row["oi"]), -float(row["volume"])),
               default=None)


# Commit AE: Dhan Super Order submission. One POST to /v2/super/orders
# attaches entry + target + SL with server-side OCO. Replaces the plain
# /v2/orders live path (which only submitted entry). Fallback preserved:
# if Super Order rejects or delta missing, we skip live submission and
# the paper system continues to track exits internally.

# Floors used by the premium-conversion helper. Options can go to zero in
# theory; Dhan rejects orders below the minimum tick (~Rs0.05 for F&O).
MIN_SL_PREMIUM = 0.05
MIN_TARGET_PREMIUM = 0.10
SUPER_ORDER_TRAILING_JUMP = 0.0   # no trailing in first version; enable later if data supports


def _estimate_premium_at(entry_ask: float, entry_underlying: float,
                          level_underlying: float, delta: float, side: str) -> float:
    """Delta-linear estimate of option premium when underlying reaches `level`.

    Matches paper behaviour closely: paper decides exits from underlying levels
    (stop_price / target_price). Super Order needs premium levels. This helper
    translates one into the other via the option's captured delta at signal
    time.

    For CE: premium goes UP as underlying goes up (positive sensitivity).
    For PE: premium goes UP as underlying goes down (negative sensitivity).

    Returns the premium floored at MIN_SL_PREMIUM so Dhan never rejects a
    sub-tick price. Does NOT account for gamma/vega/theta -- those drift the
    estimate as time passes, but for a same-day intraday strategy the gap is
    typically small (<= 10% of premium).
    """
    sign = 1 if side == "CE" else -1
    delta_abs = abs(float(delta))
    premium = float(entry_ask) + sign * delta_abs * (float(level_underlying) - float(entry_underlying))
    return max(MIN_SL_PREMIUM, round(premium, 2))


def _build_super_order_payload(signal: dict, client_id: str, day: dt.date) -> dict:
    """Commit AE: build Dhan v2 Super Order payload with entry + target + SL.
    Raises ValueError with a readable reason if the signal can't be submitted
    (missing delta, implausible levels, premium cost over capital, etc.)."""
    side = signal.get("side")
    option = signal.get("option") or {}
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    security_id = option.get("security_id")
    lot_size = option.get("lot_size")
    ask = option.get("ask")
    delta = option.get("delta")
    if not security_id or not str(security_id).isdigit():
        raise ValueError("option security_id unavailable")
    if not isinstance(lot_size, int) or lot_size <= 0:
        raise ValueError("valid option lot_size unavailable")
    if not isinstance(ask, (int, float)) or not math.isfinite(ask) or ask <= 0:
        raise ValueError("valid option ask price unavailable")
    if not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta == 0:
        raise ValueError("option delta is required for Super Order SL/target conversion")
    if ask * lot_size > core.CONFIG["capital"]:
        raise ValueError("one-lot premium exceeds CONFIG['capital']")

    entry_u = signal.get("underlying_entry")
    stop_u = signal.get("underlying_stop")
    target_u = signal.get("underlying_target")
    if entry_u is None or stop_u is None or target_u is None:
        raise ValueError("signal missing underlying_entry / underlying_stop / underlying_target")

    stop_premium = _estimate_premium_at(ask, entry_u, stop_u, delta, side)
    target_premium = _estimate_premium_at(ask, entry_u, target_u, delta, side)
    if target_premium < MIN_TARGET_PREMIUM:
        target_premium = MIN_TARGET_PREMIUM
    # Dhan requires: stopLossPrice < entry (for BUY) < targetPrice. Enforce.
    if stop_premium >= ask:
        raise ValueError(f"computed SL premium {stop_premium:.2f} not below entry ask {ask:.2f}")
    if target_premium <= ask:
        raise ValueError(f"computed target premium {target_premium:.2f} not above entry ask {ask:.2f}")

    signal_key = f"{day}:mf15m:{signal.get('symbol')}:{side}"
    correlation_id = "mf" + hashlib.sha256(signal_key.encode("utf-8")).hexdigest()[:16]
    return {
        "dhanClientId": str(client_id),
        "correlationId": correlation_id,
        "transactionType": "BUY",
        "exchangeSegment": "NSE_FNO",
        "productType": "INTRADAY",
        "orderType": "LIMIT",
        "securityId": str(security_id),
        "quantity": int(lot_size),
        "price": round(float(ask), 2),
        "targetPrice": round(float(target_premium), 2),
        "stopLossPrice": round(float(stop_premium), 2),
        "trailingJump": float(SUPER_ORDER_TRAILING_JUMP),
    }


def _submit_super_order(dh, signal: dict, day: dt.date) -> dict:
    """Commit AE: submit the Super Order. Returns a state dict with status +
    any order_id. Blocks (never raises) so live-order failures never break
    the paper signal path."""
    try:
        payload = _build_super_order_payload(signal, dh.client_id, day)
    except ValueError as exc:
        return {"status": "BLOCKED", "reason": str(exc)}
    try:
        response = dh.place_super_order(payload)
    except Exception as exc:  # noqa: BLE001
        return {"status": "UNKNOWN", "reason": f"{type(exc).__name__}: {exc}",
                "correlation_id": payload["correlationId"]}
    order_status = str(response.get("orderStatus") or "UNKNOWN")
    return {
        "status": "REJECTED" if order_status == "REJECTED" else "SUBMITTED",
        "order_id": str(response.get("orderId") or ""),
        "order_status": order_status,
        "correlation_id": payload["correlationId"],
        "sl_premium": payload["stopLossPrice"],
        "target_premium": payload["targetPrice"],
    }


def scan(dh, master: pd.DataFrame, prep: dict, universe: dict[str, int],
         day: dt.date, now: dt.datetime, fired: set[str]) -> list[dict]:
    """Check the most recently completed 15-minute bar and notify only new signals."""
    current = now.astimezone(core.IST)
    if current.time() > ENTRY_CUTOFF or current.minute % 15 != 5:
        return []
    if len(fired) >= MAX_SIGNALS_PER_DAY:
        return []
    candidates = []
    daily_stocks = prep.get("stocks") or {}
    # Commit AD: compute once per scan cycle; cheap 5-min index fetch.
    bias = _nifty_bias(dh, day, current)
    for symbol, security_id in universe.items():
        daily = daily_stocks.get(symbol)
        if not daily:
            continue
        cache_key = (symbol, int(security_id))
        cached = _hourly_cache.get(cache_key)
        completed_hour = pd.Timestamp(current).floor("60min") - pd.Timedelta(minutes=60)
        if cached is None or cached[0] != completed_hour:
            start = current - dt.timedelta(days=20)
            hourly = dh.intraday(
                security_id, start, current, interval=60,
            )
            _hourly_cache[cache_key] = (completed_hour, hourly)
        else:
            hourly = cached[1]
        side = _trend_side(daily, hourly, current)
        if side is None:
            continue
        start_15m = current - dt.timedelta(days=15)
        candles = dh.intraday(security_id, start_15m, current, interval=15)
        # Commit AB: fetch daily bars + prev/prior-week H/L so the S/R
        # rejection gate inside _setup() can build the level map. Daily
        # fetch is per-session cached; prev-day H/L comes from prep dict
        # (already populated by breakout_scanner.prepare).
        daily_bars = _get_daily_bars(dh, security_id, day)
        prep_entry = (prep.get("stocks") or {}).get(symbol) or {}
        signal = _setup(
            symbol, side, candles, current,
            daily_bars=daily_bars,
            prev_high=prep_entry.get("prev_high"),
            prev_low=prep_entry.get("prev_low"),
            prior_week_high=prep_entry.get("prior_week_high"),
            prior_week_low=prep_entry.get("prior_week_low"),
            nifty_bias=bias,
        )
        if not signal:
            continue
        # Commit K: 5-min sub-bar confirmation. The 15m scanner wakes at :05,
        # :20, :35, :50 of each hour - 5 minutes after each 15-min bar closed.
        # The just-closed 5-min bar (e.g. 11:30-11:35 at an 11:35 wake) is a
        # free confirmation sample: it must close in signal direction, otherwise
        # the 11:30-11:45 15-min bar is already reversing within its first 5 min.
        start_5m = current - dt.timedelta(hours=2)
        candles_5m = dh.intraday(security_id, start_5m, current, interval=5)
        candles_5m = _completed(candles_5m, 5, current)
        if candles_5m.empty:
            # If we can't fetch a 5-min bar, don't block - fall back to raw signal
            signal["sub_bar_confirmation"] = "unavailable"
            candidates.append(signal)
            continue
        sub_bar = candles_5m.iloc[-1]
        sub_close = float(sub_bar["close"])
        signal_entry = signal["underlying_entry"]
        if side == "CE":
            sub_confirmed = sub_close > signal_entry
        else:
            sub_confirmed = sub_close < signal_entry
        signal["sub_bar_time"] = candles_5m.index[-1].strftime("%H:%M")
        signal["sub_bar_close"] = round(sub_close, 2)
        signal["sub_bar_confirmation"] = "confirmed" if sub_confirmed else "reversed"
        if not sub_confirmed:
            # 5-min bar after the 15-min signal bar is already going against us.
            # Skip - this is the "immediate reversal at entry" pattern the user
            # flagged on 2026-10-30.
            print(f"  15m {symbol} {side} REJECTED: 5-min sub-bar close {sub_close:.2f} "
                  f"vs signal entry {signal_entry:.2f} (not confirmed)",
                  file=sys.stderr)
            continue
        candidates.append(signal)

    candidates.sort(key=lambda item: (-item["relative_volume"], item["symbol"]))
    emitted = []
    for signal in candidates[:MAX_OPTION_CANDIDATES]:
        key = f"{signal['symbol']}_{signal['side']}"
        if key in fired:
            continue
        if len(fired) >= MAX_SIGNALS_PER_DAY:
            break
        expiry_list = dh.expiries(universe[signal["symbol"]])
        expiry = next((value for value in sorted(expiry_list)
                       if dt.date.fromisoformat(str(value)) >= day + dt.timedelta(days=7)), None)
        if not expiry:
            continue
        chain = dh.option_chain(universe[signal["symbol"]], expiry)
        option = _select_option(
            chain, signal["side"], signal["underlying_entry"],
            signal["symbol"], expiry, master, day=day,
        )
        if not option:
            continue
        signal["expiry"] = expiry
        signal["option"] = option
        signal["underlying_security_id"] = int(universe[signal["symbol"]])
        signal["header"] = "[15M SAME-DAY LONG-OPTION PAPER SIGNAL]"
        signal["status"] = "paper_entry_signal_sent"
        signal["live_orders_placed"] = False
        # Commit AE: live-order submission via Dhan Super Order (entry + SL +
        # target + server-side OCO in one POST). Opt-in via ENABLE_LIVE_ORDERS.
        # Paper tracking in option_positions continues regardless -- the paper
        # row and the live Super Order are independent. If Super Order can't
        # be built (missing delta / implausible levels), the strategy still
        # emits the paper signal and sets execution.status = "BLOCKED".
        live_enabled = (
            os.getenv("ENABLE_LIVE_ORDERS", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if live_enabled:
            state = _submit_super_order(dh, signal, day)
            signal["execution"] = state
            # Only when Dhan accepted the Super Order do we mark the signal as
            # a live entry. For any failure (REJECTED/BLOCKED/UNKNOWN) we leave
            # status at 'paper_entry_signal_sent' so monitor_positions keeps
            # tracking the paper exit as if live submission never happened.
            if state.get("status") == "SUBMITTED":
                signal["live_orders_placed"] = True
                signal["header"] = "[15M SAME-DAY LIVE-ORDER SIGNAL]"
                signal["status"] = "live_entry_submitted"
            else:
                signal["live_orders_placed"] = False
                # keep status = "paper_entry_signal_sent" (set earlier)
                print(f"15m super-order NOT submitted for {signal['symbol']} "
                      f"{signal['side']}: {state.get('status')}: {state.get('reason')} "
                      f"- continuing as paper-only",
                      file=sys.stderr)
        fired.add(key)
        signal_path = core.OUT / f"{STRATEGY}_signals_{day}.jsonl"
        signal_path.parent.mkdir(parents=True, exist_ok=True)
        with signal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(signal) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        notify_signal(signal)
        emitted.append(signal)
    return emitted


def notify_signal(signal: dict) -> None:
    option = signal["option"]
    lines = [
        f"{signal['header']}",
        f"{signal['symbol']} {signal['side']} | {signal['expiry']} "
        f"{option['selection']} {option['strike']}",
        f"Option bid/ask: {option['bid']:.2f}/{option['ask']:.2f}; "
        f"spread {option['spread_pct']:.2f}% | premium {option['premium']:.2f}",
        f"Underlying entry reference {signal['underlying_entry']:.2f} | "
        f"stop {signal['underlying_stop']:.2f} | target {signal['underlying_target']:.2f} "
        f"(1:{RISK_REWARD:g})",
        f"15m candle {signal['candle_time']} | relative volume {signal['relative_volume']:.2f}x",
    ]
    # Commit AE: surface live-order status when the Super Order path fired.
    execution = signal.get("execution") or {}
    exec_status = execution.get("status")
    if exec_status == "SUBMITTED":
        lines.append(
            f"LIVE ORDER SUBMITTED | order_id {execution.get('order_id')} | "
            f"SL premium {execution.get('sl_premium'):.2f} | "
            f"target premium {execution.get('target_premium'):.2f}"
        )
        lines.append(
            f"Dhan is managing SL+target via Super Order (OCO). "
            f"Auto-flatten at {FORCED_EXIT:%H:%M} IST if neither fires."
        )
    elif exec_status in ("REJECTED", "BLOCKED", "UNKNOWN", "ERROR"):
        reason = execution.get("reason") or execution.get("order_status") or "no detail"
        lines.append(f"LIVE ORDER {exec_status}: {reason} - paper tracking continues")
    else:
        lines.append(
            f"Exit by {FORCED_EXIT:%H:%M} IST; no overnight holding. "
            "Paper signal only; refresh quotes and validate before any decision."
        )
    text = "\n".join(lines)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        core.send_telegram_message(token, chat_id, text)
    else:
        print("15m option signal was saved but Telegram credentials are not configured.", file=sys.stderr)


def _contract_quote(chain: dict, side: str, strike: float) -> dict | None:
    key = "ce" if side == "CE" else "pe"
    for raw_strike, legs in (chain.get("oc") or {}).items():
        try:
            if abs(float(raw_strike) - strike) < 0.01:
                quote = (legs or {}).get(key) or {}
                return {
                    "bid": float(quote.get("top_bid_price") or 0),
                    "ask": float(quote.get("top_ask_price") or 0),
                    "premium": float(quote.get("last_price") or 0),
                }
        except (TypeError, ValueError):
            continue
    return None


def monitor_positions(dh, day: dt.date, now: dt.datetime) -> list[dict]:
    """Paper-monitor same-day underlying levels using completed 5-minute candles."""
    current = now.astimezone(core.IST)
    path = core.OUT / f"{STRATEGY}_signals_{day}.jsonl"
    if not path.exists() or current.minute % 5 != 0:
        return []
    try:
        signals = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {path.name}: {exc}") from exc

    exited = []
    changed = False
    for signal in signals:
        # Commit AE: paper exit tracking must run on BOTH paper-only entries and
        # live-order entries. Live submission changes status to "live_entry_*"
        # but the paper candle-walk still owns exit detection + P&L reporting.
        if signal.get("status") not in ("paper_entry_signal_sent", "live_entry_submitted"):
            continue
        security_id = int(signal["underlying_security_id"])
        start = dt.datetime.combine(day, dt.time(9, 15), core.IST)
        candles = dh.intraday(security_id, start, current, interval=5)
        candles = _completed(candles, 5, current)
        if candles.empty:
            print(
                f"No completed 5-minute candles available to monitor {signal['symbol']}.",
                file=sys.stderr,
            )
            continue
        signal_time = pd.Timestamp(signal["signal_time"])
        if signal_time.tzinfo is None:
            signal_time = signal_time.tz_localize(core.IST)
        first_monitor_bar = signal_time.ceil("5min")
        future = candles.loc[
            (candles.index.date == day) & (candles.index >= first_monitor_bar)
        ]
        if future.empty:
            if current.time() >= FORCED_EXIT:
                print(
                    f"No post-signal completed 5-minute candles available to exit "
                    f"{signal['symbol']}.",
                    file=sys.stderr,
                )
            continue
        sign = 1 if signal["side"] == "CE" else -1
        stop = float(signal["underlying_stop"])
        target = float(signal["underlying_target"])
        reason = None
        exit_price = None
        exit_time = None

        # Premium-side stop takes precedence - caps the loss size for the whole
        # strategy. Fetch the current option quote once per monitor pass.
        option_quote = None
        try:
            chain = dh.option_chain(security_id, signal["expiry"])
            option_quote = _contract_quote(
                chain, signal["side"], float(signal["option"]["strike"])
            )
        except core.DhanAuthError:
            raise
        except Exception as exc:
            print(
                f"Could not refresh option quote for {signal['symbol']} "
                f"({type(exc).__name__}): {exc}",
                file=sys.stderr,
            )
        entry_quote = signal.get("option") or {}
        entry_ask = float(entry_quote.get("ask") or 0)
        current_bid = float((option_quote or {}).get("bid") or 0)
        if entry_ask > 0 and current_bid > 0:
            premium_ratio = current_bid / entry_ask
            if premium_ratio <= PREMIUM_STOP_FRAC:
                reason = "premium stop"
                exit_price = float(future.iloc[0]["close"])  # underlying ref at first post-signal 5m bar
                exit_time = future.index[0]
                signal["premium_stop_ratio"] = round(premium_ratio, 3)

        if reason is None:
            for timestamp, candle in future.iterrows():
                high, low = float(candle["high"]), float(candle["low"])
                stop_hit = low <= stop if sign > 0 else high >= stop
                target_hit = high >= target if sign > 0 else low <= target
                if stop_hit:
                    reason = "underlying stop"
                    exit_price = min(stop, float(candle["open"])) if sign > 0 else max(stop, float(candle["open"]))
                elif target_hit:
                    reason = "underlying 2R target"
                    exit_price = target
                if reason:
                    exit_time = timestamp
                    break
        if reason is None and current.time() >= FORCED_EXIT:
            reason = "mandatory same-day exit"
            exit_time = future.index[-1]
            exit_price = float(future.iloc[-1]["close"])
        if reason is None:
            continue

        signal["status"] = "paper_exit_signal_sent"
        signal["exit_reason"] = reason
        signal["exit_time"] = exit_time.isoformat() if exit_time is not None else None
        signal["underlying_exit_reference"] = round(float(exit_price), 2)
        signal["option_exit_quote"] = option_quote
        changed = True
        token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
        if token and chat_id:
            bid_ask = (
                f"{option_quote['bid']:.2f}/{option_quote['ask']:.2f}"
                if option_quote and option_quote["bid"] and option_quote["ask"]
                else "unavailable"
            )
            core.send_telegram_message(
                token,
                chat_id,
                f"[15M SAME-DAY LONG-OPTION PAPER EXIT]\n"
                f"{signal['symbol']} {signal['side']} | {reason} at "
                f"{signal['exit_time']}\n"
                f"Underlying exit reference {signal['underlying_exit_reference']:.2f} | "
                f"option bid/ask {bid_ask}\n"
                "Paper exit estimate only; no order was placed and this is not a verified fill.",
            )
        exited.append(signal)

    if changed:
        path.write_text(
            "".join(json.dumps(signal) + "\n" for signal in signals),
            encoding="utf-8",
        )
    return exited
