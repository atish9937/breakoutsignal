import time
import requests
import pandas as pd
import numpy as np

BASE_URL = "https://api.india.delta.exchange/v2/history/candles"

# ================= BACKTEST SETTINGS =================
SYMBOLS = ["BTCUSD", "ETHUSD", "SOLUSD"]
RESOLUTION = "1h"     # Change between "1h" and "4h"
DAYS = 365        # 180 days for 1h (~4,320 bars) | 365 days for 4h (~2,190 bars)
DONCHIAN_LEN = 48     # Try 20 or 48 on 1h
FEE_RT_PCT = 0.00118  # Delta Exchange India: 0.05% taker/side + 18% GST


def fetch_delta_candles(symbol="BTCUSD", resolution="1h", days=180):
    res_sec = {"15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}[resolution]
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    chunk_sec = res_sec * 1800

    rows = []
    cur = start_ts
    while cur < end_ts:
        nxt = min(cur + chunk_sec, end_ts)
        r = requests.get(
            BASE_URL,
            params={"symbol": symbol, "resolution": resolution, "start": cur, "end": nxt},
            timeout=15,
        )
        r.raise_for_status()
        rows.extend(r.json().get("result", []))
        cur = nxt
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def add_indicators(df, donchian_len=DONCHIAN_LEN, ema_len=200, atr_len=14, bb_len=20, kc_mult=1.5):
    d = df.copy()
    d["ema200"] = d["close"].ewm(span=ema_len, adjust=False).mean()

    high, low, close = d["high"], d["low"], d["close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1.0 / atr_len, adjust=False).mean()

    # Bollinger Bands (20, 2.0) vs Keltner Channels (20, 1.5 ATR)
    sma = close.rolling(bb_len).mean()
    std = close.rolling(bb_len).std()
    kc_mid = close.ewm(span=bb_len, adjust=False).mean()

    d["squeeze_on"] = ((sma + 2.0 * std) < (kc_mid + kc_mult * d["atr"])) & (
        (sma - 2.0 * std) > (kc_mid - kc_mult * d["atr"])
    )
    d["recent_squeeze"] = d["squeeze_on"].rolling(6).max().fillna(0).astype(bool)

    d["donchian_high"] = high.shift(1).rolling(donchian_len).max()
    d["donchian_low"] = low.shift(1).rolling(donchian_len).min()
    return d


def summarize_trades(trades_r):
    if not trades_r:
        return {"Trades": 0, "Win%": 0.0, "Total_R": 0.0, "Exp_R": 0.0, "PF": 0.0, "MaxDD_R": 0.0, "Best_R": 0.0}
    s = pd.Series(trades_r)
    eq = s.cumsum()
    max_dd = (eq - eq.cummax()).min()
    wins = s[s > 0].sum()
    losses = abs(s[s <= 0].sum())
    pf = wins / losses if losses > 0 else float("inf")
    return {
        "Trades": len(s),
        "Win%": round(float((s > 0).mean() * 100), 1),
        "Total_R": round(float(s.sum()), 2),
        "Exp_R": round(float(s.mean()), 3),
        "PF": round(float(pf), 2),
        "MaxDD_R": round(float(max_dd), 2),
        "Best_R": round(float(s.max()), 2),
    }


def run_single_coin(df, fee_rt_pct=FEE_RT_PCT, init_sl_atr=2.5, trail_atr=3.0):
    trades = []
    pos = None
    for i in range(205, len(df)):
        row = df.iloc[i]

        # 1. Manage open position (check prior SL first, then update trail)
        if pos is not None:
            risk = pos["init_risk"]
            entry = pos["entry"]
            if pos["side"] == "LONG":
                if row["low"] <= pos["sl"]:
                    net_r = (pos["sl"] - entry - entry * fee_rt_pct) / risk
                    trades.append(float(net_r))
                    pos = None
                    continue
                pos["extreme"] = max(pos["extreme"], row["high"])
                pos["sl"] = max(pos["sl"], pos["extreme"] - row["atr"] * trail_atr)
            else:
                if row["high"] >= pos["sl"]:
                    net_r = (entry - pos["sl"] - entry * fee_rt_pct) / risk
                    trades.append(float(net_r))
                    pos = None
                    continue
                pos["extreme"] = min(pos["extreme"], row["low"])
                pos["sl"] = min(pos["sl"], pos["extreme"] + row["atr"] * trail_atr)

        # 2. Check new Squeeze + Trend entry on candle close
        if pos is None and row["recent_squeeze"]:
            long_sig = (row["close"] > row["ema200"]) and (row["close"] > row["donchian_high"])
            short_sig = (row["close"] < row["ema200"]) and (row["close"] < row["donchian_low"])
            if long_sig:
                risk = row["atr"] * init_sl_atr
                pos = {
                    "side": "LONG", "entry": row["close"], "init_risk": risk,
                    "sl": row["close"] - risk, "extreme": row["high"],
                }
            elif short_sig:
                risk = row["atr"] * init_sl_atr
                pos = {
                    "side": "SHORT", "entry": row["close"], "init_risk": risk,
                    "sl": row["close"] + risk, "extreme": row["low"],
                }

    return summarize_trades(trades)


if __name__ == "__main__":
    print(f"=== {RESOLUTION.upper()} Squeeze + Trend Backtest ({DAYS} Days | Donchian={DONCHIAN_LEN}) ===\n")
    rows = []
    for sym in SYMBOLS:
        df = add_indicators(fetch_delta_candles(sym, RESOLUTION, DAYS))
        st = run_single_coin(df)
        rows.append({"Symbol": sym, **st})
    print(pd.DataFrame(rows).to_string(index=False))