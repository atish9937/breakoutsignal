import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="4H Donchian Portfolio Optimizer", layout="wide")
st.title("4H Donchian + Profit-Lock ATR Portfolio Backtester")
st.caption("Supports per-pair lookbacks, asymmetric profit-lock trailing stops, and maker/taker fee modeling")

# ==========================================
# SIDEBAR INPUT FIELDS
# ==========================================
with st.sidebar:
    st.header("1. Portfolio & Per-Pair Lookbacks")
    source = st.selectbox(
        "Data Source",
        ["Delta Exchange India (Crypto & Tokenized Gold)", "Yahoo Finance (Gold / Nifty / Stocks)"],
    )

    default_syms = "ETHUSD:48, XAUTUSD:48, BTCUSD:30, SOLUSD:30" if "Delta" in source else "GC=F:48, ^NSEI:30"
    symbols_raw = st.text_input(
        "Symbol:Lookback (comma-separated)",
        value=default_syms,
        help="Format: SYMBOL:LOOKBACK (e.g., ETHUSD:48, BTCUSD:30). If ':N' is omitted, uses Default Lookback below.",
    )

    timeframe = st.selectbox("Timeframe", ["4h", "1h", "15m", "30m", "1d"], index=0)
    max_days_hint = 720 if timeframe in ("1h", "4h") else (59 if timeframe in ("15m", "30m") and "Yahoo" in source else 1095)
    days_back = st.number_input("History (Days)", min_value=30, max_value=1825, value=min(720, max_days_hint), step=30)

    st.header("2. Capital, Leverage & Realistic Fees")
    initial_capital = st.number_input("Account Capital ($)", min_value=100.0, value=1000.0, step=100.0)
    risk_pct = st.number_input("Risk Per Trade (%)", min_value=0.1, max_value=10.0, value=1.5, step=0.25) / 100.0
    max_leverage = st.number_input(
        "Max Leverage Cap (x)",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
        help="5x ensures low-volatility assets like Gold (XAUTUSD) receive full 1.5% risk sizing.",
    )

    entry_fee_input = st.number_input(
        "Crypto Entry Fee % (0.02 Maker / 0.05 Taker)",
        min_value=0.0,
        max_value=1.0,
        value=0.02 if "Delta" in source else 0.01,
        step=0.01,
    )
    exit_fee_input = st.number_input(
        "Crypto Stop-Exit Fee % (0.05 Taker)",
        min_value=0.0,
        max_value=1.0,
        value=0.05 if "Delta" in source else 0.01,
        step=0.01,
    )
    auto_gold_fee = st.checkbox("Auto-apply 0.01% Fee for Gold (XAUTUSD / PAXGUSD)", value=True)
    include_gst = st.checkbox("Include 18% GST on Fees (India)", value=True)

    st.header("3. Trend, Momentum & Profit-Lock Inputs")
    trade_dir = st.selectbox("Trade Direction", ["Both", "Compare Both & Long Only", "Long Only", "Short Only"], index=0)
    fallback_len = st.number_input("Default Donchian Lookback (if omitted)", min_value=5, max_value=200, value=30, step=2)
    ema_len = st.number_input("Macro EMA Length", min_value=20, max_value=500, value=200, step=10)

    use_adx = st.checkbox("Enable ADX Chop Filter", value=True)
    adx_min = st.number_input("Minimum ADX", min_value=10.0, max_value=40.0, value=20.0, step=1.0)
    adx_rising = st.checkbox("Require Rising ADX (ADX > ADX 3 bars ago)", value=True)

    atr_len = st.number_input("ATR Length", min_value=5, max_value=50, value=14, step=1)
    init_sl_mult = st.number_input("Initial Stop Loss (ATR Multiple)", min_value=0.5, max_value=10.0, value=2.0, step=0.25)
    trail_mult = st.number_input("Initial Trailing Stop (ATR Multiple)", min_value=0.5, max_value=10.0, value=3.0, step=0.25)

    use_profit_lock = st.checkbox("Enable Profit-Lock Trailing Ratchet", value=True)
    lock_trigger_r = st.number_input("Profit-Lock Trigger (R Multiple)", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
    lock_trail_mult = st.number_input("Tightened Trail After Trigger (ATR)", min_value=0.5, max_value=5.0, value=1.8, step=0.1)

    run_btn = st.button("Run Upgraded Backtest", type="primary", use_container_width=True)


# ==========================================
# DATA FETCHERS (CACHED)
# ==========================================
RES_SECONDS = {"15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_delta_data(symbol: str, tf: str, days: int) -> pd.DataFrame:
    url = "https://api.india.delta.exchange/v2/history/candles"
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    chunk_sec = 1800 * RES_SECONDS[tf]

    rows = []
    cur_start = start_ts
    while cur_start < end_ts:
        cur_end = min(cur_start + chunk_sec, end_ts)
        params = {"resolution": tf, "symbol": symbol.upper(), "start": str(cur_start), "end": str(cur_end)}
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("result", [])
        if data:
            rows.extend(data)
        cur_start = cur_end + 1
        time.sleep(0.12)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return df[["open", "high", "low", "close"]]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yf_data(ticker: str, tf: str, days: int) -> pd.DataFrame:
    fetch_tf = "1h" if tf == "4h" else tf
    if fetch_tf in ("15m", "30m"):
        days = min(days, 59)
    elif fetch_tf == "1h":
        days = min(days, 720)

    df = yf.download(ticker, period=f"{days}d", interval=fetch_tf, progress=False, auto_adjust=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    if tf == "4h":
        df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return df


# ==========================================
# INDICATORS & BACKTEST ENGINE
# ==========================================
def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_smooth = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_smooth
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_smooth
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).replace([np.inf, -np.inf], np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def run_backtest(
    df: pd.DataFrame,
    init_cap: float,
    risk_p: float,
    max_lev: float,
    entry_fee_r: float,
    exit_fee_r: float,
    e_len: int,
    ema_l: int,
    a_len: int,
    init_mult: float,
    tr_mult: float,
    adx_filter: bool,
    adx_thresh: float,
    adx_rise_req: bool,
    profit_lock: bool,
    lock_r: float,
    lock_mult: float,
    mode: str,
) -> dict:
    data = df.copy()
    data["ema"] = data["close"].ewm(span=ema_l, adjust=False).mean()
    data["upper"] = data["high"].rolling(e_len).max().shift(1)
    data["lower"] = data["low"].rolling(e_len).min().shift(1)

    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - data["close"].shift(1)).abs(),
            (data["low"] - data["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr"] = tr.ewm(alpha=1 / a_len, adjust=False).mean()
    data["adx"] = compute_adx(data, a_len)
    data["adx_prev"] = data["adx"].shift(3)
    data = data.dropna()

    equity = init_cap
    pos = 0
    qty = 0.0
    entry_price = 0.0
    entry_time = None
    init_risk = 0.0
    trail_sl = 0.0
    total_fees = 0.0

    trades = []
    eq_points = []
    pos_points = []

    allow_long = mode in ("Both", "Long Only")
    allow_short = mode in ("Both", "Short Only")

    for ts, row in data.iterrows():
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        atr, ema, upper, lower = row["atr"], row["ema"], row["upper"], row["lower"]
        adx, adx_prev = row["adx"], row["adx_prev"]
        exited = False

        # 1. Manage open position & asymmetric profit-lock trail
        if pos == 1:
            if l <= trail_sl:
                exit_price = min(o, trail_sl)
                fee_paid = (entry_price * qty * entry_fee_r) + (exit_price * qty * exit_fee_r)
                pnl = (exit_price - entry_price) * qty - fee_paid
                equity += pnl
                total_fees += fee_paid
                trades.append(
                    {
                        "Entry Time": entry_time,
                        "Exit Time": ts,
                        "Side": "LONG",
                        "Entry": round(entry_price, 4),
                        "Exit": round(exit_price, 4),
                        "R-Mult": round((exit_price - entry_price) / init_risk, 2),
                        "Fees ($)": round(fee_paid, 2),
                        "PnL ($)": round(pnl, 2),
                    }
                )
                pos = 0
                exited = True
            else:
                unreal_r = (h - entry_price) / init_risk if init_risk > 0 else 0.0
                active_mult = lock_mult if (profit_lock and unreal_r >= lock_r) else tr_mult
                trail_sl = max(trail_sl, h - atr * active_mult)

        elif pos == -1:
            if h >= trail_sl:
                exit_price = max(o, trail_sl)
                fee_paid = (entry_price * qty * entry_fee_r) + (exit_price * qty * exit_fee_r)
                pnl = (entry_price - exit_price) * qty - fee_paid
                equity += pnl
                total_fees += fee_paid
                trades.append(
                    {
                        "Entry Time": entry_time,
                        "Exit Time": ts,
                        "Side": "SHORT",
                        "Entry": round(entry_price, 4),
                        "Exit": round(exit_price, 4),
                        "R-Mult": round((entry_price - exit_price) / init_risk, 2),
                        "Fees ($)": round(fee_paid, 2),
                        "PnL ($)": round(pnl, 2),
                    }
                )
                pos = 0
                exited = True
            else:
                unreal_r = (entry_price - l) / init_risk if init_risk > 0 else 0.0
                active_mult = lock_mult if (profit_lock and unreal_r >= lock_r) else tr_mult
                trail_sl = min(trail_sl, l + atr * active_mult)

        # 2. Check fresh entry on bar close
        adx_ok = (not adx_filter) or (adx >= adx_thresh and (not adx_rise_req or adx > adx_prev))
        if pos == 0 and not exited and equity > 0 and atr > 0 and adx_ok:
            if allow_long and c > ema and c > upper:
                risk_unit = atr * init_mult
                qty = min((equity * risk_p) / risk_unit, (equity * max_lev) / c)
                if qty > 0:
                    pos = 1
                    entry_price = c
                    entry_time = ts
                    init_risk = risk_unit
                    trail_sl = c - risk_unit

            elif allow_short and c < ema and c < lower:
                risk_unit = atr * init_mult
                qty = min((equity * risk_p) / risk_unit, (equity * max_lev) / c)
                if qty > 0:
                    pos = -1
                    entry_price = c
                    entry_time = ts
                    init_risk = risk_unit
                    trail_sl = c + risk_unit

        unreal = (c - entry_price) * qty if pos == 1 else ((entry_price - c) * qty if pos == -1 else 0.0)
        eq_points.append((ts, equity + unreal))
        pos_points.append((ts, 1 if pos != 0 else 0))

    eq_series = pd.Series([v for _, v in eq_points], index=[t for t, _ in eq_points])
    pos_series = pd.Series([v for _, v in pos_points], index=[t for t, _ in pos_points])
    tdf = pd.DataFrame(trades)

    net_pct = ((eq_series.iloc[-1] - init_cap) / init_cap) * 100.0 if not eq_series.empty else 0.0
    max_dd = ((eq_series / eq_series.cummax()) - 1.0).min() * 100.0 if not eq_series.empty else 0.0

    monthly_eq = eq_series.resample("ME").last()
    monthly_ret = monthly_eq.pct_change().dropna() * 100.0
    green_mo = int((monthly_ret > 0).sum())
    tot_mo = len(monthly_ret)

    if tdf.empty:
        win_rate, pf = 0.0, 0.0
    else:
        wins = tdf[tdf["PnL ($)"] > 0]["PnL ($)"]
        losses = tdf[tdf["PnL ($)"] <= 0]["PnL ($)"]
        win_rate = (len(wins) / len(tdf)) * 100.0
        pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")

    return {
        "summary": {
            "Lookback": e_len,
            "Trades": len(tdf),
            "Win %": round(win_rate, 1),
            "Net %": round(net_pct, 1),
            "Final ($)": round(eq_series.iloc[-1], 2) if not eq_series.empty else init_cap,
            "Fees ($)": round(total_fees, 2),
            "Max DD %": round(max_dd, 1),
            "Profit Factor": round(pf, 2),
            "Green Months": f"{green_mo}/{tot_mo}",
            "Avg Mo %": round(monthly_ret.mean(), 2) if tot_mo > 0 else 0.0,
        },
        "equity": eq_series,
        "in_pos": pos_series,
        "monthly": monthly_ret,
        "trades": tdf,
    }


# ==========================================
# EXECUTION & DASHBOARD RENDERING
# ==========================================
if run_btn:
    parsed_items = []
    for raw_item in symbols_raw.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" in item:
            sym_part, lb_part = item.split(":", 1)
            parsed_items.append((sym_part.strip(), int(lb_part.strip())))
        else:
            parsed_items.append((item, int(fallback_len)))

    modes = ["Both", "Long Only"] if trade_dir == "Compare Both & Long Only" else [trade_dir]
    gst_mult = 1.18 if include_gst else 1.0

    summary_rows = []
    details = {}

    with st.spinner(f"Running upgraded {timeframe} backtests..."):
        for sym, lb in parsed_items:
            try:
                df = (
                    fetch_delta_data(sym, timeframe, int(days_back))
                    if "Delta" in source
                    else fetch_yf_data(sym, timeframe, int(days_back))
                )
                if df.empty or len(df) < ema_len + 20:
                    st.warning(f"Skipped **{sym}**: not enough candles returned ({len(df)} bars).")
                    continue

                is_gold = any(g in sym.upper() for g in ("XAUT", "PAXG", "GC=F"))
                e_fee = ((0.01 if (auto_gold_fee and is_gold) else entry_fee_input) / 100.0) * gst_mult
                x_fee = ((0.01 if (auto_gold_fee and is_gold) else exit_fee_input) / 100.0) * gst_mult

                for m in modes:
                    res = run_backtest(
                        df,
                        initial_capital,
                        risk_pct,
                        max_leverage,
                        e_fee,
                        x_fee,
                        lb,
                        int(ema_len),
                        int(atr_len),
                        float(init_sl_mult),
                        float(trail_mult),
                        use_adx,
                        float(adx_min),
                        adx_rising,
                        use_profit_lock,
                        float(lock_trigger_r),
                        float(lock_trail_mult),
                        m,
                    )
                    row = {"Symbol": sym, "Mode": m, **res["summary"]}
                    summary_rows.append(row)
                    details[f"{sym} (LB {lb} | {m})"] = res
            except Exception as exc:
                st.error(f"Error fetching **{sym}**: {exc}")

    if summary_rows:
        st.session_state["summary_df"] = pd.DataFrame(summary_rows).sort_values("Profit Factor", ascending=False)
        st.session_state["details"] = details
        st.session_state["init_cap"] = initial_capital

if "summary_df" in st.session_state:
    st.subheader("1. Individual Pair Performance")
    st.dataframe(st.session_state["summary_df"], use_container_width=True, hide_index=True)

    details = st.session_state["details"]
    init_cap = st.session_state["init_cap"]
    both_keys = [k for k in details if "| Both)" in k]
    port_keys = both_keys if len(both_keys) >= 2 else list(details.keys())

    if len(port_keys) >= 2:
        st.subheader("2. Combined Multi-Asset Portfolio")
        pnl_df = pd.DataFrame({k: details[k]["equity"] - init_cap for k in port_keys}).sort_index().ffill().fillna(0.0)
        pos_df = pd.DataFrame({k: details[k]["in_pos"] for k in port_keys}).sort_index().fillna(0)

        port_eq = init_cap + pnl_df.sum(axis=1)
        port_net_pct = ((port_eq.iloc[-1] - init_cap) / init_cap) * 100.0
        port_dd_pct = ((port_eq / port_eq.cummax()) - 1.0).min() * 100.0
        max_concurrent = int(pos_df.sum(axis=1).max())

        port_m_eq = port_eq.resample("ME").last()
        port_m_ret = port_m_eq.pct_change().dropna() * 100.0
        port_green = int((port_m_ret > 0).sum())
        port_tot_m = len(port_m_ret)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Combined Final ($)", f"${port_eq.iloc[-1]:,.2f}", f"{port_net_pct:+.1f}%")
        c2.metric("Portfolio Max DD", f"{port_dd_pct:.1f}%")
        c3.metric("Green Months", f"{port_green}/{port_tot_m}")
        c4.metric("Avg Monthly Return", f"{port_m_ret.mean():.2f}%" if port_tot_m > 0 else "0.0%")
        c5.metric("Max Simultaneous Trades", f"{max_concurrent} / {len(port_keys)}")

        pcol1, pcol2 = st.columns([2, 1])
        with pcol1:
            st.line_chart(port_eq)
        with pcol2:
            pm_df = port_m_ret.reset_index()
            pm_df.columns = ["Month", "Portfolio Return %"]
            pm_df["Month"] = pm_df["Month"].dt.strftime("%Y-%m")
            pm_df["Portfolio Return %"] = pm_df["Portfolio Return %"].round(2)
            st.dataframe(pm_df, use_container_width=True, hide_index=True)

    st.subheader("3. Inspect Single Pair Details")
    selected_key = st.selectbox("Select Pair", list(details.keys()))
    detail = details[selected_key]

    col1, col2 = st.columns([2, 1])
    with col1:
        st.line_chart(detail["equity"])
    with col2:
        m_df = detail["monthly"].reset_index()
        m_df.columns = ["Month", "Return %"]
        m_df["Month"] = m_df["Month"].dt.strftime("%Y-%m")
        m_df["Return %"] = m_df["Return %"].round(2)
        st.dataframe(m_df, use_container_width=True, hide_index=True)

    st.dataframe(detail["trades"], use_container_width=True, hide_index=True)