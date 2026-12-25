import os
import json
import time
import hmac
import hashlib
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv(filename=".env"):
    """Load KEY=VALUE pairs from .env in the same folder as this script."""
    env_path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_dotenv()

# ================= CONFIGURATION =================
MODE = os.getenv("BOT_MODE", "ALERT").upper()  # "ALERT", "TESTNET", or "LIVE"
IS_AUTO = MODE in ("TESTNET", "LIVE")

DATA_URL = "https://api.india.delta.exchange"  # Always use Live public candles
TRADE_URL = (
    "https://cdn-ind.testnet.deltaex.org"
    if MODE == "TESTNET"
    else "https://api.india.delta.exchange"
)

API_KEY = os.getenv("DELTA_API_KEY", "")
API_SECRET = os.getenv("DELTA_API_SECRET", "")

TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
TG_CHANNEL_ID = os.getenv("TG_CHANNEL_ID", "")
TG_HEARTBEAT = os.getenv("TG_HEARTBEAT", "true").lower() == "true"

REF_EQUITY_USD = float(os.getenv("EQUITY_USD", "100"))
LEVERAGE = int(os.getenv("LEVERAGE", "10"))

SYMBOLS = ["BTCUSD", "ETHUSD", "SOLUSD"]
RESOLUTION = "1h"
BAR_SECONDS = 3600
RISK_PCT = 0.005       # 0.5% risk (floors at 1 contract on $100)
INIT_SL_ATR = 2.5
TRAIL_ATR = 3.0
FILL_WAIT_SEC = 30

STATE_FILE = os.path.join(BASE_DIR, f"bot_state_1h_{MODE.lower()}.json")


# ================= TELEGRAM ALERTS =================
def send_telegram(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[{ts}] {msg}")
    if TG_BOT_TOKEN and TG_CHANNEL_ID:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={
                    "chat_id": TG_CHANNEL_ID,
                    "text": msg,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            if not r.ok:
                print(f"Telegram HTTP {r.status_code}: {r.text}")
        except Exception as e:
            print(f"Telegram error: {e}")


# ================= STATE PERSISTENCE =================
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            s = json.load(f)
            s.setdefault("positions", {})
            s.setdefault("pending", {})
            s.setdefault("trade_log", [])
            return s
    return {"positions": {}, "pending": {}, "trade_log": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ================= DELTA EXCHANGE API CLIENT =================
def delta_request(base_url: str, method: str, path: str, params=None, payload=None, auth=False):
    query_str = ""
    if params:
        query_str = "?" + "&".join(f"{k}={v}" for k, v in params.items())
    body_str = json.dumps(payload, separators=(",", ":")) if payload else ""

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "delta-squeeze-bot/1.0",
    }
    if auth:
        ts = str(int(time.time()))
        sig_payload = method.upper() + ts + path + query_str + body_str
        signature = hmac.new(
            API_SECRET.encode("utf-8"),
            sig_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        headers.update({
            "api-key": API_KEY,
            "timestamp": ts,
            "signature": signature,
        })

    r = requests.request(
        method,
        base_url + path + query_str,
        data=body_str if body_str else None,
        headers=headers,
        timeout=15,
    )
    if not r.ok:
        raise RuntimeError(f"Delta API {r.status_code} on {path}: {r.text}")
    return r.json()


def get_product_info(symbol: str):
    base = TRADE_URL if IS_AUTO else DATA_URL
    p = delta_request(base, "GET", f"/v2/products/{symbol}")["result"]
    return {
        "id": int(p["id"]),
        "contract_value": float(p["contract_value"]),
        "tick_size": float(p["tick_size"]),
    }


def get_best_quotes(symbol: str):
    base = TRADE_URL if IS_AUTO else DATA_URL
    q = delta_request(base, "GET", f"/v2/tickers/{symbol}")["result"].get("quotes", {})
    return float(q["best_bid"]), float(q["best_ask"])


def get_equity_usd() -> float:
    if not IS_AUTO:
        return REF_EQUITY_USD
    res = delta_request(TRADE_URL, "GET", "/v2/wallet/balances", auth=True)
    for asset in res.get("result", []):
        if asset.get("asset_symbol") in ("USD", "USDT"):
            return float(asset.get("available_balance", 0))
    return 0.0


def get_live_position_size(product_id: int) -> int:
    res = delta_request(TRADE_URL, "GET", "/v2/positions", params={"product_id": product_id}, auth=True)
    pos = res.get("result")
    if isinstance(pos, dict) and pos.get("size") is not None:
        return int(pos["size"])
    return 0


def set_product_leverage(product_id: int, leverage: int):
    try:
        delta_request(
            TRADE_URL, "POST", f"/v2/products/{product_id}/orders/leverage",
            payload={"leverage": str(leverage)}, auth=True,
        )
    except Exception as e:
        print(f"Leverage notice (product {product_id}): {e}")


def place_post_only_limit(product_id: int, side: str, size: int, limit_price: str):
    return delta_request(TRADE_URL, "POST", "/v2/orders", payload={
        "product_id": product_id,
        "size": size,
        "side": side,
        "order_type": "limit_order",
        "limit_price": limit_price,
        "post_only": True,
        "time_in_force": "gtc",
    }, auth=True)


def place_stop_loss(product_id: int, side: str, size: int, stop_price: str):
    return delta_request(TRADE_URL, "POST", "/v2/orders", payload={
        "product_id": product_id,
        "size": size,
        "side": side,
        "order_type": "market_order",
        "stop_order_type": "stop_loss_order",
        "stop_price": stop_price,
        "reduce_only": True,
    }, auth=True)


def cancel_order(product_id: int, order_id: int):
    try:
        delta_request(TRADE_URL, "DELETE", "/v2/orders", payload={"id": order_id, "product_id": product_id}, auth=True)
    except Exception:
        pass


def fetch_1h_candles(symbol: str, bars: int = 260) -> pd.DataFrame:
    end_ts = int(time.time())
    start_ts = end_ts - (bars * BAR_SECONDS)
    res = delta_request(DATA_URL, "GET", "/v2/history/candles", params={
        "symbol": symbol, "resolution": RESOLUTION, "start": start_ts, "end": end_ts
    })
    df = pd.DataFrame(res["result"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df.iloc[:-1].reset_index(drop=True)  # Drop currently forming 1H candle


def round_tick(price: float, tick: float) -> str:
    decimals = max(0, int(round(-np.log10(tick))))
    rounded = round(round(price / tick) * tick, decimals)
    return f"{rounded:.{decimals}f}"


# ================= STRATEGY INDICATORS =================
def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()

    high, low, close = d["high"], d["low"], d["close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1.0 / 14, adjust=False).mean()

    sma = close.rolling(20).mean()
    std = close.rolling(20).std()
    kc_mid = close.ewm(span=20, adjust=False).mean()
    d["squeeze_on"] = ((sma + 2.0 * std) < (kc_mid + 1.5 * d["atr"])) & ((sma - 2.0 * std) > (kc_mid - 1.5 * d["atr"]))
    d["recent_squeeze"] = d["squeeze_on"].rolling(6).max().fillna(0).astype(bool)

    d["donchian_high"] = high.shift(1).rolling(20).max()
    d["donchian_low"] = low.shift(1).rolling(20).min()
    return d


# ================= MAIN 1H EXECUTION / ALERT CYCLE =================
def run_cycle():
    if MODE not in ("ALERT", "TESTNET", "LIVE"):
        raise RuntimeError(f"Invalid BOT_MODE={MODE}. Must be ALERT, TESTNET, or LIVE.")
    if IS_AUTO and (not API_KEY or not API_SECRET):
        raise RuntimeError(f"BOT_MODE={MODE} requires DELTA_API_KEY and DELTA_API_SECRET in .env")

    state = load_state()
    equity = get_equity_usd()
    status_lines = []

    for sym in SYMBOLS:
        try:
            prod = get_product_info(sym)
            df = compute_signals(fetch_1h_candles(sym))
            row = df.iloc[-1]
            pos = state["positions"].get(sym)
            pend = state["pending"].get(sym)
            live_size = get_live_position_size(prod["id"]) if IS_AUTO else (1 if pos else 0)

            # 0. [AUTO ONLY] Check pending Post-Only Limit order from prior hour
            if IS_AUTO and pend is not None:
                if live_size != 0:
                    side = pend["side"]
                    fill_px = pend["limit_price"]
                    risk_dist = pend["init_risk"]
                    sl = fill_px - risk_dist if side == "LONG" else fill_px + risk_dist
                    sl_str = round_tick(sl, prod["tick_size"])
                    sl_res = place_stop_loss(prod["id"], "sell" if side == "LONG" else "buy", abs(live_size), sl_str)

                    state["positions"][sym] = {
                        "side": side, "entry": fill_px, "init_risk": risk_dist,
                        "sl": float(sl_str), "extreme": float(row["high"] if side == "LONG" else row["low"]),
                        "size": abs(live_size), "sl_order_id": sl_res["result"]["id"], "entry_time": str(row["time"]),
                    }
                    del state["pending"][sym]
                    pos = state["positions"][sym]
                    send_telegram(
                        f"🚀 <b>[{MODE}] {sym} {side} LIMIT FILLED</b>\n"
                        f"Fill: <b>{fill_px:.2f}</b> | Contracts: {abs(live_size)} ({LEVERAGE}x)\n"
                        f"Stop Loss: <b>{sl_str}</b> | Target: <b>Open (3.0x ATR Trail)</b>"
                    )
                else:
                    cancel_order(prod["id"], pend["order_id"])
                    del state["pending"][sym]
                    send_telegram(f"⌛ <b>[{MODE}] {sym} {pend['side']} Limit Expired</b> (Unfilled after 1H — Cancelled)")

            # 1. Manage open/tracked position
            if pos is not None:
                if IS_AUTO:
                    is_closed = (live_size == 0)
                else:
                    is_closed = (pos["side"] == "LONG" and row["low"] <= pos["sl"]) or (
                        pos["side"] == "SHORT" and row["high"] >= pos["sl"]
                    )

                if is_closed:
                    if IS_AUTO and pos.get("sl_order_id"):
                        cancel_order(prod["id"], pos["sl_order_id"])

                    pnl_per_unit = (pos["sl"] - pos["entry"]) if pos["side"] == "LONG" else (pos["entry"] - pos["sl"])
                    pnl_r = pnl_per_unit / pos["init_risk"]
                    est_usd = pnl_per_unit * pos.get("size", 1) * prod["contract_value"]
                    icon = "✅" if pnl_r >= 0 else "🛑"
                    label = "TRAILING STOP HIT (PROFIT)" if pnl_r >= 0 else "STOP LOSS HIT"

                    state["trade_log"].append({
                        "symbol": sym, "side": pos["side"],
                        "est_r": round(pnl_r, 2), "est_usd": round(est_usd, 2), "time": str(row["time"])
                    })
                    del state["positions"][sym]

                    send_telegram(
                        f"{icon} <b>[{MODE}] {sym} {pos['side']} — {label}</b>\n"
                        f"Entry: {pos['entry']:.2f} | Exit (SL): <b>{pos['sl']:.2f}</b>\n"
                        f"Est. PnL: <b>{pnl_r:+.2f}R (${est_usd:+.2f})</b>"
                    )
                    status_lines.append(f"• {sym}: Closed ({pnl_r:+.2f}R)")
                    continue

                # Tighten Chandelier ATR trailing stop
                old_sl = pos["sl"]
                if pos["side"] == "LONG":
                    pos["extreme"] = max(pos["extreme"], float(row["high"]))
                    pos["sl"] = max(pos["sl"], pos["extreme"] - float(row["atr"]) * TRAIL_ATR)
                else:
                    pos["extreme"] = min(pos["extreme"], float(row["low"]))
                    pos["sl"] = min(pos["sl"], pos["extreme"] + float(row["atr"]) * TRAIL_ATR)

                new_sl_str = round_tick(pos["sl"], prod["tick_size"])
                if float(new_sl_str) != old_sl:
                    pos["sl"] = float(new_sl_str)
                    if IS_AUTO:
                        if pos.get("sl_order_id"):
                            cancel_order(prod["id"], pos["sl_order_id"])
                        sl_side = "sell" if pos["side"] == "LONG" else "buy"
                        sl_res = place_stop_loss(prod["id"], sl_side, abs(live_size), new_sl_str)
                        pos["sl_order_id"] = sl_res["result"]["id"]
                        action_txt = "Trail Updated"
                    else:
                        action_txt = "MOVE STOP LOSS"

                    send_telegram(
                        f"🔄 <b>[{MODE}] {sym} {pos['side']} — {action_txt}</b>\n"
                        f"SL: {old_sl:.2f} → <b>{new_sl_str}</b> | Close: {row['close']:.2f}"
                    )
                status_lines.append(f"• {sym}: {'Open' if IS_AUTO else 'Tracking'} {pos['side']} (SL {pos['sl']:.2f})")

            # 2. Check for new 1H Squeeze + Trend breakout setup
            elif live_size == 0 and row["recent_squeeze"]:
                long_sig = (row["close"] > row["ema200"]) and (row["close"] > row["donchian_high"])
                short_sig = (row["close"] < row["ema200"]) and (row["close"] < row["donchian_low"])

                if long_sig or short_sig:
                    side = "LONG" if long_sig else "SHORT"
                    risk_dist = float(row["atr"]) * INIT_SL_ATR
                    contracts = max(1, int((equity * RISK_PCT) / (risk_dist * prod["contract_value"])))

                    best_bid, best_ask = get_best_quotes(sym)
                    limit_px = best_bid if side == "LONG" else best_ask
                    limit_str = round_tick(limit_px, prod["tick_size"])
                    sl = limit_px - risk_dist if side == "LONG" else limit_px + risk_dist
                    sl_str = round_tick(sl, prod["tick_size"])

                    if not IS_AUTO:
                        est_margin = (contracts * limit_px * prod["contract_value"]) / LEVERAGE
                        state["positions"][sym] = {
                            "side": side, "entry": float(limit_str), "init_risk": risk_dist,
                            "sl": float(sl_str), "extreme": float(row["high"] if side == "LONG" else row["low"]),
                            "size": contracts, "entry_time": str(row["time"]),
                        }
                        send_telegram(
                            f"🔔 <b>[SETUP READY] {sym} — {side} (1H Squeeze)</b>\n"
                            f"Suggested Limit: <b>{limit_str}</b> (Post-Only)\n"
                            f"Initial Stop Loss: <b>{sl_str}</b> (2.5x ATR)\n"
                            f"Target: <b>Open (3.0x ATR Trail)</b>\n"
                            f"Size: <b>{contracts} contract(s)</b> (~${est_margin:.2f} margin @ {LEVERAGE}x)"
                        )
                        status_lines.append(f"• {sym}: NEW {side} SETUP @ {limit_str}")
                    else:
                        set_product_leverage(prod["id"], LEVERAGE)
                        order_res = place_post_only_limit(
                            prod["id"], "buy" if side == "LONG" else "sell", contracts, limit_str
                        )
                        order_id = order_res["result"]["id"]

                        filled_size = 0
                        for _ in range(FILL_WAIT_SEC // 5):
                            time.sleep(5)
                            filled_size = get_live_position_size(prod["id"])
                            if filled_size != 0:
                                break

                        if filled_size != 0:
                            sl_res = place_stop_loss(prod["id"], "sell" if side == "LONG" else "buy", abs(filled_size), sl_str)
                            state["positions"][sym] = {
                                "side": side, "entry": float(limit_str), "init_risk": risk_dist,
                                "sl": float(sl_str), "extreme": float(row["high"] if side == "LONG" else row["low"]),
                                "size": abs(filled_size), "sl_order_id": sl_res["result"]["id"], "entry_time": str(row["time"]),
                            }
                            send_telegram(
                                f"🚀 <b>[{MODE}] {sym} {side} EXECUTED (Maker Limit)</b>\n"
                                f"Fill: <b>{limit_str}</b> | Contracts: {abs(filled_size)} ({LEVERAGE}x)\n"
                                f"Stop Loss: <b>{sl_str}</b> (2.5x ATR)\n"
                                f"Target: <b>Open (3.0x ATR Trail)</b>"
                            )
                            status_lines.append(f"• {sym}: NEW {side} @ {limit_str}")
                        else:
                            state["pending"][sym] = {
                                "side": side, "order_id": order_id,
                                "limit_price": float(limit_str), "init_risk": risk_dist, "size": contracts,
                            }
                            send_telegram(
                                f"⏳ <b>[{MODE}] {sym} {side} LIMIT PLACED (Post-Only)</b>\n"
                                f"Limit: <b>{limit_str}</b> | Contracts: {contracts} ({LEVERAGE}x)\n"
                                f"Waiting for fill (auto-cancels next 1H if unfilled)."
                            )
                            status_lines.append(f"• {sym}: Pending {side} Limit @ {limit_str}")
                else:
                    status_lines.append(f"• {sym}: Squeeze ON (No breakout)")
            else:
                status_lines.append(f"• {sym}: Flat (Close {row['close']:.2f})")

        except Exception as e:
            send_telegram(f"⚠️ <b>[{MODE}] {sym} Error:</b>\n<code>{e}</code>")
            status_lines.append(f"• {sym}: ERROR")

    save_state(state)

    if TG_HEARTBEAT:
        eq_str = f" (Eq: ${equity:,.2f})" if IS_AUTO else ""
        send_telegram(
            f"📊 <b>[{MODE}] 1H Scan Complete</b>{eq_str}\n" + "\n".join(status_lines)
        )


if __name__ == "__main__":
    run_cycle()