"""
Gold Scalper (cloud) - trades XAUUSD on M5 through MetaApi.

Same logic as MochamaGoldScalper.mq5:
  setups  : EMA9/21 cross, or pullback into EMA21 with rejection candle
  filters : EMA200 (M5) trend, EMA50 (M15) slope, RSI(7), spread, session, daily loss cap
  exits   : SL 1.2x ATR14, TP 1.5R, breakeven at 1R, then ATR trailing

Runs as a long loop (one GitHub Actions job ~5h45m, the next queued job continues).
Env: METAAPI_TOKEN, METAAPI_ACCOUNT_ID, METAAPI_REGION (default london)
"""
import os
import sys
import time
import json
import math
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd

# ---------------- settings ----------------
SYMBOL = os.getenv("SCALP_SYMBOL", "XAUUSDm")
TF, TF_MIN = "5m", 5
TREND_TF = "15m"
FAST, SLOW, TREND_EMA, HTF_EMA = 9, 21, 200, 50
RSI_N = 7
RSI_BUY_MIN, RSI_BUY_MAX = 52, 75
RSI_SELL_MAX, RSI_SELL_MIN = 48, 25
ATR_N = 14
SL_ATR = 1.2
TP_R = 1.5
RISK_PCT = float(os.getenv("SCALP_RISK_PCT", "1.0"))
MAX_DAILY_LOSS_PCT = 3.0
MAX_OPEN = 1
MAX_SPREAD_ATR = 0.20
BE_R = 1.0
TRAIL_ATR = 1.0
START_HOUR_UTC, END_HOUR_UTC, FRIDAY_CUTOFF_UTC = 7, 19, 18
MAGIC = 251225
COMMENT = "GoldScalpCloud"
LOOP_SECONDS = 15
RUN_FOR = timedelta(hours=5, minutes=45)

TOKEN = os.environ.get("METAAPI_TOKEN", "")
ACCOUNT = os.environ.get("METAAPI_ACCOUNT_ID", "")
REGION = os.getenv("METAAPI_REGION", "london")
CLIENT = f"https://mt-client-api-v1.{REGION}.agiliumtrade.ai/users/current/accounts/{ACCOUNT}"
MARKET = f"https://mt-market-data-client-api-v1.{REGION}.agiliumtrade.ai/users/current/accounts/{ACCOUNT}"
HDR = {"auth-token": TOKEN, "Accept": "application/json"}


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


def api(method, url, **kw):
    for attempt in range(3):
        try:
            r = requests.request(method, url, headers=HDR, timeout=60, **kw)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                log("API", method, url.split("/accounts/")[-1], r.status_code, r.text[:300])
                return None
            return r.json() if r.text else {}
        except requests.RequestException as e:
            log("API error", e)
            time.sleep(3)
    return None


# ---------------- data ----------------
def candles(tf, limit):
    data = api("GET", f"{MARKET}/historical-market-data/symbols/{SYMBOL}/timeframes/{tf}/candles",
               params={"limit": limit})
    if not data:
        return None
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


def closed_only(df, minutes):
    now = pd.Timestamp.now(tz="UTC")
    return df[df["time"] + pd.Timedelta(minutes=minutes) <= now].reset_index(drop=True)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# ---------------- strategy ----------------
def signal(m5, m15):
    if m5 is None or m15 is None or len(m5) < TREND_EMA + 5 or len(m15) < HTF_EMA + 5:
        return 0, 0.0
    c = m5["close"]
    f, s, t = ema(c, FAST), ema(c, SLOW), ema(c, TREND_EMA)
    r, a = rsi(c, RSI_N), atr(m5, ATR_N)
    h = ema(m15["close"], HTF_EMA)
    i = len(m5) - 1          # last closed M5 bar
    j = len(m15) - 1         # last closed M15 bar
    o1, h1, l1, c1 = m5["open"][i], m5["high"][i], m5["low"][i], c[i]
    hc = m15["close"][j]

    up = c1 > t[i] and hc > h[j] and h[j] > h[j - 1]
    dn = c1 < t[i] and hc < h[j] and h[j] < h[j - 1]
    rsi_buy = RSI_BUY_MIN <= r[i] <= RSI_BUY_MAX
    rsi_sell = RSI_SELL_MIN <= r[i] <= RSI_SELL_MAX

    cross_up = f[i - 1] <= s[i - 1] and f[i] > s[i]
    cross_dn = f[i - 1] >= s[i - 1] and f[i] < s[i]
    body, rng = abs(c1 - o1), (h1 - l1)
    pb_up = f[i] > s[i] and l1 <= s[i] and c1 > f[i] and c1 > o1 and body >= 0.3 * rng
    pb_dn = f[i] < s[i] and h1 >= s[i] and c1 < f[i] and c1 < o1 and body >= 0.3 * rng

    if up and rsi_buy and (cross_up or pb_up):
        return 1, float(a[i])
    if dn and rsi_sell and (cross_dn or pb_dn):
        return -1, float(a[i])
    return 0, float(a[i])


def in_session(now):
    if now.weekday() >= 5:
        return False
    if now.weekday() == 4 and now.hour >= FRIDAY_CUTOFF_UTC:
        return False
    return START_HOUR_UTC <= now.hour < END_HOUR_UTC


# ---------------- account ----------------
def my_positions():
    pos = api("GET", f"{CLIENT}/positions") or []
    return [p for p in pos if p.get("magic") == MAGIC and p.get("symbol") == SYMBOL]


def daily_loss_hit(info):
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    fmt = "%Y-%m-%dT%H:%M:%S.000Z"
    deals = api("GET", f"{CLIENT}/history-deals/time/{start.strftime(fmt)}/{now.strftime(fmt)}") or []
    realized = sum((d.get("profit", 0) + d.get("commission", 0) + d.get("swap", 0))
                   for d in deals if d.get("magic") == MAGIC)
    equity = info.get("equity", 0)
    floating = equity - info.get("balance", equity)
    day_start = info.get("balance", 0) - realized
    if day_start <= 0:
        return False
    loss_pct = -(realized + floating) / day_start * 100
    return loss_pct >= MAX_DAILY_LOSS_PCT


def lots_for(spec, info, sl_dist):
    contract = spec.get("contractSize", 100)
    step = spec.get("volumeStep", 0.01) or 0.01
    vmin, vmax = spec.get("minVolume", 0.01), spec.get("maxVolume", 100)
    risk_money = info["balance"] * RISK_PCT / 100
    loss_per_lot = sl_dist * contract          # USD account, gold quoted in USD
    lots = math.floor(risk_money / loss_per_lot / step) * step
    if lots < vmin:
        return 0
    return round(min(lots, vmax), 2)


def trade(body):
    body.setdefault("magic", MAGIC)
    res = api("POST", f"{CLIENT}/trade", json=body)
    ok = res is not None and res.get("stringCode") in ("TRADE_RETCODE_DONE", "TRADE_RETCODE_PLACED", "TRADE_RETCODE_NO_CHANGES")
    log("TRADE", body.get("actionType"), "->", (res or {}).get("stringCode"), (res or {}).get("message", ""))
    return ok


def manage(spec, a):
    digits = spec.get("digits", 3)
    point = 10 ** -digits
    price = api("GET", f"{CLIENT}/symbols/{SYMBOL}/current-price")
    if not price:
        return
    for p in my_positions():
        sl, tp, op = p.get("stopLoss"), p.get("takeProfit"), p["openPrice"]
        if not sl:
            continue
        new = sl
        if p["type"] == "POSITION_TYPE_BUY":
            px = price["bid"]
            if sl < op:
                if px - op >= (op - sl) * BE_R:
                    new = op + 5 * point
            elif TRAIL_ATR > 0 and px - a * TRAIL_ATR > sl + a * 0.1:
                new = px - a * TRAIL_ATR
            if new > sl:
                trade({"actionType": "POSITION_MODIFY", "positionId": p["id"],
                       "stopLoss": round(new, digits), "takeProfit": tp})
        else:
            px = price["ask"]
            if sl > op:
                if op - px >= (sl - op) * BE_R:
                    new = op - 5 * point
            elif TRAIL_ATR > 0 and px + a * TRAIL_ATR < sl - a * 0.1:
                new = px + a * TRAIL_ATR
            if new < sl:
                trade({"actionType": "POSITION_MODIFY", "positionId": p["id"],
                       "stopLoss": round(new, digits), "takeProfit": tp})


def try_enter(sig, a, spec, info):
    price = api("GET", f"{CLIENT}/symbols/{SYMBOL}/current-price")
    if not price:
        return
    bid, ask = price["bid"], price["ask"]
    if ask - bid > a * MAX_SPREAD_ATR:
        log(f"skip: spread {ask - bid:.3f} > {a * MAX_SPREAD_ATR:.3f}")
        return
    digits = spec.get("digits", 3)
    stops = (spec.get("stopsLevel", 0) + 2) * 10 ** -digits
    sl_dist = max(a * SL_ATR, stops)
    lots = lots_for(spec, info, sl_dist)
    if lots <= 0:
        log(f"skip: balance too small for {RISK_PCT}% risk (stop {sl_dist:.2f})")
        return
    if sig > 0:
        body = {"actionType": "ORDER_TYPE_BUY", "symbol": SYMBOL, "volume": lots,
                "stopLoss": round(ask - sl_dist, digits), "takeProfit": round(ask + sl_dist * TP_R, digits)}
    else:
        body = {"actionType": "ORDER_TYPE_SELL", "symbol": SYMBOL, "volume": lots,
                "stopLoss": round(bid + sl_dist, digits), "takeProfit": round(bid - sl_dist * TP_R, digits)}
    body.update({"comment": COMMENT, "slippage": 30})
    log("ENTRY", "BUY" if sig > 0 else "SELL", lots, body)
    trade(body)


# ---------------- main loop ----------------
def main():
    if not TOKEN or not ACCOUNT:
        log("Missing METAAPI_TOKEN or METAAPI_ACCOUNT_ID")
        sys.exit(1)
    spec = api("GET", f"{CLIENT}/symbols/{SYMBOL}/specification")
    info = api("GET", f"{CLIENT}/account-information")
    if not spec or not info:
        log("Could not reach the MT5 account (is it deployed and connected?)")
        sys.exit(1)
    log(f"Connected: {info.get('broker')} {info.get('server')} balance {info.get('balance')} {info.get('currency')}")
    if info.get("currency") != "USD":
        log("Account currency is not USD; lot sizing assumes USD. Stopping.")
        sys.exit(1)

    started = datetime.now(timezone.utc)
    last_bar = None
    last_atr = 0.0
    while datetime.now(timezone.utc) - started < RUN_FOR:
        try:
            now = datetime.now(timezone.utc)
            if last_atr > 0:
                manage(spec, last_atr)

            # act once per closed M5 bar, a few seconds after it closes
            bar_open = now.replace(second=0, microsecond=0) - timedelta(minutes=now.minute % TF_MIN)
            closed_bar = bar_open - timedelta(minutes=TF_MIN)
            if closed_bar != last_bar and (now - bar_open).total_seconds() >= 3:
                m5 = candles(TF, 400)
                m15 = candles(TREND_TF, 150)
                if m5 is not None and m15 is not None:
                    m5, m15 = closed_only(m5, TF_MIN), closed_only(m15, 15)
                    last_bar = closed_bar
                    sig, a = signal(m5, m15)
                    if a > 0:
                        last_atr = a
                    if sig and in_session(now):
                        info = api("GET", f"{CLIENT}/account-information") or info
                        if daily_loss_hit(info):
                            log("daily loss limit hit - no new trades today")
                        elif len(my_positions()) >= MAX_OPEN:
                            log("signal ignored: trade already open")
                        else:
                            try_enter(sig, a, spec, info)
                    else:
                        log(f"bar {closed_bar:%H:%M} signal={sig} session={in_session(now)}")
        except Exception as e:  # keep running
            log("loop error", repr(e))
        time.sleep(LOOP_SECONDS)
    log("Run window finished; next job continues.")


if __name__ == "__main__":
    main()
