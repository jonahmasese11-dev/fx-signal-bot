"""
Gold scalp alerts (private DM to Dan) - top-down, multi-timeframe.

1. Analysis (higher TFs): 4H and 1H must agree on direction
   (close vs EMA50, EMA50 vs EMA200, EMA50 sloping that way).
2. Entry setups on 30M, 15M and 5M: EMA9/21 cross or pullback into EMA21
   with a rejection candle, RSI(7) in the momentum zone, with the bias.
3. Confirmation on the next lower TF (30M->15M, 15M->5M, 5M->1M):
   last closed candle closes in the trade direction, above/below EMA9,
   with EMA9 on the right side of EMA21.
4. Alert: entry, SL (1.2x ATR14 of the entry TF), TP 1.5R, breakeven level.

Data: TradingView OANDA:XAUUSD, closed candles only.
Session: 07:00-19:00 UTC Mon-Fri (10am-10pm Nairobi), Friday cutoff 18:00 UTC.
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_PRIVATE_CHAT_ID
State: gold_alerts_state.json (last alerted bar per TF)
"""
import os
import json
from datetime import datetime, timezone

import requests
import pandas as pd

import tv
from scalper import ema, rsi, atr, in_session

tv.RES.setdefault("1M", "1")

SYMBOL = "OANDA:XAUUSD"
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_PRIVATE_CHAT_ID", "")
STATE = "gold_alerts_state.json"

MIN = {"1M": 1, "5M": 5, "15M": 15, "30M": 30, "1H": 60, "4H": 240}
ENTRY_TFS = [("30M", "15M"), ("15M", "5M"), ("5M", "1M")]   # (entry, confirm)
SL_ATR, TP_R = 1.2, 1.5
RSI_BUY = (52, 75)
RSI_SELL = (25, 48)


def bars(tf, upto=None):
    df = tv.get_bars(SYMBOL, tf, n=400)
    if df.empty:
        return None
    df = df.rename(columns=str.lower)
    df.index.name = "time"
    df = df.reset_index()
    upto = upto or pd.Timestamp.now(tz="UTC")
    return closed(df, tf, upto)


def closed(df, tf, upto):
    return df[df["time"] + pd.Timedelta(minutes=MIN[tf]) <= upto].reset_index(drop=True)


def bias(df):
    """+1 up, -1 down, 0 mixed, from a higher-TF frame."""
    if df is None or len(df) < 210:
        return 0
    c = df["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    i = len(df) - 1
    if c[i] > e50[i] > e200[i] and e50[i] > e50[i - 3]:
        return 1
    if c[i] < e50[i] < e200[i] and e50[i] < e50[i - 3]:
        return -1
    return 0


def setup(df, side):
    """Entry-TF trigger in the bias direction. Returns ATR or 0."""
    if df is None or len(df) < 60:
        return 0.0
    c = df["close"]
    f, s = ema(c, 9), ema(c, 21)
    r, a = rsi(c, 7), atr(df, 14)
    i = len(df) - 1
    o1, h1, l1, c1 = df["open"][i], df["high"][i], df["low"][i], c[i]
    body, rng = abs(c1 - o1), h1 - l1
    if side == 1:
        cross = f[i - 1] <= s[i - 1] and f[i] > s[i]
        pb = f[i] > s[i] and l1 <= s[i] and c1 > f[i] and c1 > o1 and body >= 0.3 * rng
        ok = RSI_BUY[0] <= r[i] <= RSI_BUY[1]
    else:
        cross = f[i - 1] >= s[i - 1] and f[i] < s[i]
        pb = f[i] < s[i] and h1 >= s[i] and c1 < f[i] and c1 < o1 and body >= 0.3 * rng
        ok = RSI_SELL[0] <= r[i] <= RSI_SELL[1]
    return float(a[i]) if ok and (cross or pb) else 0.0


def confirm(df, side):
    if df is None or len(df) < 30:
        return False
    c = df["close"]
    f, s = ema(c, 9), ema(c, 21)
    i = len(df) - 1
    o1, c1 = df["open"][i], c[i]
    if side == 1:
        return c1 > o1 and c1 > f[i] and f[i] > s[i]
    return c1 < o1 and c1 < f[i] and f[i] < s[i]


def evaluate(data):
    """data: dict tf->closed frame. Returns list of (entry_tf, confirm_tf, side, atr, bar_time)."""
    b4, b1 = bias(data["4H"]), bias(data["1H"])
    if b4 == 0 or b4 != b1:
        return b4, b1, []
    side = b4
    out = []
    for etf, ctf in ENTRY_TFS:
        a = setup(data[etf], side)
        if a and confirm(data[ctf], side):
            out.append((etf, ctf, side, a, data[etf]["time"].iloc[-1]))
    return b4, b1, out


def send(text):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text}, timeout=15)
    print("telegram:", r.status_code, r.text[:200])
    return r.ok


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def main():
    now = datetime.now(timezone.utc)
    if not in_session(now):
        print("outside session", now.isoformat())
        return
    data = {tf: bars(tf) for tf in ["4H", "1H", "30M", "15M", "5M", "1M"]}
    if any(v is None for v in data.values()):
        print("no data")
        return
    last = data["1M"]["time"].iloc[-1]
    if pd.Timestamp(now) - last > pd.Timedelta(minutes=15):
        print("stale data, market likely closed", last)
        return
    price = float(data["1M"]["close"].iloc[-1])
    b4, b1, hits = evaluate(data)
    print(now.isoformat(), "bias 4H", b4, "1H", b1, "hits", [(h[0], h[2]) for h in hits])
    st = load_state()
    fresh = [h for h in hits if st.get(h[0]) != str(h[4])]
    if not fresh:
        return
    etf, ctf, side, a, t = max(fresh, key=lambda h: MIN[h[0]])   # highest entry TF leads
    sl_d = SL_ATR * a
    sl = price - side * sl_d
    tp = price + side * TP_R * sl_d
    be = price + side * sl_d
    word = "BUY" if side == 1 else "SELL"
    also = [h[0] for h in fresh if h[0] != etf]
    trend = "up" if side == 1 else "down"
    text = (
        f"GOLD SCALP {word} (XAUUSDm)\n"
        f"Bias: 4H + 1H {trend}trend\n"
        f"Entry TF: {etf}, confirmed on {ctf}" + (f" (also {', '.join(also)})" if also else "") + "\n"
        f"Entry: {price:.2f} (market now)\n"
        f"SL: {sl:.2f}  ({sl_d:.2f} away)\n"
        f"TP: {tp:.2f}  (1:{TP_R:g})\n"
        f"Move SL to entry at {be:.2f}\n"
        f"Time: {pd.Timestamp(now).tz_convert('Africa/Nairobi'):%H:%M} Nairobi\n"
        f"Risk 1% max."
    )
    if send(text):
        for h in fresh:
            st[h[0]] = str(h[4])
        json.dump(st, open(STATE, "w"))


if __name__ == "__main__":
    main()
