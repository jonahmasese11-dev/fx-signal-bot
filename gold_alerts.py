"""
Gold scalp alerts - same setups as MochamaGoldScalper (EA) / scalper.py,
but instead of trading it sends a private Telegram alert to Dan with
entry, SL and TP so he can place the trade on his MT5 phone app.

Data: TradingView (OANDA:XAUUSD) M5 + M15, closed candles only.
Session: 07:00-19:00 UTC Mon-Fri (10am-10pm Nairobi), Friday cutoff 18:00 UTC.
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_PRIVATE_CHAT_ID
State: gold_alerts_state.json (last alerted bar, so nothing is sent twice)
"""
import os
import json
from datetime import datetime, timezone

import requests
import pandas as pd

import tv
from scalper import signal, in_session, SL_ATR, TP_R, BE_R

SYMBOL = "OANDA:XAUUSD"
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_PRIVATE_CHAT_ID", "")
STATE = "gold_alerts_state.json"


def bars(tf, minutes):
    df = tv.get_bars(SYMBOL, tf, n=400)
    if df.empty:
        return None
    df = df.rename(columns=str.lower).reset_index().rename(columns={"t": "time", "index": "time"})
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["time"] + pd.Timedelta(minutes=minutes) <= now].reset_index(drop=True)
    return df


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
    m5, m15 = bars("5M", 5), bars("15M", 15)
    if m5 is None or m15 is None:
        print("no data")
        return
    last = m5["time"].iloc[-1]
    if now - last.to_pydatetime() > pd.Timedelta(minutes=20):
        print("stale data, market likely closed", last)
        return
    side, a = signal(m5, m15)
    print(now.isoformat(), "bar", last, "side", side, "atr", round(a, 2))
    if side == 0:
        return
    st = load_state()
    key = str(last)
    if st.get("last_bar") == key:
        return
    entry = float(m5["close"].iloc[-1])
    sl_d = SL_ATR * a
    sl = entry - side * sl_d
    tp = entry + side * TP_R * sl_d
    be = entry + side * BE_R * sl_d
    word = "BUY" if side == 1 else "SELL"
    nairobi = (last + pd.Timedelta(minutes=5)).tz_convert("Africa/Nairobi").strftime("%H:%M")
    text = (
        f"GOLD SCALP {word} (XAUUSDm, M5)\n"
        f"Entry: {entry:.2f} (market now)\n"
        f"SL: {sl:.2f}  ({sl_d:.2f} away)\n"
        f"TP: {tp:.2f}  (1:{TP_R:g})\n"
        f"Move SL to entry at {be:.2f}\n"
        f"Candle closed {nairobi} Nairobi time.\n"
        f"Risk 1% max. Skip if price already moved past TP/2."
    )
    if send(text):
        st["last_bar"] = key
        json.dump(st, open(STATE, "w"))


if __name__ == "__main__":
    main()
