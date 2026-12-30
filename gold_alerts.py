"""
Gold scalp alerts (private DM to Dan) - top-down, multi-strategy, multi-timeframe.

1. Analysis (higher TFs): 4H and 1H must agree on direction
   (close vs EMA50, EMA50 vs EMA200, EMA50 sloping that way).
2. Entry TFs 30M, 15M, 5M: 18 strategies vote on the last closed candle:
   the 12 from signal_bot.py (Trend, EMA/RSI/MACD, Support/Resistance,
   Breakout & Retest, Liquidity Sweep, Fair Value Gap, Order Block,
   SMC BOS/CHoCH, CRT, Price Action, Chart Patterns, ICT) plus
   EMA scalp (9/21 cross or EMA21 pullback), Fibonacci golden zone,
   Bollinger Bands, Stochastic, Asian range breakout, Daily pivots.
   A setup needs MIN_VOTES (5) agreeing with the bias and more than oppose.
3. Confirmation on the next lower TF (30M->15M, 15M->5M, 5M->1M).
4. Filters: London/New York session, high-impact USD news (30 min), spread-free.
5. Follow-up: every TP1/TP2/TP3, stop loss or breakeven exit is sent as a reply to the alert.
6. Alert: entry, structure SL (capped 0.6-1.5 ATR), TP1 1R, TP2 2R, TP3 3R,
   and the strategies that agreed.

Data: TradingView OANDA:XAUUSD. Env: TELEGRAM_BOT_TOKEN, TELEGRAM_PRIVATE_CHAT_ID, TELEGRAM_GROUP_CHAT_ID.
State: gold_alerts_state.json (last alerted bar per TF).
"""
import os
import json
from datetime import datetime, timezone

import numpy as np
import requests
import pandas as pd

import tv
import signal_bot as sb

tv.RES.setdefault("1M", "1")

SYMBOL = "OANDA:XAUUSD"
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_PRIVATE_CHAT_ID", "")
GROUP_ID = os.environ.get("TELEGRAM_GROUP_CHAT_ID", "")   # Dan's community, also gets every alert
CHATS = [c for c in (CHAT_ID, GROUP_ID) if c]
STATE = "gold_alerts_state.json"

MIN = {"1M": 1, "5M": 5, "15M": 15, "30M": 30, "1H": 60, "4H": 240}
ENTRY_TFS = [("30M", "15M"), ("15M", "5M"), ("5M", "1M")]   # (entry, confirm)
MIN_VOTES = 6   # A+ only (Dan, 2026-12-30)
GREEN, RED = "\U0001F7E2", "\U0001F534"   # kept outside f-strings for Python 3.11
DAILY_MAX = 999 # no daily cap on A+ gold (Dan, 2026-12-30)
START_H, END_H, FRI_CUT = 4, 19, 18     # UTC (start 07:00 EAT, loosened 2026-12-28)


# ---------------------------------------------------------------- data
def prep(df):
    df = df.copy()
    df.index.name = "time"
    return sb.add_indicators(df)


def closed(df, tf, upto):
    return df[df.index + pd.Timedelta(minutes=MIN[tf]) <= upto]


def in_session(now):
    if now.weekday() >= 5 or (now.weekday() == 4 and now.hour >= FRI_CUT):
        return False
    return START_H <= now.hour < END_H


# ---------------------------------------------------------------- extra strategies (+1 / -1 / 0)
def s_ema_scalp(df, ctx):
    x, p = df.iloc[-1], df.iloc[-2]
    body, rng = abs(x.Close - x.Open), x.High - x.Low
    if p.ema9 <= p.ema21 < x.ema9 or (x.ema9 > x.ema21 and x.Low <= x.ema21 and x.Close > x.ema9
                                       and x.Close > x.Open and body >= 0.3 * rng):
        return 1
    if p.ema9 >= p.ema21 > x.ema9 or (x.ema9 < x.ema21 and x.High >= x.ema21 and x.Close < x.ema9
                                       and x.Close < x.Open and body >= 0.3 * rng):
        return -1
    return 0


def s_fibonacci(df, ctx):
    """Pullback into the 50-61.8% zone of the last swing leg, rejected."""
    if not ctx["highs"] or not ctx["lows"]:
        return 0
    (ih, h), (il, l) = ctx["highs"][-1], ctx["lows"][-1]
    x = df.iloc[-1]
    leg = h - l
    if leg <= 0:
        return 0
    if il < ih:   # up leg, buy the retracement
        z_top, z_bot = h - 0.5 * leg, h - 0.618 * leg
        if x.Low <= z_top and x.Close > z_bot and x.Close > x.Open:
            return 1
    else:         # down leg, sell the retracement
        z_bot, z_top = l + 0.5 * leg, l + 0.618 * leg
        if x.High >= z_bot and x.Close < z_top and x.Close < x.Open:
            return -1
    return 0


def s_bollinger(df, ctx):
    c = df.Close
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    lo, hi = mid - 2 * sd, mid + 2 * sd
    x = df.iloc[-1]
    if x.Low <= lo.iloc[-1] and x.Close > lo.iloc[-1] and x.Close > x.Open:
        return 1
    if x.High >= hi.iloc[-1] and x.Close < hi.iloc[-1] and x.Close < x.Open:
        return -1
    return 0


def s_stochastic(df, ctx):
    ll, hh = df.Low.rolling(14).min(), df.High.rolling(14).max()
    k = (100 * (df.Close - ll) / (hh - ll).replace(0, np.nan)).rolling(3).mean()
    d = k.rolling(3).mean()
    if k.iloc[-2] <= d.iloc[-2] and k.iloc[-1] > d.iloc[-1] and k.iloc[-2] < 30:
        return 1
    if k.iloc[-2] >= d.iloc[-2] and k.iloc[-1] < d.iloc[-1] and k.iloc[-2] > 70:
        return -1
    return 0


def s_asian_breakout(df, ctx):
    """Break of the Asian session (00-07 UTC) range during London/NY."""
    t = df.index[-1]
    if t.hour < 7:
        return 0
    day = df[(df.index >= t.normalize()) & (df.index < t.normalize() + pd.Timedelta(hours=7))]
    if len(day) < 3:
        return 0
    hi, lo = day.High.max(), day.Low.min()
    p, x = df.iloc[-2], df.iloc[-1]
    if p.Close <= hi < x.Close:
        return 1
    if p.Close >= lo > x.Close:
        return -1
    return 0


def s_pivots(df, ctx):
    """Bounce off yesterday's classic pivot / S1 / R1."""
    piv = ctx.get("pivots")
    if not piv:
        return 0
    x, atr = df.iloc[-1], df.atr.iloc[-1]
    for lvl in (piv["S1"], piv["P"], piv["S2"]):
        if abs(x.Low - lvl) < 0.3 * atr and x.Close > lvl and x.Close > x.Open:
            return 1
    for lvl in (piv["R1"], piv["P"], piv["R2"]):
        if abs(x.High - lvl) < 0.3 * atr and x.Close < lvl and x.Close < x.Open:
            return -1
    return 0


STRATEGIES = dict(sb.STRATEGIES)
STRATEGIES.update({
    "EMA Scalp": s_ema_scalp, "Fibonacci 50-61.8": s_fibonacci, "Bollinger Bands": s_bollinger,
    "Stochastic": s_stochastic, "Asian Range Breakout": s_asian_breakout, "Daily Pivots": s_pivots,
})


# ---------------------------------------------------------------- engine
def bias(df):
    if df is None or len(df) < 210:
        return 0
    x, e50 = df.iloc[-1], df.ema50
    if x.Close > x.ema50 > x.ema200 and e50.iloc[-1] > e50.iloc[-4]:
        return 1
    if x.Close < x.ema50 < x.ema200 and e50.iloc[-1] < e50.iloc[-4]:
        return -1
    return 0


def pivots(h1, upto):
    days = h1[h1.index < upto.normalize()]
    if days.empty:
        return None
    y = days[days.index >= days.index[-1].normalize()]
    H, L, C = y.High.max(), y.Low.min(), y.Close.iloc[-1]
    P = (H + L + C) / 3
    return {"P": P, "R1": 2 * P - L, "S1": 2 * P - H, "R2": P + (H - L), "S2": P - (H - L)}


def votes(df, tf, piv):
    highs, lows = sb.swings(df)
    ctx = {"highs": highs, "lows": lows, "tf": tf, "pivots": piv}
    out = {}
    for name, fn in STRATEGIES.items():
        try:
            v = fn(df, ctx)
        except Exception:
            v = 0
        if v:
            out[name] = int(v)
    return out


def confirm(df, side):
    if df is None or len(df) < 30:
        return False
    x = df.iloc[-1]
    if side == 1:
        return x.Close > x.Open and x.Close > x.ema9 and x.ema9 > x.ema21
    return x.Close < x.Open and x.Close < x.ema9 and x.ema9 < x.ema21


def evaluate(data, upto):
    b4, b1 = bias(data["4H"]), bias(data["1H"])
    trend = b4 if b4 != 0 and b4 == b1 else 0
    piv = pivots(data["1H"], upto)
    hits = []
    for etf, ctf in ENTRY_TFS:
        df = data[etf]
        if len(df) < 220:
            continue
        v = votes(df, etf, piv)
        for side in (1, -1):
            agree = [n for n, s in v.items() if s == side]
            against = [n for n, s in v.items() if s == -side]
            if len(agree) < MIN_VOTES or len(agree) <= len(against) or not confirm(data[ctf], side):
                continue
            rev = side != trend
            # counter-trend (Dan, 2026-12-29): needs a structure break plus a sweep/CRT/pattern/price-action trigger
            if rev and not ("SMC Structure (BOS)" in agree and sb.REV_TRIGGERS & set(agree)):
                continue
            hits.append({"tf": etf, "ctf": ctf, "side": side, "agree": agree, "reversal": rev,
                         "bar": str(df.index[-1]), "df": df})
    return b4, b1, hits


def levels(df, side, entry):
    atr = float(df.atr.iloc[-1])
    recent = df.iloc[-5:]
    if side == 1:
        sl = float(recent.Low.min()) - 0.1 * atr
        sl = min(max(sl, entry - 1.5 * atr), entry - 0.6 * atr)
    else:
        sl = float(recent.High.max()) + 0.1 * atr
        sl = max(min(sl, entry + 1.5 * atr), entry + 0.6 * atr)
    r = abs(entry - sl)
    return sl, [entry + side * k * r for k in (1, 2, 3)]


# ---------------------------------------------------------------- telegram
def send(text, reply_to=None):
    """Post to Dan's private chat and his community. Returns {chat_id: message_id}."""
    if isinstance(reply_to, int):          # alerts sent before group posting began
        reply_to = {CHAT_ID: reply_to}
    out = {}
    for chat in CHATS:
        data = {"chat_id": chat, "text": text}
        rid = (reply_to or {}).get(chat)
        if reply_to is not None and rid is None:
            continue                       # follow-ups only go where the alert went
        if rid:
            data["reply_to_message_id"] = rid
            data["allow_sending_without_reply"] = True
        r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", data=data, timeout=15)
        print("telegram", chat, r.status_code, r.text[:150])
        if r.ok:
            out[chat] = r.json()["result"]["message_id"]
    return out


# ---------------------------------------------------------------- trade follow-up (TP / SL / breakeven)
def log_close(st, t, result):
    """Closed gold alerts, read by signal_bot's daily/weekly/monthly results. Counted at the highest TP reached."""
    side = t["side"]
    if result == "TP3":
        move = abs(t["tps"][2] - t["entry"])
    elif result == "SL":
        move = -abs(t["entry"] - t["sl"])
    else:
        move = 0.0
    st.setdefault("closed", []).append({
        "pair": "XAUUSD", "tf": "GOLD", "side": "BUY" if side == 1 else "SELL", "result": result,
        "pips": round(move / 0.1, 1), "usd": round(move, 2),   # 0.01 lot gold = 1 oz, $1 per $1 move
        "closed": datetime.now(timezone.utc).isoformat()})
    st["closed"] = st["closed"][-500:]


def manage_trades(st, m1):
    """Walk 1M candles since the last check for each open alert and report every TP / SL hit."""
    still = []
    for t in st.get("trades", []):
        side, entry = t["side"], t["entry"]
        word = "BUY" if side == 1 else "SELL"
        bars = m1[m1.index > pd.Timestamp(t["checked"])]
        done = False
        for ts, r in bars.iterrows():
            stop = entry if t["hit"] >= 1 else t["sl"]
            if (side == 1 and r.Low <= stop) or (side == -1 and r.High >= stop):
                if t["hit"] >= 1:
                    msg = (f"GOLD {word} closed at breakeven ({stop:.2f}) after TP{t['hit']}. "
                           "If you took partials at TP, that's banked; the rest closes flat.")
                else:
                    msg = f"GOLD {word} STOP LOSS hit at {stop:.2f}. Result: -1R."
                send(msg, t.get("msg_id"))
                log_close(st, t, "TP3" if t["hit"] == 3 else f"BE after TP{t['hit']}" if t["hit"] else "SL")
                done = True
                break
            while t["hit"] < 3 and ((side == 1 and r.High >= t["tps"][t["hit"]]) or
                                    (side == -1 and r.Low <= t["tps"][t["hit"]])):
                t["hit"] += 1
                n = t["hit"]
                extra = " Move SL to entry now." if n == 1 else (" Trail SL to TP1." if n == 2 else " Trade complete.")
                send(f"GOLD {word} TP{n} hit at {t['tps'][n - 1]:.2f} (+{n}R).{extra}", t.get("msg_id"))
            if t["hit"] == 3:
                log_close(st, t, "TP3")
                done = True
                break
            t["checked"] = str(ts)
        if not done and len(bars):
            t["checked"] = str(bars.index[-1])
        if not done and pd.Timestamp(t["checked"]) - pd.Timestamp(t["opened"]) > pd.Timedelta(hours=24):
            send(f"GOLD {word} from {t['entry']:.2f} still open after 24h with no SL/TP hit. "
                 f"I'm no longer tracking it; manage it by hand.", t.get("msg_id"))
            log_close(st, t, f"Expired after TP{t['hit']}" if t["hit"] else "Expired")
            done = True
        if not done:
            still.append(t)
    st["trades"] = still


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def main():
    now = pd.Timestamp(datetime.now(timezone.utc))
    st = load_state()
    if st.get("trades"):
        raw = tv.get_bars(SYMBOL, "1M", n=600)
        if not raw.empty:
            manage_trades(st, closed(raw, "1M", now))
            json.dump(st, open(STATE, "w"))
    if not in_session(now):
        print("outside session", now.isoformat())
        return
    data = {}
    for tf in ["4H", "1H", "30M", "15M", "5M", "1M"]:
        raw = tv.get_bars(SYMBOL, tf, n=400 if tf != "1H" else 600)
        if raw.empty:
            print("no data", tf)
            return
        data[tf] = closed(prep(raw), tf, now)
    if now - data["1M"].index[-1] > pd.Timedelta(minutes=15):
        print("stale data, market likely closed", data["1M"].index[-1])
        return
    blocked = sb.news_block("XAUUSD", sb.load_news())
    if blocked:
        print("news block:", blocked)
        return
    b4, b1, hits = evaluate(data, now)
    print(now.isoformat(), "bias 4H", b4, "1H", b1, "hits", [(h["tf"], len(h["agree"])) for h in hits])
    fresh = [h for h in hits if st.get(h["tf"]) != h["bar"]]
    day = str(now.tz_convert("Africa/Nairobi").date())
    if st.get("day") != day:
        st["day"], st["day_count"] = day, 0
    if st["day_count"] >= DAILY_MAX:
        return
    if not fresh:
        return
    best = max(fresh, key=lambda h: (not h["reversal"], MIN[h["tf"]], len(h["agree"])))
    side = best["side"]
    entry = float(data["1M"].Close.iloc[-1])
    sl, tps = levels(best["df"], side, entry)
    word = "BUY" if side == 1 else "SELL"
    trend = "up" if side == 1 else "down"
    also = [h["tf"] for h in fresh if h is not best]
    text = (
        f"{GREEN if side == 1 else RED} XAUUSD {word}{' (Reversal)' if best['reversal'] else ''}\n\n"
        f"Entry: {entry:.2f}\n"
        f"SL: {sl:.2f}\n\n"
        f"TP1: {tps[0]:.2f}\nTP2: {tps[1]:.2f}\nTP3: {tps[2]:.2f}\n\n"
        "Risk 2% of trade"
    )
    mid = send(text)
    if mid:
        st["day_count"] = st.get("day_count", 0) + 1
        for h in fresh:
            st[h["tf"]] = h["bar"]
        st.setdefault("trades", []).append({
            "side": side, "entry": entry, "sl": sl, "tps": tps, "hit": 0, "msg_id": mid,
            "opened": str(data["1M"].index[-1]), "checked": str(data["1M"].index[-1])})
        json.dump(st, open(STATE, "w"))


if __name__ == "__main__":
    main()
