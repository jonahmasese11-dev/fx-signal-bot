"""
Multi-strategy forex signal bot (run every 5 minutes by GitHub Actions).

Each closed candle is checked by 12 strategies. Each one votes BUY (+1), SELL (-1) or nothing.
A signal is posted only when:
  * at least MIN_CONFLUENCE strategies agree,
  * the higher-level trend (EMA 200) agrees,
  * no high-impact news for the pair's currencies is within NEWS_BLOCK_MIN minutes.

Strategies: Trend, Indicators (EMA cross/RSI/MACD), Support & Resistance, Breakout & Retest,
Liquidity Sweep Reversal, Fair Value Gap, Order Block, SMC structure (BOS/CHoCH), CRT,
Price Action (engulfing/pin bar), Chart Patterns (double top/bottom), ICT (premium/discount + killzone).
Fundamentals: TradingView high-impact calendar used as a news filter.
Pro filters: ADX trend strength, no chasing (EMA21 stretch, RSI), stop clears spread, room to TP1
(no higher-timeframe level in the way), daily range not used up, max 2 trades on one USD direction,
no entries at Monday open, late Friday or rollover.
"""
import os, json, datetime as dt
import requests
import numpy as np
import pandas as pd
import tv

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "-1002390188490")   # World Business connect group (Dan, 2026-12-30)
DRY = bool(os.environ.get("DRY"))
BASE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE, "sent_signals.json")

MIN_CONFLUENCE = 3        # A+ only (Dan, 2026-12-30)
COOLDOWN_BARS = 6         # no repeat same-direction signal on a pair/timeframe within this many candles
NEWS_BLOCK_MIN = 30       # minutes before/after high-impact news to stay quiet

SYMBOLS = {"XAUUSD": "OANDA:XAUUSD", "BTCUSD": "BITSTAMP:BTCUSD", "EURUSD": "OANDA:EURUSD",
           "GBPUSD": "OANDA:GBPUSD", "USDJPY": "OANDA:USDJPY", "USDCHF": "OANDA:USDCHF",
           "AUDUSD": "OANDA:AUDUSD", "USDCAD": "OANDA:USDCAD", "NZDUSD": "OANDA:NZDUSD"}
CURRENCIES = {"XAUUSD": ["USD"], "BTCUSD": ["USD"], "EURUSD": ["EUR", "USD"], "GBPUSD": ["GBP", "USD"],
              "USDJPY": ["USD", "JPY"], "USDCHF": ["USD", "CHF"], "AUDUSD": ["AUD", "USD"],
              "USDCAD": ["USD", "CAD"], "NZDUSD": ["NZD", "USD"]}
# Day-trading timeframes, each confirmed by the next higher timeframe's trend
TIMEFRAMES = {"5M": 5, "15M": 15, "30M": 30, "1H": 60, "4H": 240}
HIGHER = {"5M": "1H", "15M": "1H", "30M": "4H", "1H": "4H", "4H": "1D"}
TF_MIN = {"5M": 5, "15M": 15, "30M": 30, "1H": 60, "4H": 240, "1D": 1440}
SCALP_TFS = {"5M", "15M"}   # scalp signals: tighter stop, marked SCALP


# ---------------------------------------------------------------- data
def fetch(symbol, tf):
    """TradingView candles. Returns (closed candles, live price, market_open)."""
    df = tv.get_bars(symbol, tf, 400)
    if df.empty:
        return df, None, False
    now = pd.Timestamp.now(tz="UTC")
    step = pd.Timedelta(minutes=TF_MIN[tf])
    live = float(df.Close.iloc[-1])
    if df.index[-1] + step > now:          # last candle still forming
        closed = df.iloc[:-1]
    else:
        closed = df
    # market is open if the newest data is recent
    market_open = (now - df.index[-1]) < step + pd.Timedelta(minutes=15)
    fresh = (now - (closed.index[-1] + step)) < pd.Timedelta(minutes=TF_MIN[tf] + 10) if len(closed) else False
    return closed, live, market_open and fresh


def add_indicators(df):
    c = df.Close
    df["ema9"] = c.ewm(span=9, adjust=False).mean()
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + g / l)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd"], df["macd_sig"] = macd, macd.ewm(span=9, adjust=False).mean()
    pc = c.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    ndm = dn.where((dn > up) & (dn > 0), 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    pdi, ndi = 100 * pdm / df["atr"], 100 * ndm / df["atr"]
    df["adx"] = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).ewm(alpha=1 / 14, adjust=False).mean()
    return df


def swings(df, k=2):
    """Confirmed fractal swing highs/lows: list of (index position, price)."""
    h, l = df.High.values, df.Low.values
    highs, lows = [], []
    for i in range(k, len(df) - k):
        if h[i] == max(h[i - k:i + k + 1]):
            highs.append((i, h[i]))
        if l[i] == min(l[i - k:i + k + 1]):
            lows.append((i, l[i]))
    return highs, lows


# ---------------------------------------------------------------- strategies (each returns +1, -1 or 0)
def s_trend(df, ctx):
    x = df.iloc[-1]
    if x.Close > x.ema50 > x.ema200:
        return 1
    if x.Close < x.ema50 < x.ema200:
        return -1
    return 0


def s_indicators(df, ctx):
    last3 = df.iloc[-4:]
    up = any(last3.ema9.iloc[i - 1] <= last3.ema21.iloc[i - 1] and last3.ema9.iloc[i] > last3.ema21.iloc[i] for i in range(1, 4))
    dn = any(last3.ema9.iloc[i - 1] >= last3.ema21.iloc[i - 1] and last3.ema9.iloc[i] < last3.ema21.iloc[i] for i in range(1, 4))
    x = df.iloc[-1]
    if up and 50 < x.rsi < 70 and x.macd > x.macd_sig:
        return 1
    if dn and 30 < x.rsi < 50 and x.macd < x.macd_sig:
        return -1
    return 0


def s_support_resistance(df, ctx):
    x, atr = df.iloc[-1], df.atr.iloc[-1]
    sup = [p for _, p in ctx["lows"][-8:-1]]
    res = [p for _, p in ctx["highs"][-8:-1]]
    if any(abs(x.Low - s) < 0.3 * atr and x.Close > s and x.Close > x.Open for s in sup):
        return 1
    if any(abs(x.High - r) < 0.3 * atr and x.Close < r and x.Close < x.Open for r in res):
        return -1
    return 0


def s_breakout_retest(df, ctx):
    x, atr = df.iloc[-1], df.atr.iloc[-1]
    n = len(df)
    for i, lvl in ctx["highs"][-6:]:
        broke = (df.Close.iloc[i + 1:n - 1] > lvl + 0.1 * atr).any()
        if broke and x.Low <= lvl + 0.3 * atr and x.Close > lvl:
            return 1
    for i, lvl in ctx["lows"][-6:]:
        broke = (df.Close.iloc[i + 1:n - 1] < lvl - 0.1 * atr).any()
        if broke and x.High >= lvl - 0.3 * atr and x.Close < lvl:
            return -1
    return 0


def s_liquidity_sweep(df, ctx):
    x = df.iloc[-1]
    if ctx["lows"]:
        sl = ctx["lows"][-1][1]
        if x.Low < sl and x.Close > sl and x.Close > x.Open:
            return 1
    if ctx["highs"]:
        sh = ctx["highs"][-1][1]
        if x.High > sh and x.Close < sh and x.Close < x.Open:
            return -1
    return 0


def s_fair_value_gap(df, ctx):
    x = df.iloc[-1]
    h, l = df.High.values, df.Low.values
    n = len(df)
    for i in range(n - 12, n - 2):
        if l[i] > h[i - 2]:  # bullish FVG between candle i-2 high and candle i low
            top, bot = l[i], h[i - 2]
            if x.Low <= top and x.Close > bot and x.Close > x.Open:
                return 1
        if h[i] < l[i - 2]:  # bearish FVG
            top, bot = l[i - 2], h[i]
            if x.High >= bot and x.Close < top and x.Close < x.Open:
                return -1
    return 0


def s_order_block(df, ctx):
    x, n = df.iloc[-1], len(df)
    o, c, h, l, atr = df.Open.values, df.Close.values, df.High.values, df.Low.values, df.atr.values
    for i in range(n - 25, n - 3):
        # bullish OB: last bearish candle before a 2-candle impulse > 1.5 ATR up
        if c[i] < o[i] and c[i + 2] - o[i + 1] > 1.5 * atr[i]:
            if l[i] <= x.Low <= h[i] and x.Close > l[i] and x.Close > x.Open:
                return 1
        if c[i] > o[i] and o[i + 1] - c[i + 2] > 1.5 * atr[i]:
            if l[i] <= x.High <= h[i] and x.Close < h[i] and x.Close < x.Open:
                return -1
    return 0


def s_smc_structure(df, ctx):
    """Break of structure / change of character on the last two candles."""
    if not ctx["highs"] or not ctx["lows"]:
        return 0
    sh, sl = ctx["highs"][-1][1], ctx["lows"][-1][1]
    p, x = df.iloc[-2], df.iloc[-1]
    if p.Close <= sh < x.Close:
        return 1
    if p.Close >= sl > x.Close:
        return -1
    return 0


def s_crt(df, ctx):
    """Candle Range Theory: sweep of previous candle's range then close back inside."""
    p, x = df.iloc[-2], df.iloc[-1]
    if x.Low < p.Low and p.Low < x.Close < p.High:
        return 1
    if x.High > p.High and p.Low < x.Close < p.High:
        return -1
    return 0


def s_price_action(df, ctx):
    p, x = df.iloc[-2], df.iloc[-1]
    body, rng = abs(x.Close - x.Open), x.High - x.Low
    if rng == 0:
        return 0
    lower_wick = min(x.Open, x.Close) - x.Low
    upper_wick = x.High - max(x.Open, x.Close)
    bull_engulf = p.Close < p.Open and x.Close > x.Open and x.Close >= p.Open and x.Open <= p.Close
    bear_engulf = p.Close > p.Open and x.Close < x.Open and x.Close <= p.Open and x.Open >= p.Close
    if bull_engulf or (lower_wick > 2 * body and lower_wick > 0.6 * rng):
        return 1
    if bear_engulf or (upper_wick > 2 * body and upper_wick > 0.6 * rng):
        return -1
    return 0


def s_chart_patterns(df, ctx):
    """Double bottom / double top with neckline break."""
    x, atr = df.iloc[-1], df.atr.iloc[-1]
    lows, highs = ctx["lows"][-4:], ctx["highs"][-4:]
    if len(lows) >= 2:
        (i1, a), (i2, b) = lows[-2], lows[-1]
        between = [p for j, p in ctx["highs"] if i1 < j < i2]
        if abs(a - b) < 0.5 * atr and between and x.Close > max(between) >= df.Close.iloc[-2]:
            return 1
    if len(highs) >= 2:
        (i1, a), (i2, b) = highs[-2], highs[-1]
        between = [p for j, p in ctx["lows"] if i1 < j < i2]
        if abs(a - b) < 0.5 * atr and between and x.Close < min(between) <= df.Close.iloc[-2]:
            return -1
    return 0


def s_ict(df, ctx):
    """ICT: buy in discount / sell in premium of the 50-candle range, with displacement, in a killzone."""
    x = df.iloc[-1]
    hour = df.index[-1].tz_convert("UTC").hour if df.index.tz is not None else df.index[-1].hour
    killzone = ctx["tf"] == "1D" or 7 <= hour <= 10 or 12 <= hour <= 15
    rng = df.iloc[-50:]
    mid = (rng.High.max() + rng.Low.min()) / 2
    displacement = abs(x.Close - x.Open) > 1.0 * df.atr.iloc[-1]
    if killzone and displacement and x.Close > x.Open and x.Open < mid:
        return 1
    if killzone and displacement and x.Close < x.Open and x.Open > mid:
        return -1
    return 0


STRATEGIES = {
    "Trend": s_trend, "Indicators (EMA/RSI/MACD)": s_indicators, "Support/Resistance": s_support_resistance,
    "Breakout & Retest": s_breakout_retest, "Liquidity Sweep": s_liquidity_sweep, "Fair Value Gap": s_fair_value_gap,
    "Order Block": s_order_block, "SMC Structure (BOS)": s_smc_structure, "CRT": s_crt,
    "Price Action": s_price_action, "Chart Pattern": s_chart_patterns, "ICT": s_ict,
}


# ---------------------------------------------------------------- news filter
CAL_URL = "https://economic-calendar.tradingview.com/events"
CAL_COUNTRY = {"US": "USD", "EU": "EUR", "GB": "GBP", "JP": "JPY", "CH": "CHF", "AU": "AUD", "CA": "CAD", "NZ": "NZD"}


def load_calendar(days=3):
    """High-impact events from TradingView's economic calendar (raw dicts)."""
    now = dt.datetime.now(dt.timezone.utc)
    try:
        r = requests.get(CAL_URL, timeout=15, headers={"Origin": "https://www.tradingview.com"},
                         params={"from": (now - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                                 "to": (now + dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                                 "countries": ",".join(CAL_COUNTRY)})
        return [e for e in r.json().get("result", []) if e.get("importance", -1) >= 1]
    except Exception as e:
        print("calendar unavailable:", e)
        return []


def ev_time(e):
    return dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))


def load_news():
    out = []
    for e in load_calendar():
        try:
            out.append((ev_time(e), CAL_COUNTRY.get(e["country"], ""), e["title"]))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------- USD news warnings
INVERSE = ("unemployment", "jobless", "claims", "continuing")   # higher number = weaker USD
NEWS_WARN_MIN, NEWS_WARN_MAX = 25, 45   # warn this many minutes before the release


def _num(v):
    return f"{v:g}" if isinstance(v, (int, float)) else "n/a"


def usd_expectation(e):
    f, p = e.get("forecast"), e.get("previous")
    if not isinstance(f, (int, float)) or not isinstance(p, (int, float)) or f == p:
        return 0
    k = 1 if f > p else -1
    t = e["title"].lower()
    if any(w in t for w in INVERSE):
        k = -k
    if any(w in t for w in ("non farm", "inflation rate", "core pce", "interest rate", "gdp growth")):
        k *= 2                                     # headline releases count double
    return k


def _fmt_val(e, key):
    v, raw = e.get(key), e.get(key + "Raw")
    if not isinstance(v, (int, float)):
        return "n/a"
    unit = "%" if e.get("unit") == "%" else ""
    if isinstance(raw, (int, float)) and v and abs(raw / v - 1000) < 1:
        unit = "K"
    elif isinstance(raw, (int, float)) and v and abs(raw / v - 1e6) < 1:
        unit = "M"
    return f"{v:g}{unit}"


def news_warnings(state):
    """Post a warning about high-impact USD news 25-45 minutes before it is released."""
    warned = state.setdefault("_warned", [])
    now = dt.datetime.now(dt.timezone.utc)
    events = [e for e in load_calendar(days=1) if e.get("country") == "US"]
    due = {}
    for e in events:
        try:
            mins = (ev_time(e) - now).total_seconds() / 60
        except Exception:
            continue
        if NEWS_WARN_MIN <= mins <= NEWS_WARN_MAX and e["id"] not in warned:
            due.setdefault(e["date"], []).append(e)
    for when, evs in due.items():
        t_eat = ev_time(evs[0]).astimezone(dt.timezone(dt.timedelta(hours=3)))
        lines, score = [], 0
        for e in evs:
            lines.append(f"\u2022 {e['title']}\n   Forecast: {_fmt_val(e, 'forecast')}  |  Previous: {_fmt_val(e, 'previous')}")
            score += usd_expectation(e)
        if score > 0:
            bias = ("Expected: USD stronger \U0001F4C8\n"
                    "XAUUSD, BTCUSD, EURUSD, GBPUSD likely pressured down. USDJPY, USDCAD, USDCHF likely up.")
        elif score < 0:
            bias = ("Expected: USD weaker \U0001F4C9\n"
                    "XAUUSD, BTCUSD, EURUSD, GBPUSD likely supported up. USDJPY, USDCAD, USDCHF likely down.")
        else:
            bias = "Expected: no clear lean from the forecast. Wait for the actual number."
        mins = int(round((ev_time(evs[0]) - now).total_seconds() / 60))
        text = (f"\u26A0\uFE0F HIGH IMPACT USD NEWS in {mins} min\n\n"
                f"\U0001F552 {t_eat.strftime('%H:%M')} EAT\n\n" + "\n".join(lines) + "\n\n" + bias + "\n\n"
                "Be careful: spreads widen and price can spike both ways. "
                "Avoid new entries 15 min before and after, and protect open trades.\n"
                "Forecast-based outlook, not financial advice.")
        if send(text):
            warned.extend(e["id"] for e in evs)
            print("news warning sent:", [e["title"] for e in evs])
    state["_warned"] = warned[-200:]


def news_block(pair, news):
    now = dt.datetime.now(dt.timezone.utc)
    for t, cur, title in news:
        if cur in CURRENCIES[pair] and abs((t - now).total_seconds()) <= NEWS_BLOCK_MIN * 60:
            return f"{cur} {title}"
    return None


# ---------------------------------------------------------------- signal engine
REV_TRIGGERS = {"Liquidity Sweep", "CRT", "Chart Pattern", "Price Action"}


def is_reversal(bulls, bears, need):
    """Counter-trend entry (Dan, 2026-12-29): a structure break plus a sweep/CRT/pattern/price-action trigger."""
    for k, side, other in ((1, bulls, bears), (-1, bears, bulls)):
        if len(side) >= need and len(side) > len(other) and "SMC Structure (BOS)" in side \
                and REV_TRIGGERS & set(side):
            return k
    return 0


def evaluate(df, tf):
    if len(df) < 220:
        return None
    highs, lows = swings(df)
    ctx = {"highs": highs, "lows": lows, "tf": tf}
    votes = {}
    for name, fn in STRATEGIES.items():
        try:
            v = fn(df, ctx)
        except Exception:
            v = 0
        if v:
            votes[name] = v
    bulls = [n for n, v in votes.items() if v > 0]
    bears = [n for n, v in votes.items() if v < 0]
    x = df.iloc[-1]
    need = MIN_CONFLUENCE   # Dan: 2+ agreeing strategies (2026-12-29)
    if len(bulls) >= need and len(bulls) > len(bears) and x.Close > x.ema200:
        side, agree = "BUY", bulls
    elif len(bears) >= need and len(bears) > len(bulls) and x.Close < x.ema200:
        side, agree = "SELL", bears
    elif is_reversal(bulls, bears, need) == 1:
        side, agree = "BUY", bulls
    elif is_reversal(bulls, bears, need) == -1:
        side, agree = "SELL", bears
    else:
        return None
    reversal = (side == "BUY") != (x.Close > x.ema200)
    atr, entry = float(x.atr), float(x.Close)
    if tf in SCALP_TFS:     # scalp: stop just beyond the last 5 candles, capped at 1.2 ATR
        recent = df.iloc[-5:]
        if side == "BUY":
            sl = max(min(float(recent.Low.min()) - 0.1 * atr, entry - 0.6 * atr), entry - 1.2 * atr)
        else:
            sl = min(max(float(recent.High.max()) + 0.1 * atr, entry + 0.6 * atr), entry + 1.2 * atr)
    else:
        recent = df.iloc[-10:]
        if side == "BUY":
            sl = min(float(recent.Low.min()) - 0.2 * atr, entry - atr)
        else:
            sl = max(float(recent.High.max()) + 0.2 * atr, entry + atr)
    risk = abs(entry - sl)
    k = 1 if side == "BUY" else -1
    return {"side": side, "entry": entry, "sl": sl, "tp1": entry + k * risk, "tp2": entry + 2 * k * risk,
            "tp3": entry + 3 * k * risk, "agree": agree, "score": len(agree), "candle": str(df.index[-1]),
            "reversal": reversal,
            "bar": len(df)}


def dec(p):
    return 3 if "JPY" in p else 2 if p in ("XAUUSD", "BTCUSD") else 5


def fmt(pair, tf, s):
    d = dec(pair)
    em = "\U0001F7E2" if s["side"] == "BUY" else "\U0001F534"
    tag = " (Reversal)" if s.get("reversal") else ""
    return (f"{em} {pair} {s['side']}{tag}\n\n"
            f"Entry: {s['entry']:.{d}f}\n"
            f"SL: {s['sl']:.{d}f}\n\n"
            f"TP1: {s['tp1']:.{d}f}\nTP2: {s['tp2']:.{d}f}\nTP3: {s['tp3']:.{d}f}\n\n"
            "Risk 2% of trade")


REPORT_CHAT_ID = os.environ.get("TELEGRAM_REPORT_CHAT_ID", "7803866279")   # Dan's DM copy of results


def send(text, reply_to=None, chat=None):
    if DRY or not TOKEN:
        print("DRY:", text.replace("\n", " | "))
        return -1
    data = {"chat_id": chat or CHAT_ID, "text": text}
    if reply_to and reply_to > 0:
        data["reply_to_message_id"] = reply_to
        data["allow_sending_without_reply"] = True
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", data=data, timeout=15)
    if not r.ok:
        print("Telegram error:", r.text)
        return None
    return r.json()["result"]["message_id"]


def htf_bias(symbol, tf, cache):
    h = HIGHER[tf]
    if h not in cache:
        d = tv.get_bars(symbol, h, 300)
        cache[h] = add_indicators(d) if not d.empty else d
    d = cache[h]
    if d.empty or len(d) < 210:
        return 0
    x = d.iloc[-1]
    if x.Close > x.ema50 > x.ema200 or (x.Close > x.ema200 and x.ema50 > x.ema200):
        return 1
    if x.Close < x.ema50 < x.ema200 or (x.Close < x.ema200 and x.ema50 < x.ema200):
        return -1
    return 0


# ---------------------------------------------------------------- results (0.01 lot)
PIP = {"XAUUSD": 0.1, "BTCUSD": 1.0}
UNITS_001 = {"XAUUSD": 1, "BTCUSD": 0.01}      # units in a 0.01 lot (Exness: gold 1 oz, BTC 0.01)


def pip_size(pair):
    return PIP.get(pair, 0.01 if "JPY" in pair else 0.0001)


def usd_pnl(pair, move, price):
    """Dollar result of a price move for a 0.01 lot."""
    units = UNITS_001.get(pair, 1000)
    pnl = move * units
    if pair.startswith("USD") and pair != "USDUSD" and pair not in UNITS_001:
        pnl /= price                               # quote currency is not USD
    return pnl


def record_close(state, t, outcome, exit_price=None):
    """Counted at the highest TP reached; SL at the stop; MARKET at the given price."""
    entry = t.get("entry", (t["sl"] + t["tp1"]) / 2)
    k = 1 if t["side"] == "BUY" else -1
    if outcome == "TP":
        best = t["hits"][-1]
        exit_price = t[best.lower()]
        label = best
    elif outcome == "SL":
        exit_price, label = t["sl"], "SL"
    else:
        label = "Market"
    move = (exit_price - entry) * k
    state.setdefault("_closed", []).append({
        "pair": t["pair"], "tf": t["tf"], "side": t["side"], "result": label,
        "pips": round(move / pip_size(t["pair"]), 1), "usd": round(usd_pnl(t["pair"], move, exit_price), 2),
        "closed": dt.datetime.now(dt.timezone.utc).isoformat()})
    state["_closed"] = state["_closed"][-500:]


def honest(r):
    """A trade that only reached TP1/TP2 then came back to entry closed flat: count it as breakeven, $0."""
    if r["result"] in ("TP1", "TP2"):
        return dict(r, result=f"BE after {r['result']}", pips=0.0, usd=0.0)
    return r


def results_text(rows, title):
    rows = [honest(r) for r in rows]
    if not rows:
        return f"\U0001F4CA {title}\n\nTrades closed: 0\nNo trades closed in this period."
    tps = [r for r in rows if r["result"].startswith("TP")]
    bes = [r for r in rows if r["result"].startswith("BE")]
    sls = [r for r in rows if r["result"] == "SL"]
    mk = [r for r in rows if r["result"] == "Market"]
    pips = sum(r["pips"] for r in rows)
    usd = sum(r["usd"] for r in rows)
    dec_n = sum(r["usd"] != 0 for r in rows)
    win = sum(r["usd"] > 0 for r in rows) / dec_n * 100 if dec_n else 0
    lines = []
    for r in rows:
        em = "\u2705" if r["usd"] > 0 else "\u274C" if r["usd"] < 0 else "\u2696\uFE0F"
        tag = " SCALP" if r["tf"] in SCALP_TFS else ""
        tf = "gold alert" if r["tf"] == "GOLD" else r["tf"]
        lines.append(f"{em} {r['pair']} {r['side']}{tag} ({tf}) {r['result']}: "
                     f"{r['pips']:+g} pips, {'+' if r['usd'] >= 0 else '-'}${abs(r['usd']):.2f}")
    net = f"{'+' if usd >= 0 else '-'}${abs(usd):.2f}"
    dot = "\U0001F7E2" if usd >= 0 else "\U0001F534"
    return (f"\U0001F4CA {title}\n\n" + "\n".join(lines) + "\n\n"
            f"Trades closed: {len(rows)}  |  Wins: {sum(r['usd'] > 0 for r in rows)}  |  Losses: {sum(r['usd'] < 0 for r in rows)}  |  Breakeven: {len(bes)}\nFull TP3: {len(tps)}  |  Stop losses: {len(sls)}"
            + (f"  |  Closed at market: {len(mk)}" if mk else "") + "\n"
            f"Win rate: {win:.0f}% of decided trades (breakevens left out)\n"
            f"Net pips: {pips:+.1f}\n"
            f"Net result (0.01 lot): {dot} {net} ({'PROFIT' if usd > 0 else 'LOSS' if usd < 0 else 'FLAT'})\n\n"
            "Breakeven = TP1/TP2 reached, then SL at entry was hit ($0).")


def gold_closed():
    """Closed gold scalp alerts, from gold_alerts_state.json on GitHub (written by the other workflow)."""
    try:
        r = requests.get("https://raw.githubusercontent.com/jonahmasese11-dev/fx-signal-bot/main/gold_alerts_state.json",
                         timeout=20)
        return r.json().get("closed", []) if r.ok else []
    except Exception as e:
        print("gold results error", e)
        return []


def manual_closed():
    """Hand-checked results backfilled into manual_results.json (e.g. gold alerts closed before logging existed)."""
    try:
        r = requests.get("https://raw.githubusercontent.com/jonahmasese11-dev/fx-signal-bot/main/manual_results.json",
                         timeout=20)
        return r.json() if r.ok else []
    except Exception as e:
        print("manual results error", e)
        return []


def report_send(text):
    """Results and recaps go to the group and to Dan's DM (Dan, 2026-12-30)."""
    send(text, chat=CHAT_ID)
    if REPORT_CHAT_ID and REPORT_CHAT_ID != CHAT_ID:
        send(text, chat=REPORT_CHAT_ID)


def reports(state):
    """Results of all trades (signals + gold alerts): daily 22:05 EAT Mon-Fri, weekly Saturday 10:00, monthly on the 1st 10:00."""
    now = dt.datetime.now(EAT)
    rep = state.setdefault("_reports", {})
    day = now.strftime("%Y-%m-%d")
    week = now.strftime("%G-W%V")
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    prev_month = (month_start - dt.timedelta(days=1)).replace(day=1)
    due_daily = now.weekday() < 5 and (now.hour, now.minute) >= (22, 5) and rep.get("daily") != day
    due_weekly = now.weekday() == 5 and now.hour >= 10 and rep.get("weekly") != week
    due_monthly = now.day == 1 and now.hour >= 10 and rep.get("monthly") != prev_month.strftime("%Y-%m")
    if not (due_daily or due_weekly or due_monthly):
        return
    raw = state.get("_closed", []) + gold_closed() + manual_closed()
    closed = [dict(r, t=dt.datetime.fromisoformat(r["closed"]).astimezone(EAT)) for r in raw]
    if due_daily:
        rows = [r for r in closed if r["t"].strftime("%Y-%m-%d") == day]
        report_send(results_text(rows, f"DAILY RESULTS, {now.strftime('%a %d %b %Y')}"))
        rep["daily"] = day
    if due_weekly:
        start = now - dt.timedelta(days=7)
        rows = [r for r in closed if r["t"] >= start]
        report_send(results_text(rows, f"WEEKLY RESULTS, {start.strftime('%d %b')} to {now.strftime('%d %b %Y')}"))
        rep["weekly"] = week
    if due_monthly:
        rows = [r for r in closed if prev_month <= r["t"] < month_start]
        report_send(results_text(rows, f"MONTHLY RESULTS, {prev_month.strftime('%B %Y')}"))
        rep["monthly"] = prev_month.strftime("%Y-%m")


# ---------------------------------------------------------------- trade tracking
MAX_OPEN_HOURS = {"5M": 12, "15M": 24, "30M": 48, "1H": 72, "4H": 168}


def track_open(state):
    """Check every open signal on 5M candles and reply in the group when a TP or the stop is hit."""
    still = []
    for t in state.get("_open", []):
        try:
            df = tv.get_bars(SYMBOLS[t["pair"]], "5M", 300)
        except Exception as e:
            print("track", t["pair"], "error", e)
            still.append(t)
            continue
        if df.empty:
            still.append(t)
            continue
        start = pd.Timestamp(t["opened"])
        bars = df[df.index >= start]          # candles that opened after the signal was posted
        k = 1 if t["side"] == "BUY" else -1
        d, tag = dec(t["pair"]), ("\u26A1 SCALP " if t["tf"] in SCALP_TFS else "")
        done = False
        for _, b in bars.iterrows():
            worst, best = (b.Low, b.High) if k == 1 else (b.High, b.Low)
            hits = t["hits"]
            stop = t["entry"] if hits and "entry" in t else t["sl"]   # SL moves to entry after TP1
            if (worst - stop) * k <= 0:        # stop checked first if both hit in one candle
                if hits:
                    msg = (f"\u2696\uFE0F {tag}{t['pair']} {t['side']} ({t['tf']}) closed at entry {stop:.{d}f} "
                           f"after {hits[-1]}. Profit secured, trade closed.")
                else:
                    msg = f"\u274C {tag}{t['pair']} {t['side']} ({t['tf']}) STOP LOSS hit at {t['sl']:.{d}f}. Trade closed."
                send(msg, t["msg"]); print("tracked", msg)
                record_close(state, t, "TP" if hits else "SL")
                done = True
                break
            for name in ("TP1", "TP2", "TP3"):
                lvl = t[name.lower()]
                if name not in t["hits"] and (best - lvl) * k >= 0:
                    t["hits"].append(name)
                    extra = " Trade closed, full target reached." if name == "TP3" else ""
                    msg = f"\u2705 {tag}{t['pair']} {t['side']} ({t['tf']}) {name} hit at {lvl:.{d}f}.{extra}"
                    send(msg, t["msg"]); print("tracked", msg)
            if "TP3" in t["hits"]:
                record_close(state, t, "TP")
                done = True
                break
        if not done and len(bars):
            t["opened"] = str(bars.index[-1])   # resume from the last checked candle (re-checked next scan)
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(t["posted"])
        if not done and age > pd.Timedelta(hours=MAX_OPEN_HOURS.get(t["tf"], 72)):
            last = float(df.Close.iloc[-1])
            if t["hits"]:
                record_close(state, t, "TP")
            else:
                record_close(state, t, "MARKET", last)
                send(f"\u23F1 {tag}{t['pair']} {t['side']} ({t['tf']}) closed at market {last:.{d}f} "
                     f"(no TP or SL after {MAX_OPEN_HOURS.get(t['tf'], 72)}h).", t["msg"])
            print("track", t["pair"], t["tf"], "expired without TP/SL")
            done = True
        if not done:
            still.append(t)
    state["_open"] = still


# ---------------------------------------------------------------- quality and daily limits
DAILY_MAX = 5             # ceiling; A+ only, no quota (Dan, 2026-12-30)
PER_PAIR_MAX = 1          # A+ only (2026-12-30)
DAY_MIN_SCORE = 6         # A+ only (Dan, 2026-12-30)
SCALP_MIN_SCORE = 7       # A+ only (Dan, 2026-12-30)
TV_RES = {"5M": "5", "15M": "15", "30M": "30", "1H": "60", "4H": "240", "1D": ""}
EAT = dt.timezone(dt.timedelta(hours=3))


def tv_ratings(symbols):
    """TradingView's own technical rating (26 oscillators and moving averages) per timeframe, -1..+1."""
    cols = [f"Recommend.All|{r}" if r else "Recommend.All" for r in TV_RES.values()]
    try:
        r = requests.post("https://scanner.tradingview.com/global/scan", timeout=15,
                          json={"symbols": {"tickers": list(symbols)}, "columns": cols})
        out = {}
        for row in r.json()["data"]:
            out[row["s"]] = dict(zip(TV_RES.keys(), row["d"]))
        return out
    except Exception as e:
        print("TradingView ratings unavailable:", e)
        return {}


def cached_news(state):
    """ForexFactory calendar, fetched at most every 4 hours (the feed rate-limits)."""
    c = state.get("_news", {})
    now = dt.datetime.now(dt.timezone.utc)
    if c.get("t") and (now - dt.datetime.fromisoformat(c["t"])).total_seconds() < 4 * 3600 and c.get("ev"):
        return [(dt.datetime.fromisoformat(t), cur, title) for t, cur, title in c["ev"]]
    news = load_news()
    if news:
        state["_news"] = {"t": now.isoformat(), "ev": [(t.isoformat(), cur, title) for t, cur, title in news]}
        return news
    return [(dt.datetime.fromisoformat(t), cur, title) for t, cur, title in c.get("ev", [])]


# ---------------------------------------------------------------- professional trade filters
MIN_ADX = 20              # below this the market is ranging: trend signals get chopped up
MAX_STRETCH_ATR = 1.5     # don't chase: entry must be within 1.5 ATR of the 21 EMA
MIN_STOP_PIPS = {"XAUUSD": 20, "BTCUSD": 100}   # stop must clear the spread (FX default 5 pips)
MAX_USD_EXPOSURE = 2      # max open trades leaning the same way on the US dollar


def usd_lean(pair, k):
    """+1 if the trade is long USD, -1 if short USD (BTC excluded: it trades on its own drivers)."""
    if pair == "BTCUSD":
        return 0
    return k if pair.startswith("USD") else -k


def market_window_ok(pair, now_eat):
    """Skip thin, gappy hours where spreads blow out. BTC only on weekends (Dan's rule, 2026-12-28)."""
    if pair == "BTCUSD":
        return None if now_eat.weekday() >= 5 else "weekday (BTC signals are weekends only)"
    wd, hm = now_eat.weekday(), now_eat.hour + now_eat.minute / 60
    if wd == 0 and hm < 3:
        return "Monday open (gaps and wide spreads)"
    if wd == 4 and hm >= 21:
        return "late Friday (weekend gap risk)"
    if 23.75 <= hm or hm < 1.25 or 2.75 <= hm < 3.5:
        return "rollover (wide spreads)"
    return None


def pro_checks(pair, tf, df, s, k, hdf):
    """What a seasoned trader checks before pulling the trigger. Returns a reason to skip, or None."""
    x = df.iloc[-1]
    atr = float(x.atr)
    rev = s.get("reversal")
    if not rev and float(x.adx) < MIN_ADX:
        return f"ranging market (ADX {x.adx:.0f})"
    if not rev and abs(s["entry"] - float(x.ema21)) > MAX_STRETCH_ATR * atr:
        return "overextended from the 21 EMA, would be chasing"
    if not rev and ((k > 0 and x.rsi > 75) or (k < 0 and x.rsi < 25)):
        return f"RSI exhausted ({x.rsi:.0f})"
    pip = pip_size(pair)
    if abs(s["entry"] - s["sl"]) / pip < MIN_STOP_PIPS.get(pair, 5):
        return "stop too tight for the spread"
    # room to run: no higher-timeframe swing level standing between entry and TP1
    if hdf is not None and not hdf.empty and len(hdf) > 30:
        hs = hdf.iloc[-60:-1]
        sw = swings(hs)
        levels = [p for _, p in sw[0 if k > 0 else 1]] if isinstance(sw, tuple) else []
        blocking = [p for p in levels if (s["entry"] < p < s["tp1"] if k > 0 else s["tp1"] < p < s["entry"])]
        if blocking:
            return "higher-timeframe level in the way of TP1"
    # today's move already spent: day range beyond 1.3x the average daily range
    day = df[df.index >= df.index[-1].normalize()]
    if len(day) > 3 and hdf is not None and len(hdf):
        rng = float(day.High.max() - day.Low.min())
        if tf in ("5M", "15M", "30M", "1H"):
            d_atr = atr * (1440 / TF_MIN[tf]) ** 0.5
            if rng > 1.3 * d_atr:
                if (k > 0 and x.Close > day.Low.min() + 0.8 * rng) or (k < 0 and x.Close < day.High.max() - 0.8 * rng):
                    return "daily range used up, late to the move"
    return None


def main():
    state = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    news = load_news()
    news_warnings(state)
    track_open(state)
    reports(state)
    now_eat = dt.datetime.now(EAT)
    today = now_eat.strftime("%Y-%m-%d")
    daily = state.get("_daily", {})
    if daily.get("date") != today:
        daily = {"date": today, "count": 0, "pairs": {}}
    # pace the 10 across the day so they are not all used up in the morning
    pace_cap = min(DAILY_MAX, 2 + int((now_eat.hour + now_eat.minute / 60) * DAILY_MAX / 24))
    capped = daily["count"] >= pace_cap     # gold (XAUUSD) has no cap (Dan, 2026-12-30)
    if capped:
        print(f"daily budget: {daily['count']}/{DAILY_MAX} used (pace cap {pace_cap}), gold only")
    ratings = tv_ratings(SYMBOLS.values())
    candidates = []
    for pair, sym in SYMBOLS.items():
        if pair != "XAUUSD" and (capped or daily["pairs"].get(pair, 0) >= PER_PAIR_MAX):
            continue
        if any(t["pair"] == pair for t in state.get("_open", [])):
            continue                         # one running trade per pair at a time
        win = market_window_ok(pair, now_eat)
        if win:
            print(pair, "skipped:", win)
            continue
        blocked = news_block(pair, news)
        if blocked:
            print(pair, "skipped for news:", blocked)
            continue
        cache = {}
        for tf in TIMEFRAMES:
            try:
                df, live, ok = fetch(sym, tf)
                if not ok:
                    print(pair, tf, "market closed or stale data, skipped")
                    if tf == "4H":
                        break
                    continue
                s = evaluate(add_indicators(df), tf)
                if not s:
                    continue
                need = SCALP_MIN_SCORE if tf in SCALP_TFS else DAY_MIN_SCORE
                if s["score"] < need:
                    continue
                bias = htf_bias(sym, tf, cache)
            except Exception as e:
                print(pair, tf, "error", e)
                continue
            k = 1 if s["side"] == "BUY" else -1
            rev = s.get("reversal")
            if bias != k and not rev:        # trend trades need the higher TF; reversals are marked as such
                print(pair, tf, s["side"], "rejected: higher timeframe disagrees")
                continue
            rt = ratings.get(sym, {})
            r_tf, r_h = rt.get(tf), rt.get(HIGHER[tf])
            if r_tf is None or r_tf * k < 0.1 or (not rev and (r_h is None or r_h * k < 0.1)):
                print(pair, tf, s["side"], "rejected: TradingView rating disagrees", r_tf, r_h)
                continue
            if (live - s["sl"]) * k <= 0 or (live - s["sl"]) * k < 0.5 * abs(s["entry"] - s["sl"]) \
                    or (live - s["tp1"]) * k >= 0:
                print(pair, tf, "rejected: live price moved too far from the setup")
                continue
            risk = abs(live - s["sl"])
            s.update(entry=live, tp1=live + k * risk)
            why = pro_checks(pair, tf, df, s, k, cache.get(HIGHER[tf]))
            if why:
                print(pair, tf, s["side"], "rejected:", why)
                continue
            s.update(entry=live, tp1=live + k * risk, tp2=live + 2 * k * risk, tp3=live + 3 * k * risk)
            s["agree"] = s["agree"] + ([] if rev else [f"{HIGHER[tf]} trend"]) + ["TradingView rating " + ("Buy" if k > 0 else "Sell")]
            key = f"{pair}_{tf}"
            prev = state.get(key)
            if isinstance(prev, dict):
                if prev.get("candle") == s["candle"]:
                    continue
                if prev.get("side") == s["side"] and \
                        (pd.Timestamp(s["candle"]) - pd.Timestamp(prev["time"])).total_seconds() < COOLDOWN_BARS * TIMEFRAMES[tf] * 60:
                    continue
            quality = s["score"] + abs(r_tf) + abs(r_h or 0) - (1 if rev else 0) + (0.5 if tf not in SCALP_TFS else 0)
            candidates.append((quality, pair, tf, s))
    # best setups first, one per pair, within today's budget
    candidates.sort(key=lambda c: -c[0])
    sent, used = 0, set()
    for quality, pair, tf, s in candidates:
        if pair in used or (pair != "XAUUSD" and daily["count"] >= pace_cap):
            continue
        lean = usd_lean(pair, 1 if s["side"] == "BUY" else -1)
        same = sum(1 for t in state.get("_open", []) if lean and usd_lean(t["pair"], 1 if t["side"] == "BUY" else -1) == lean)
        if same >= MAX_USD_EXPOSURE:
            print(pair, tf, s["side"], "rejected: already", same, "trades on the same USD direction")
            continue
        mid = send(fmt(pair, tf, s))
        if mid:
            used.add(pair)
            key = f"{pair}_{tf}"
            state[key] = {"candle": s["candle"], "side": s["side"], "time": s["candle"], "msg": mid}
            now = pd.Timestamp.now(tz="UTC")
            state.setdefault("_open", []).append({
                "pair": pair, "tf": tf, "side": s["side"], "entry": s["entry"], "sl": s["sl"], "tp1": s["tp1"], "tp2": s["tp2"],
                "tp3": s["tp3"], "msg": mid, "hits": [], "reversal": bool(s.get("reversal")), "posted": str(now),
                "opened": str(now.floor("5min") + pd.Timedelta(minutes=5))})
            if pair != "XAUUSD":
                daily["count"] += 1
            daily["pairs"][pair] = daily["pairs"].get(pair, 0) + 1
            sent += 1
            print("sent", pair, tf, s["side"], round(quality, 2), s["agree"])
    state["_daily"] = daily
    json.dump(state, open(STATE_FILE, "w"))
    print(f"signals sent: {sent} (today {daily['count']}/{DAILY_MAX})")


if __name__ == "__main__":
    main()
