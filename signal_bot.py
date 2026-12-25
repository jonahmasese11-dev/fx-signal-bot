"""One-shot scan, run every 5 minutes by GitHub Actions. Posts new signals to Telegram."""
import os, sys, json, requests
import pandas as pd
import yfinance as yf

CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "-1002390188490")
BASE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE, "sent_signals.json")
API = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage"

SYMBOLS = {"XAUUSD": "GC=F", "BTCUSD": "BTC-USD", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X",
           "USDJPY": "USDJPY=X", "USDCHF": "USDCHF=X", "AUDUSD": "AUDUSD=X",
           "USDCAD": "USDCAD=X", "NZDUSD": "NZDUSD=X"}
TIMEFRAMES = {"30M": ("30m", "30d", None), "1H": ("60m", "60d", None),
              "4H": ("60m", "180d", "4h"), "1D": ("1d", "2y", None)}

def fetch(t, i, p, r):
    df = yf.download(t, interval=i, period=p, progress=False, auto_adjust=False)
    if df.empty: return df
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if r: df = df.resample(r).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    return df.iloc[:-1]

def ind(df):
    c = df["Close"]
    df["f"] = c.ewm(span=9, adjust=False).mean(); df["s"] = c.ewm(span=21, adjust=False).mean()
    df["t"] = c.ewm(span=200, adjust=False).mean()
    d = c.diff(); g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean(); df["rsi"] = 100 - 100/(1 + g/l)
    pc = c.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    return df

def signal(df):
    if len(df) < 210: return None
    p, l = df.iloc[-2], df.iloc[-1]
    if p.f <= p.s and l.f > l.s and l.Close > l.t and 50 < l.rsi < 70: side = "BUY"
    elif p.f >= p.s and l.f < l.s and l.Close < l.t and 30 < l.rsi < 50: side = "SELL"
    else: return None
    e = float(l.Close); r = 1.5*float(l.atr); k = 1 if side == "BUY" else -1
    return dict(side=side, entry=e, sl=e-k*r, tp1=e+k*r, tp2=e+2*k*r, rsi=float(l.rsi), candle=str(df.index[-1]))

def dec(p): return 3 if "JPY" in p else 2 if p in ("XAUUSD", "BTCUSD") else 5

def main():
    state = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    sent = 0
    for pair, tk in SYMBOLS.items():
        for tf, args in TIMEFRAMES.items():
            try:
                df = fetch(tk, *args)
                s = signal(ind(df)) if not df.empty else None
            except Exception as ex:
                print(pair, tf, "error", ex); continue
            if not s or state.get(f"{pair}_{tf}") == s["candle"]: continue
            d = dec(pair); em = "\U0001F7E2" if s["side"] == "BUY" else "\U0001F534"
            txt = (f"{em} {pair} {s['side']} ({tf})\n\nEntry: {s['entry']:.{d}f}\nStop loss: {s['sl']:.{d}f}\n"
                   f"TP1: {s['tp1']:.{d}f}\nTP2: {s['tp2']:.{d}f}\nRSI: {s['rsi']:.1f}\n\n"
                   "Not financial advice. Risk no more than 1-2% per trade.")
            if os.environ.get("DRY"):
                print("DRY", txt.replace("\n", " | ")); continue
            r = requests.post(API, data={"chat_id": CHAT_ID, "text": txt}, timeout=15)
            print(pair, tf, s["side"], r.status_code)
            if r.ok:
                state[f"{pair}_{tf}"] = s["candle"]; sent += 1
    json.dump(state, open(STATE_FILE, "w"))
    print("signals sent:", sent)

if __name__ == "__main__": main()
