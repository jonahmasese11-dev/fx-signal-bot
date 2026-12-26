"""Minimal TradingView chart-data client (public websocket, no login)."""
import json, random, re, string
import pandas as pd
from websocket import create_connection

WS = "wss://data.tradingview.com/socket.io/websocket"
RES = {"5M": "5", "15M": "15", "30M": "30", "1H": "60", "4H": "240", "1D": "1D"}


def _sid(p):
    return p + "".join(random.choice(string.ascii_lowercase) for _ in range(12))


def _frame(func, params):
    m = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(m)}~m~{m}"


def get_bars(symbol, tf, n=400, timeout=20):
    ws = create_connection(WS, header={"Origin": "https://www.tradingview.com"}, timeout=timeout)
    cs = _sid("cs_")
    for f, p in [("set_auth_token", ["unauthorized_user_token"]),
                 ("chart_create_session", [cs, ""]),
                 ("resolve_symbol", [cs, "sym", '={"symbol":"%s","adjustment":"splits","session":"regular"}' % symbol]),
                 ("create_series", [cs, "s1", "s1", "sym", RES[tf], n])]:
        ws.send(_frame(f, p))
    bars = []
    try:
        while True:
            raw = ws.recv()
            for hb in re.findall(r"~m~\d+~m~(~h~\d+)", raw):
                ws.send(f"~m~{len(hb)}~m~{hb}")
            for part in re.split(r"~m~\d+~m~", raw):
                if not part.startswith("{"):
                    continue
                msg = json.loads(part)
                m = msg.get("m")
                if m in ("timescale_update", "du"):
                    s = msg["p"][1].get("s1", {}).get("s", [])
                    bars += [b["v"] for b in s]
                if m == "series_completed":
                    raise StopIteration
                if m in ("symbol_error", "critical_error", "series_error"):
                    raise RuntimeError(f"{symbol}: {m} {msg.get('p')}")
    except StopIteration:
        pass
    finally:
        ws.close()
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame([b[:5] for b in bars], columns=["t", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates("t").sort_values("t")
    df.index = pd.to_datetime(df.pop("t"), unit="s", utc=True)
    return df
