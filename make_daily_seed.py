"""
Tạo `daily_seed.csv`: nến ngày TRƯỚC khi mã lên Binance Futures, lấy MỘT LẦN từ Yahoo. Bot không gọi file này khi chạy.

Chỉ chạy lại khi thêm mã vào DIP_BUY_SYMBOLS, ghi đủ mọi mã:  python make_daily_seed.py SPY QQQ NVDA MU
"""
import sys
from datetime import datetime

import pandas as pd
import requests

from daily_bars import COLUMNS, SEED_FILE, URL
from market_calendar import NEW_YORK, to_new_york

SESSIONS = 300


def yahoo_daily(base: str) -> pd.DataFrame:
    r = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{base}",
        params={"range": "5y", "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    df = pd.DataFrame({k: res["indicators"]["quote"][0][k] for k in COLUMNS[1:]}, dtype=float)
    df.insert(0, "date", [datetime.fromtimestamp(t, tz=NEW_YORK).date() for t in res["timestamp"]])
    return df.dropna().drop_duplicates("date", keep="last").sort_values("date")


def main(bases: list[str]) -> None:
    info = requests.get(URL + "exchangeInfo", timeout=20).json()["symbols"]
    listed = {s["baseAsset"]: to_new_york(s["onboardDate"]).date() for s in info if s["quoteAsset"] == "USDT"}
    parts = []
    for base in bases:
        df = yahoo_daily(base)
        df = df[df["date"] <= listed[base]].tail(SESSIONS).round(4)  # gồm cả ngày niêm yết vì phiên đó có thể không trọn
        df.insert(0, "symbol", base)
        print(f"{base}: {len(df)} phiên, {df['date'].iloc[0]} -> {df['date'].iloc[-1]}")
        parts.append(df)
    pd.concat(parts).to_csv(SEED_FILE, index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["SPY", "QQQ", "NVDA", "MU"])
