"""
Nến NGÀY của phiên chính Mỹ (9:30-16:00 New York) cho cổ phiếu/ETF, lấy từ Yahoo Finance.

Không dùng nến ngày của Binance: hợp đồng ở đó chạy 24/7 nên đáy/đỉnh/đóng cửa khác phiên chính, và chưa đủ lịch sử
cho SMA200. Yahoo không phải API chính thức: lỗi thì bot không mở lệnh DipBuy mới, vị thế đang mở vẫn có SL trên sàn.
"""
import time
from datetime import datetime

import pandas as pd
import requests

from market_calendar import NEW_YORK, previous_session, to_new_york

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
HEADERS = {"User-Agent": "Mozilla/5.0"}
RETRY_SECONDS = 300


def parse_chart(payload: dict) -> tuple[pd.DataFrame, float]:
    """Trả về (bảng nến có cột `date`, giá phiên chính mới nhất)."""
    res = payload["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, dtype=float)
    df.insert(0, "date", [datetime.fromtimestamp(t, tz=NEW_YORK).date() for t in res["timestamp"]])
    df = df.dropna().drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df, float((res.get("meta") or {}).get("regularMarketPrice") or 0.0)


class WaitingForRetry(LookupError):
    """Vừa lỗi xong, chưa tới lượt thử lại (không cần ghi log thêm)."""


class DailyBars:
    """Nhớ kết quả trong ngày: mỗi mã chỉ tải lại khi có phiên mới. Lỗi thì 5 phút sau mới thử lại."""

    def __init__(self, session=None):
        self.http = session or requests.Session()
        self._cache: dict[str, pd.DataFrame] = {}
        self._retry_at: dict[str, float] = {}

    def _fetch(self, base: str, span: str) -> tuple[pd.DataFrame, float]:
        r = self.http.get(URL.format(base), params={"range": span, "interval": "1d"}, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return parse_chart(r.json())

    def closed_bars(self, base: str, now_ms: int) -> pd.DataFrame:
        """Các phiên ĐÃ XONG trước ngày hôm nay (giờ New York). Thiếu phiên gần nhất thì báo lỗi, không dùng nến cũ."""
        today = to_new_york(now_ms).date()
        need = previous_session(today)
        df = self._cache.get(base)
        if df is None or df["date"].iloc[-1] != need:
            now = time.time()
            if now < self._retry_at.get(base, 0.0):
                raise WaitingForRetry(base)
            self._retry_at[base] = now + RETRY_SECONDS
            df, _ = self._fetch(base, "3y")
            df = df[df["date"] < today].reset_index(drop=True)
            if df.empty or df["date"].iloc[-1] != need:
                last = "trống" if df.empty else df["date"].iloc[-1]
                raise LookupError(f"Yahoo chưa có phiên {need} (mới nhất: {last})")
            self._cache[base] = df
        return df

    def spot_price(self, base: str) -> float:
        return self._fetch(base, "1d")[1]
