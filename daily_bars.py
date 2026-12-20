"""
Nến NGÀY của phiên chính Mỹ (9:30-16:00 New York) cho cổ phiếu/ETF, gộp từ nến 30 phút của Binance Futures.

Hợp đồng ở Binance chạy 24/7 nên không dùng thẳng nến ngày của sàn: chỉ lấy nến trong giờ mở cửa, bỏ ngoài giờ, cuối tuần,
ngày lễ, và tính đúng các ngày đóng cửa sớm. Luôn dùng dữ liệu thị trường thật (fapi), kể cả khi bot chạy demo.

Hợp đồng mới niêm yết từ 03-04/2026, chưa đủ 200 phiên cho SMA200, nên các phiên TRƯỚC niêm yết đọc từ `daily_seed.csv`
(file cố định, tạo bằng `make_daily_seed.py`). Binance lỗi thì không mở lệnh DipBuy mới, vị thế đang mở vẫn có SL trên sàn.
"""
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from market_calendar import NEW_YORK, US_CLOSE, US_EARLY_CLOSE, US_OPEN, previous_session, to_new_york, us_early_closes

URL = "https://fapi.binance.com/fapi/v1/"
SEED_FILE = Path(__file__).with_name("daily_seed.csv")
COLUMNS = ["date", "open", "high", "low", "close"]
BAR_MINUTES = 30
PAGE = 1500
HISTORY_DAYS = 450  # khoảng 310 phiên, đủ cho SMA200 và MIN_BARS
RETRY_SECONDS = 300
MAX_DAILY_RATIO = 1.4  # đóng cửa hai phiên liền nhau chênh quá mức này: nhiều khả năng là chia tách cổ phiếu


def session_bar_opens(day: date) -> list[int]:
    """Giờ mở (ms) của mọi nến 30 phút trong phiên chính ngày `day`."""
    end = US_EARLY_CLOSE if day in us_early_closes(day.year) else US_CLOSE
    start_ms, end_ms = (int(datetime.combine(day, t, tzinfo=NEW_YORK).timestamp() * 1000) for t in (US_OPEN, end))
    return list(range(start_ms, end_ms, BAR_MINUTES * 60_000))


def build_sessions(klines: list, days: list[date]) -> pd.DataFrame:
    """Gộp nến 30 phút thành nến ngày. Phiên thiếu nến thì báo lỗi, không đoán."""
    by_open = {int(k[0]): k for k in klines}
    rows = []
    for day in days:
        bars = [by_open.get(t) for t in session_bar_opens(day)]
        if None in bars:
            raise LookupError(f"Binance chưa có phiên {day} đầy đủ (thiếu {bars.count(None)}/{len(bars)} nến 30 phút)")
        high, low = max(float(b[2]) for b in bars), min(float(b[3]) for b in bars)
        rows.append((day, float(bars[0][1]), high, low, float(bars[-1][4])))
    return pd.DataFrame(rows, columns=COLUMNS)


def load_seed(path: Path = SEED_FILE) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return {base: g[COLUMNS].reset_index(drop=True) for base, g in df.groupby("symbol")}


class WaitingForRetry(LookupError):
    """Vừa lỗi xong, chưa tới lượt thử lại (không cần ghi log thêm)."""


class DailyBars:
    """Nhớ kết quả: mỗi mã chỉ tải thêm khi có phiên mới. Lỗi thì 5 phút sau mới thử lại."""

    def __init__(self, session=None, seed: dict[str, pd.DataFrame] | None = None):
        self.http = session or requests.Session()
        self._seed = load_seed() if seed is None else seed
        self._cache: dict[str, pd.DataFrame] = {}
        self._retry_at: dict[str, float] = {}

    def _get(self, path: str, **params):
        r = self.http.get(URL + path, params=params, timeout=15)
        r.raise_for_status()
        return r.json()

    def _klines(self, base: str, start_ms: int, end_ms: int) -> list:
        out: list = []
        while True:
            page = self._get(
                "klines", symbol=f"{base}USDT", interval=f"{BAR_MINUTES}m", startTime=start_ms, endTime=end_ms, limit=PAGE
            )
            out += page
            if len(page) < PAGE:
                return out
            start_ms = int(page[-1][0]) + 1

    def _load(self, base: str, need: date) -> pd.DataFrame:
        """Nối các phiên còn thiếu (tới hết phiên `need`) vào phần đã nhớ hoặc phần lịch sử cố định."""
        old = self._cache.get(base)
        if old is None:
            old = self._seed.get(base)
        oldest = need - timedelta(days=HISTORY_DAYS)
        if old is not None and old["date"].iloc[-1] < oldest:
            old = None  # Binance đã đủ lịch sử, không cần phần cố định nữa
        after = oldest if old is None else old["date"].iloc[-1]

        days, day = [], need
        while day > after:
            days.insert(0, day)
            day = previous_session(day)
        if not days:
            return old[old["date"] <= need].reset_index(drop=True)
        klines = self._klines(base, session_bar_opens(days[0])[0], session_bar_opens(need)[-1])
        if old is None and klines:  # mã không có phần cố định: bắt đầu từ phiên trọn vẹn đầu tiên sau niêm yết
            days = [d for d in days if session_bar_opens(d)[0] >= int(klines[0][0])]
        new = build_sessions(klines, days)
        df = new if old is None else pd.concat([old, new], ignore_index=True)

        ratio = df["close"] / df["close"].shift()
        jump = df[(ratio > MAX_DAILY_RATIO) | (ratio < 1 / MAX_DAILY_RATIO)]
        if not jump.empty:
            raise LookupError(f"Giá nhảy bất thường ngày {jump['date'].iloc[-1]}, có thể do chia tách cổ phiếu")
        return df

    def closed_bars(self, base: str, now_ms: int) -> pd.DataFrame:
        """Các phiên ĐÃ XONG trước ngày hôm nay (giờ New York). Thiếu phiên gần nhất thì báo lỗi, không dùng nến cũ."""
        need = previous_session(to_new_york(now_ms).date())
        df = self._cache.get(base)
        if df is None or df["date"].iloc[-1] != need:
            now = time.time()
            if now < self._retry_at.get(base, 0.0):
                raise WaitingForRetry(base)
            self._retry_at[base] = now + RETRY_SECONDS
            df = self._load(base, need)
            if df.empty or df["date"].iloc[-1] != need:
                raise LookupError(f"Binance chưa có phiên {need}")
            self._cache[base] = df
        return df

    def spot_price(self, base: str) -> float:
        """Giá chỉ số của Binance (tổng hợp từ thị trường gốc), để phát hiện giá hợp đồng bị lệch."""
        return float(self._get("premiumIndex", symbol=f"{base}USDT")["indexPrice"])
