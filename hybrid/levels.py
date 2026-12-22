"""
Các mốc giá của một mã tại một thời điểm: đỉnh/đáy hôm qua, phiên Á, phiên Âu, Volume Profile, VWAP, ATR.

Nến luôn lấy từ sàn Binance THẬT (API công khai), kể cả khi giao dịch demo: volume trên demo là giả và có râu giá ảo.
Chỉ dùng nến 15m đã đóng. Giờ phiên tính theo New York/London nên tự đúng khi đổi giờ mùa hè/đông.
"""
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as clock
from zoneinfo import ZoneInfo

import numpy as np
import requests

from hybrid.risk import atr
from indicators import compute_volume_profile_arrays
from market_calendar import (
    NEW_YORK,
    US_CLOSE,
    US_EARLY_CLOSE,
    US_OPEN,
    previous_session,
    session_block_reason,
    to_new_york,
    us_early_closes,
)

KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
LONDON = ZoneInfo("Europe/London")
BAR_MS = 15 * 60_000
MAX_STALE_MS = 2 * BAR_MS
PROFILE_BARS = 192  # 48 giờ
EQUITY_PROFILE_SESSIONS = 3
US_ATR_SESSIONS = 5
US_MORNING_END = clock(12, 0)
MERGE_ATR = 0.5  # các mốc cách nhau dưới mức này gộp thành một vùng
STOP_BUFFER_ATR = 0.25
STOP_LOOKBACK = 8  # SL tự tính nằm sau đáy/đỉnh 2 giờ gần nhất
MIN_STOP_ATR, MAX_STOP_ATR = 1.0, 3.0
EDGES = ("PDH", "PDL", "LH", "LL", "VAH", "VAL")  # biên để xếp hạng; VWAP và POC gần như luôn ở sát giá
CRYPTO, COMMODITY, TRADFI = "CRYPTO", "COMMODITY", "TRADFI"


@dataclass(frozen=True)
class Levels:
    price: float
    marks: dict[str, float] = field(repr=False)  # PDH, PDL, AH, AL, LH, LL, VAH, POC, VAL, VWAP (thiếu thì không có khóa)
    atr_now: float = 0.0  # ATR(14) 15m hiện tại
    atr_us: float = 0.0  # biên độ nến 15m trung bình từ lúc Mỹ mở tới 12h New York, 5 phiên gần nhất

    @property
    def zone(self) -> str:
        if "VAH" not in self.marks:
            return ""
        return "above" if self.price > self.marks["VAH"] else "below" if self.price < self.marks["VAL"] else "inside"

    def nearest(self) -> tuple[str, float]:
        """(tên biên gần giá nhất, khoảng cách tính bằng số lần `atr_us`)."""
        name = min((k for k in EDGES if k in self.marks), key=lambda k: abs(self.marks[k] - self.price))
        return name, abs(self.marks[name] - self.price) / self.atr_us


def zones(lv: Levels) -> list[tuple[float, float, list[str]]]:
    """Các vùng (đáy, đỉnh, tên các mốc) từ thấp lên cao, sau khi gộp mốc gần nhau."""
    out: list[tuple[float, float, list[str]]] = []
    for name in sorted((k for k in EDGES if k in lv.marks), key=lv.marks.get):
        x = lv.marks[name]
        if out and x - out[-1][1] < MERGE_ATR * lv.atr_us:
            out[-1] = (out[-1][0], x, out[-1][2] + [name])
        else:
            out.append((x, x, [name]))
    return out


def auto_stop(side: str, price: float, bars: np.ndarray, unit: float) -> float:
    """SL sau đáy (LONG) hoặc đỉnh (SHORT) gần nhất, cách giá từ 1 đến 3 ATR."""
    recent = bars[-STOP_LOOKBACK:]
    if side == "LONG":
        dist = price - (recent[:, 3].min() - STOP_BUFFER_ATR * unit)
    else:
        dist = recent[:, 2].max() + STOP_BUFFER_ATR * unit - price
    dist = min(max(float(dist), MIN_STOP_ATR * unit), MAX_STOP_ATR * unit)
    return price - dist if side == "LONG" else price + dist


def fetch_rows(base: str, limit: int, http=requests) -> np.ndarray:
    """Nến 15m, gồm cả nến đang chạy. Cột: giờ mở (ms), open, high, low, close, volume, volume USDT."""
    r = http.get(KLINES_URL, params={"symbol": f"{base}USDT", "interval": "15m", "limit": limit}, timeout=(5, 15))
    r.raise_for_status()
    return np.array([[float(x) for x in (*k[:6], k[7])] for k in r.json()])


def fetch_bars(base: str, http=requests) -> np.ndarray:
    """Nến 15m đã đóng, khoảng 10 ngày."""
    rows, now = fetch_rows(base, 1000, http), int(time.time() * 1000)
    bars = rows[rows[:, 0] + BAR_MS <= now]
    if len(bars) < 200 or now - (bars[-1, 0] + BAR_MS) > MAX_STALE_MS:
        raise LookupError(f"Nến {base} thiếu hoặc quá cũ")
    return bars


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def us_open_ms(day: date) -> int:
    return _ms(datetime.combine(day, US_OPEN, NEW_YORK))


def _us_close_ms(day: date) -> int:
    return _ms(datetime.combine(day, US_EARLY_CLOSE if day in us_early_closes(day.year) else US_CLOSE, NEW_YORK))


def _previous_day(kind: str, today: date) -> tuple[int, int]:
    """Khung giờ của "hôm qua": cổ phiếu là phiên chính Mỹ gần nhất đã xong, loại khác là ngày UTC (7h-7h VN)."""
    if kind == TRADFI:
        day = previous_session(today)
        return us_open_ms(day), _us_close_ms(day)
    day = today - timedelta(days=1)
    while kind == COMMODITY and day.weekday() >= 5:
        day -= timedelta(days=1)
    start = datetime.combine(day, clock(0), timezone.utc)
    return _ms(start), _ms(start + timedelta(days=1))


def _profile_bars(kind: str, bars: np.ndarray) -> np.ndarray:
    """Bỏ các giờ thị trường gốc đóng cửa, vì volume lúc đó quá mỏng để nói lên vùng giá trị."""
    if kind == CRYPTO:
        return bars[-PROFILE_BARS:]
    utype = "EQUITY" if kind == TRADFI else "COMMODITY"
    is_open = np.array([not session_block_reason(utype, "", int(t), 0, 0) for t in bars[:, 0]])
    bars = bars[is_open]
    if kind == COMMODITY:
        return bars[-PROFILE_BARS:]
    days = np.array([to_new_york(int(t)).date().toordinal() for t in bars[:, 0]])
    return bars[np.isin(days, np.unique(days)[-EQUITY_PROFILE_SESSIONS:])]


def _us_morning_range(bars: np.ndarray) -> float:
    prev_close = np.r_[bars[0, 1], bars[:-1, 4]]
    true_range = np.maximum(bars[:, 2], prev_close) - np.minimum(bars[:, 3], prev_close)
    by_day: dict[date, list[float]] = {}
    for t, tr in zip(bars[:, 0], true_range):
        ny = to_new_york(int(t))
        if US_OPEN <= ny.time() < US_MORNING_END and not session_block_reason("EQUITY", "", int(t), 0, 0):
            by_day.setdefault(ny.date(), []).append(tr)
    recent = [by_day[d] for d in sorted(by_day)[-US_ATR_SESSIONS:]]
    return float(np.mean(sum(recent, [])))


def compute_levels(kind: str, bars: np.ndarray) -> Levels:
    now = int(bars[-1, 0]) + BAR_MS
    today = datetime.fromtimestamp(bars[-1, 0] / 1000, timezone.utc).date()
    midnight = _ms(datetime.combine(today, clock(0), timezone.utc))
    london = _ms(datetime.combine(today, clock(8), LONDON))
    marks: dict[str, float] = {}

    def high_low(prefix: str, start: int, end: int) -> None:
        part = bars[(bars[:, 0] >= start) & (bars[:, 0] < end)]
        if len(part):
            marks[f"{prefix}H"], marks[f"{prefix}L"] = float(part[:, 2].max()), float(part[:, 3].min())

    high_low("PD", *_previous_day(kind, today))
    high_low("A", midnight, min(london, now))
    high_low("L", london, min(us_open_ms(today), now))

    vp_bars = _profile_bars(kind, bars)
    price = float(bars[-1, 4])
    vp = compute_volume_profile_arrays(vp_bars[:, 3], vp_bars[:, 2], vp_bars[:, 5], len(vp_bars) - 1, price, len(vp_bars))
    if vp["valid"]:
        marks.update(VAH=vp["vah"], POC=vp["poc"], VAL=vp["val"])
    day = bars[bars[:, 0] >= midnight]
    if day[:, 5].sum() > 0:
        marks["VWAP"] = float(day[:, 6].sum() / day[:, 5].sum())
    recent = bars[-100:]
    return Levels(price, marks, atr(list(recent[:, 2]), list(recent[:, 3]), list(recent[:, 4])), _us_morning_range(bars))
