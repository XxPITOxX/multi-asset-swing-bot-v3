"""
Bộ lọc phiên giao dịch cho hợp đồng TradFi (Binance cho giao dịch 24/7 nhưng thị trường gốc thì không).

- Cổ phiếu / ETF Mỹ (`EQUITY`)  : chỉ mở lệnh trong phiên chính NYSE/Nasdaq, bỏ phút đầu và phút cuối phiên.
- Hàng hóa (`COMMODITY`)        : không mở lệnh cuối tuần và ngày nghỉ (thị trường gốc đóng cửa).
- Crypto và các loại khác       : không lọc.

Chỉ chặn MỞ lệnh mới. Vị thế đang mở luôn được quản lý 24/7. Tính toán hoàn toàn ngoại tuyến nên live và
backtest dùng chung; `tests/test_calendar.py` đối chiếu với lịch chính thức `/fapi/v1/tradingSchedule` của Binance.
"""
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
US_OPEN = time(9, 30)
US_CLOSE = time(16, 0)
US_EARLY_CLOSE = time(13, 0)
COMMODITY_EARLY_CLOSE = time(13, 45)
COMMODITY_FRIDAY_CLOSE = time(17, 0)
COMMODITY_SUNDAY_OPEN = time(18, 0)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_monday_of_may(year: int) -> date:
    last = date(year, 5, 31)
    return last - timedelta(days=last.weekday())


def _easter(year: int) -> date:
    """Thuật toán Gauss/Meeus cho lịch Gregory."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def us_market_holidays(year: int) -> frozenset:
    new_year = date(year, 1, 1)
    days = {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr.
        _nth_weekday(year, 2, 0, 3),  # Presidents' Day
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_monday_of_may(year),  # Memorial Day
        _observed(date(year, 6, 19)),  # Juneteenth
        _observed(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),  # Christmas
    }
    # NYSE không nghỉ bù thứ Sáu 31/12 khi 1/1 rơi vào thứ Bảy
    if new_year.weekday() != 5:
        days.add(_observed(new_year))
    return frozenset(days)


@lru_cache(maxsize=None)
def us_early_closes(year: int) -> frozenset:
    days = {
        _nth_weekday(year, 11, 3, 4) + timedelta(days=1),
        date(year, 12, 24),
        date(year, 7, 3),
    }
    return frozenset(d for d in days if d.weekday() < 5 and d not in us_market_holidays(year))


def to_new_york(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).astimezone(NEW_YORK)


def previous_session(day: date) -> date:
    """Phiên Mỹ gần nhất TRƯỚC ngày `day`."""
    day -= timedelta(days=1)
    while day.weekday() >= 5 or day in us_market_holidays(day.year):
        day -= timedelta(days=1)
    return day


def _minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def session_block_reason(
    underlying_type: str, asset_group: str, ts_ms: int, skip_open_min: int = 30, skip_close_min: int = 30
) -> str:
    """Trả về lý do chặn mở lệnh mới tại thời điểm `ts_ms`, hoặc chuỗi rỗng nếu được phép."""
    utype = (underlying_type or "").upper()
    is_us_equity = utype == "EQUITY" or (not utype and asset_group == "TRADFI")
    is_commodity = utype == "COMMODITY" or (not utype and asset_group == "COMMODITY")
    if not (is_us_equity or is_commodity):
        return ""

    ny = to_new_york(ts_ms)
    day, weekday, now_min = ny.date(), ny.weekday(), _minutes(ny.time())
    is_holiday = day in us_market_holidays(day.year)
    is_early = day in us_early_closes(day.year)

    if is_us_equity:
        if weekday >= 5 or is_holiday:
            return "Thị trường Mỹ nghỉ (cuối tuần/ngày lễ)"
        start = _minutes(US_OPEN) + skip_open_min
        end = _minutes(US_EARLY_CLOSE if is_early else US_CLOSE) - skip_close_min
        if not start <= now_min < end:
            return f"Ngoài phiên chính Mỹ ({ny:%H:%M} New York)"
        return ""

    full_close = day in {_observed(date(day.year, 12, 25)), _easter(day.year) - timedelta(days=2)} or (
        day.month == 1 and day.day <= 2 and is_holiday
    )
    weekend = (
        weekday == 5
        or (weekday == 4 and now_min >= _minutes(COMMODITY_FRIDAY_CLOSE))
        or (weekday == 6 and now_min < _minutes(COMMODITY_SUNDAY_OPEN))
    )
    if weekend or full_close or (is_early and day.month == 12 and now_min >= _minutes(COMMODITY_EARLY_CLOSE)):
        return "Thị trường hàng hóa gốc đang đóng cửa"
    return ""
