"""
Bộ lọc lịch báo cáo thu nhập: không mở lệnh mới ở cổ phiếu sát ngày công bố kết quả kinh doanh.

Nguồn dữ liệu (không cần API key):
1. SEC EDGAR: ngày công bố THẬT trong quá khứ (biểu mẫu 8-K, mục 2.02 "Results of Operations").
2. Ngày DỰ KIẾN kế tiếp = cùng kỳ năm trước + 364 ngày, chặn rộng hơn theo sai số lịch sử của chính mã đó.
3. `earnings_dates.txt`: ngày bạn tự xác nhận, được ưu tiên hơn ngày dự kiến.
"""
import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from market_calendar import NEW_YORK, session_block_reason, to_new_york

logger = logging.getLogger("multi_asset_swing_bot_v3")

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FILINGS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
HEADERS = {"User-Agent": "swing-bot-earnings-filter/1.0"}
TIMEOUT = (3, 20)

# Quỹ ETF không có báo cáo thu nhập
ETF_BASES = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "GLD", "SLV", "TLT", "SOXL", "TQQQ", "SQQQ", "EWY", "EWJ"}

REFRESH_SECONDS = 24 * 3600
RETRY_SECONDS = 3600
YEAR_DAYS = 364
SAME_EVENT_DAYS = 12  # Ngày xác nhận cách ngày dự kiến <= 12 ngày được coi là cùng một kỳ báo cáo
DEFAULT_MARGIN_DAYS = 8
QUARTER_MARGIN_DAYS = 10


def parse_manual_dates(path: Path) -> dict[str, list[date]]:
    """Mỗi dòng: `MÃ YYYY-MM-DD [YYYY-MM-DD ...]`, hỗ trợ comment `#`."""
    out: dict[str, list[date]] = {}
    if not path.exists():
        return out
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw.split("#", 1)[0].replace(",", " ").split()
        if not parts:
            continue
        for token in parts[1:]:
            try:
                out.setdefault(parts[0].upper(), []).append(date.fromisoformat(token))
            except ValueError:
                logger.warning(f"[{path.name}] Dòng {n}: ngày không hợp lệ '{token}' (cần YYYY-MM-DD) -> bỏ qua.")
    return out


def extract_earnings_dates(submissions: dict) -> list[date]:
    f = submissions["filings"]["recent"]
    days = set()
    for accepted, form, items in zip(f["acceptanceDateTime"], f["form"], f["items"]):
        if form == "8-K" and "2.02" in items:
            dt = datetime.fromisoformat(accepted.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            days.add(dt.astimezone(NEW_YORK).date())
    return sorted(days)


def estimate_next_dates(past: list[date], today: date) -> list[tuple[date, int]]:
    """Ngày dự kiến và biên an toàn (ngày) của các kỳ báo cáo chưa diễn ra."""
    if not past:
        return []
    errors = []
    for d in past:
        prev = min(past, key=lambda q: abs((d - q).days - YEAR_DAYS))
        err = abs((d - prev).days - YEAR_DAYS)
        if err <= SAME_EVENT_DAYS:
            errors.append(err)
    recent = errors[-8:]
    margin = min(10, max(2, max(recent) + 1)) if len(recent) >= 4 else DEFAULT_MARGIN_DAYS

    horizon = today - timedelta(days=SAME_EVENT_DAYS)
    estimates = [
        (d + timedelta(days=YEAR_DAYS), margin) for d in past if d + timedelta(days=YEAR_DAYS) >= horizon
    ]
    # Công ty mới niêm yết chưa đủ 1 năm lịch sử: suy theo chu kỳ quý
    next_quarter = past[-1] + timedelta(days=91)
    if len(past) < 4 and next_quarter >= horizon:
        if not any(abs((e - next_quarter).days) <= 30 for e, _ in estimates):
            estimates.append((next_quarter, QUARTER_MARGIN_DAYS))
    return estimates


def entry_block_reason(
    cfg, calendar: "EarningsCalendar", base: str, underlying_type: str, asset_group: str, ts_ms: int
) -> str:
    """Lý do không được MỞ lệnh mới lúc này (phiên giao dịch, rồi tới lịch báo cáo), hoặc chuỗi rỗng."""
    if cfg.enable_session_filter:
        reason = session_block_reason(
            underlying_type, asset_group, ts_ms, cfg.session_skip_open_minutes, cfg.session_skip_close_minutes
        )
        if reason:
            return reason
    if cfg.enable_earnings_filter and asset_group == "TRADFI":
        return calendar.block_reason(base, ts_ms)
    return ""


class EarningsCalendar:
    def __init__(self, cache_file: Path, manual_file: Path, days_before: int = 1, days_after: int = 1):
        self.cache_file = cache_file
        self.manual_file = manual_file
        self.days_before = days_before
        self.days_after = days_after
        self._next_attempt = 0.0
        self._warned: set[str] = set()
        self._data = self._load_cache()

    def _load_cache(self) -> dict:
        try:
            raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
            return {"fetched_at": float(raw["fetched_at"]), "dates": dict(raw["dates"])}
        except (OSError, ValueError, KeyError, TypeError):
            return {"fetched_at": 0.0, "dates": {}}

    def refresh_if_needed(self, bases: list[str]) -> None:
        """Cập nhật tối đa 1 lần/ngày. Lỗi mạng không làm dừng bot: dùng cache cũ và thử lại sau 1 giờ."""
        wanted = [b for b in bases if b not in ETF_BASES]
        now = time.time()
        fresh = now - self._data["fetched_at"] < REFRESH_SECONDS
        if not wanted or now < self._next_attempt or (fresh and all(b in self._data["dates"] for b in wanted)):
            return
        self._next_attempt = now + RETRY_SECONDS
        try:
            with requests.Session() as s:
                s.headers.update(HEADERS)
                r = s.get(SEC_TICKERS_URL, timeout=TIMEOUT)
                r.raise_for_status()
                ciks = {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}
                dates = dict(self._data["dates"])
                for base in wanted:
                    if base not in ciks:
                        dates[base] = []
                        continue
                    r = s.get(SEC_FILINGS_URL.format(cik=ciks[base]), timeout=TIMEOUT)
                    r.raise_for_status()
                    dates[base] = [d.isoformat() for d in extract_earnings_dates(r.json())]
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning(f"[LỊCH BÁO CÁO] Không cập nhật được từ SEC ({type(exc).__name__}) -> dùng dữ liệu cũ.")
            return
        self._data = {"fetched_at": now, "dates": dates}
        tmp = self.cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
        os.replace(tmp, self.cache_file)

    def actual_dates(self, base: str) -> list[date]:
        return [date.fromisoformat(d) for d in self._data["dates"].get(base, [])]

    def windows(self, base: str, today: date) -> list[tuple[date, date, str]]:
        """Các khoảng ngày (theo giờ New York, tính cả 2 đầu) không được mở lệnh mới."""
        actual = self.actual_dates(base)
        confirmed = sorted(set(actual) | set(parse_manual_dates(self.manual_file).get(base, [])))
        before, after = timedelta(days=self.days_before), timedelta(days=self.days_after)
        out = [(d - before, d + after, f"báo cáo {d:%d/%m/%Y}") for d in confirmed]
        for est, margin in estimate_next_dates(actual, today):
            if any(abs((est - c).days) <= SAME_EVENT_DAYS for c in confirmed):
                continue
            m = timedelta(days=margin)
            out.append((est - m, est + m, f"báo cáo dự kiến ~{est:%d/%m/%Y} (±{margin} ngày)"))
        return out

    def block_reason(self, base: str, ts_ms: int) -> str:
        if base in ETF_BASES:
            return ""
        today = to_new_york(ts_ms).date()
        windows = self.windows(base, today)
        if not windows and base not in self._warned:
            self._warned.add(base)
            logger.warning(
                f"[LỊCH BÁO CÁO] Chưa có ngày báo cáo nào của {base} -> KHÔNG lọc được mã này. "
                f"Hãy thêm ngày vào {self.manual_file.name} nếu bạn biết."
            )
        for start, end, label in windows:
            if start <= today <= end:
                return f"Sát ngày {label}"
        return ""
