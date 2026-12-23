"""Bản tin đầu phiên: lúc nào gửi và nội dung gì."""
import logging
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from datetime import time as clock
from typing import Callable

from hybrid.levels import Levels, compute_levels, fetch_bars, us_open_ms, zones
from market_calendar import us_market_holidays

logger = logging.getLogger("hybrid")
VN = timezone(timedelta(hours=7))
BRIEF_TIME = clock(20, 30)
BEFORE_OPEN = timedelta(minutes=30)  # mùa hè Mỹ mở đúng 20h30 nên bản tin phải sớm hơn
MAX_FEE_R = 0.25  # phí vượt mức này thì mã chỉ nên dùng để xem bối cảnh
STOP_ATR = 1.5
PART_LIMIT = 3500  # Telegram giới hạn 4096 ký tự mỗi tin
NAMES = {
    "PDH": "Previous Day High", "PDL": "Previous Day Low", "AH": "Asian Session High", "AL": "Asian Session Low",
    "LH": "European Session High", "LL": "European Session Low",
    "VAH": "VAH", "POC": "POC", "VAL": "VAL", "VWAP": "VWAP",
}  # fmt: skip
ZONES = {
    "inside": "🟦 trong Value Area (prioritize Mean Reversion)",
    "above": "🔼 trên Value Area (prioritize Uptrend)",
    "below": "🔽 dưới Value Area (prioritize Downtrend)",
    "": "chưa đủ dữ liệu Value Area",
}


def us_open(day: date) -> datetime:
    return datetime.fromtimestamp(us_open_ms(day) / 1000, VN)


def due_day(now: datetime, last_sent: str) -> str:
    """Ngày (VN) cần gửi bản tin ngay lúc này, hoặc chuỗi rỗng. Bot bật trễ thì vẫn gửi bù tới nửa đêm."""
    now = now.astimezone(VN)
    day = now.date()
    start = min(datetime.combine(day, BRIEF_TIME, VN), us_open(day) - BEFORE_OPEN)
    return day.isoformat() if day.weekday() < 5 and now >= start and last_sent != day.isoformat() else ""


def brief_levels(kind: str, bars, now: datetime) -> Levels:
    """Sau giờ Mỹ mở, mốc lấy đúng như cảnh báo đã chốt lúc mở cửa (từ nến trước giờ mở); giá, ATR hiện tại và VWAP vẫn là
    số mới nhất. Tính lại từ đầu thì Value Area của cổ phiếu tính cả phiên đang chạy và nhảy hẳn so với mốc cảnh báo."""
    live = compute_levels(kind, bars)
    cut = us_open_ms(now.astimezone(VN).date())
    before = bars[bars[:, 0] < cut]
    if bars[-1, 0] < cut or len(before) < 200:
        return live
    frozen = compute_levels(kind, before)
    marks = {k: v for k, v in frozen.marks.items() if k != "VWAP"} | ({"VWAP": live.marks["VWAP"]} if "VWAP" in live.marks else {})
    return replace(frozen, price=live.price, marks=marks, atr_now=live.atr_now)


def fee_r(lv: Levels, fee_rate: float) -> float:
    return 2 * fee_rate * lv.price / (STOP_ATR * lv.atr_us)


def header(now: datetime) -> str:
    now = now.astimezone(VN)
    opens = us_open(now.date())
    if now.weekday() >= 5 or now.date() in us_market_holidays(now.year):
        session = "Hôm nay thị trường Mỹ nghỉ"
    elif now < opens:
        session = f"Mỹ mở cửa lúc {opens:%H:%M}, còn {int((opens - now).total_seconds() // 60)} phút"
    else:
        session = f"Mỹ đã mở cửa từ {opens:%H:%M}, mốc giữ như lúc mở cửa"
    return f"📰 <b>Bản tin {now:%d/%m %H:%M}</b>\n{session}"


def symbol_block(base: str, lv: Levels, fmt: Callable[[float], str], fee_rate: float) -> str:
    """Hộp giá: High/Low là vùng gần nhất trên/dưới giá, cùng cách gộp mốc với cảnh báo chạm vùng."""

    def where(zone) -> str:
        lo, hi, names = zone
        return f"{fmt(lo) if lo == hi else f'{fmt(lo)} - {fmt(hi)}'} ({' + '.join(NAMES[n] for n in names)})"

    found, m = zones(lv), {k: fmt(v) for k, v in lv.marks.items()}
    above, below = [z for z in found if z[0] > lv.price], [z for z in found if z[1] < lv.price][::-1]
    lines = [f"<b>{base} {fmt(lv.price)}</b> {ZONES[lv.zone]}"]
    lines += [f"📍 Đang ở vùng {where(z)}" for z in found if z[0] <= lv.price <= z[1]]
    lines.append(f"🔺 High <b>{where(above[0])}</b>, cách {(above[0][0] - lv.price) / lv.atr_us:.1f} ATR" if above else "🔺 High: không có, giá trên mọi mốc")
    lines.append(f"🔻 Low <b>{where(below[0])}</b>, cách {(lv.price - below[0][1]) / lv.atr_us:.1f} ATR" if below else "🔻 Low: không có, giá dưới mọi mốc")
    if above[1:]:
        lines.append(f"Trên nữa: {', '.join(map(where, above[1:]))}")
    if below[1:]:
        lines.append(f"Dưới nữa: {', '.join(map(where, below[1:]))}")
    other = [f"{k} {m[k]}" for k in ("POC", "VWAP") if k in m] + ([f"Asian Session {m['AL']} - {m['AH']}"] if "AH" in m else [])
    lines.append(" | ".join(other + [f"ATR giờ Mỹ {lv.atr_us / lv.price:.2%} (đang {lv.atr_now / lv.price:.2%})"]))
    fee = fee_r(lv, fee_rate)
    if fee > MAX_FEE_R:
        lines.append(f"⚠️ SL {STOP_ATR:g} ATR tốn {fee:.2f}R phí: chỉ nên xem bối cảnh")
    return "\n".join(lines)


def suggest(found: dict[str, Levels], fee_rate: float) -> list[str]:
    ok = (b for b, lv in found.items() if fee_r(lv, fee_rate) <= MAX_FEE_R)
    return sorted(ok, key=lambda b: found[b].nearest()[1])[:3]


def ranking(top: list[str]) -> str:
    if not top:
        return "Không có mã nào đủ biên độ so với phí."
    return f"👀 Gần mốc nhất: <b>{', '.join(top)}</b>\n<i>Chỉ xếp theo khoảng cách tới mốc, không phải dự báo.</i>"


def build_brief(
    kinds: dict[str, str], fmt: Callable[[str, float], str], fee_rate: float, now: datetime, fetch=fetch_bars
) -> tuple[list[str], list[str]]:
    """(các tin nhắn của bản tin, mã gợi ý). Một mã lỗi thì vẫn gửi các mã còn lại; lỗi hết thì ném lỗi để thử lại."""
    found: dict[str, Levels] = {}
    failed = []
    for base, kind in kinds.items():
        try:
            found[base] = brief_levels(kind, fetch(base), now)
        except Exception as exc:
            logger.warning(f"[{base}] Không tính được mốc cho bản tin: {type(exc).__name__}: {exc}")
            failed.append(base)
    if not found:
        raise ConnectionError("Không lấy được dữ liệu mã nào")
    blocks = [symbol_block(b, lv, lambda x, b=b: fmt(b, x), fee_rate) for b, lv in found.items()]
    if failed:
        blocks.append(f"⚠️ Không lấy được dữ liệu: {', '.join(failed)}")
    top = suggest(found, fee_rate)
    parts = [f"{header(now)}\n{ranking(top)}"]
    for block in blocks:
        if len(parts[-1]) + len(block) > PART_LIMIT:
            parts.append(block)
        else:
            parts[-1] += "\n\n" + block
    return parts, top
