"""Phép tính thuần (không gọi mạng): đọc lệnh người dùng gõ, khối lượng, TP, hòa vốn."""
import re
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from typing import Optional

MAX_SL_DISTANCE = 0.10  # SL xa hơn 10% gần như chắc chắn là gõ nhầm số
USAGE = (
    "Cú pháp: <code>/long BTC</code> (bot tự tính SL), <code>/long BTC sl 98500</code> hoặc <code>/short ANT sl 1.5%</code> (SL cách giá vào 1.5%)\n"
    "Tùy chọn thêm: <code>tp 101000</code> (mốc TP), <code>risk 1</code> (% vốn mất nếu chạm SL)"
)


class OrderError(ValueError):
    """Lệnh không hợp lệ; nội dung lỗi được gửi thẳng cho người dùng."""


@dataclass(frozen=True)
class OrderRequest:
    side: str
    base: str
    sl: Optional[float] = None  # None (và không có sl_pct): bot tự tính trước khi lập kế hoạch
    tp2: Optional[float] = None
    risk_pct: Optional[float] = None
    sl_pct: Optional[float] = None  # SL cách giá vào theo tỷ lệ (0.015 = 1.5%), tính lại theo giá lúc bấm xác nhận


def parse_order(text: str) -> OrderRequest:
    words = text.strip().lstrip("/").lower().split()
    if len(words) < 2 or words[0] not in ("long", "short") or len(words) % 2 or not re.fullmatch(r"[a-z0-9]{2,15}", words[1]):
        raise OrderError(USAGE)
    opts: dict[str, float] = {}
    for key, raw in zip(words[2::2], words[3::2]):
        if key not in ("sl", "tp", "risk") or key in opts:
            raise OrderError(USAGE)
        pct = key == "sl" and raw.endswith("%")
        number = raw[:-1] if pct else raw
        if not re.fullmatch(r"\d+(\.\d+)?", number) or float(number) <= 0:
            raise OrderError(f"Số sau “{key}” không đọc được. Dùng dấu chấm cho phần lẻ, không ngăn hàng nghìn (vd 98500.5 hoặc 1.5%).")
        opts["sl_pct" if pct else key] = float(number) / 100 if pct else float(number)
    risk_pct = opts["risk"] / 100 if "risk" in opts else None
    base = words[1].upper().removesuffix("USDT")
    return OrderRequest(words[0].upper(), base, opts.get("sl"), opts.get("tp"), risk_pct, opts.get("sl_pct"))


def side_sign(side: str) -> int:
    return 1 if side == "LONG" else -1


def check_levels(side: str, entry: float, sl: float, tp2: Optional[float], tp1_r: float) -> None:
    sign, dist = side_sign(side), abs(entry - sl)
    if sign * (entry - sl) <= 0:
        raise OrderError(f"Lệnh {side} cần SL {'dưới' if sign > 0 else 'trên'} giá hiện tại {entry:,.10g}, bạn gõ {sl:,.10g}.")
    if dist / entry > MAX_SL_DISTANCE:
        raise OrderError(f"SL {sl:,.10g} cách giá {entry:,.10g} tới {dist / entry:.1%}. Kiểm tra lại số vừa gõ.")
    if tp2 is not None and sign * (tp2 - entry) <= tp1_r * dist:
        raise OrderError(f"TP {tp2:,.10g} phải xa hơn mức {tp1_r:g}R = {entry + sign * tp1_r * dist:,.10g}.")


def floor_step(qty: float, step: float) -> float:
    s = Decimal(str(step))
    return float((Decimal(str(qty)) / s).to_integral_value(ROUND_DOWN) * s)


def ceil_step(qty: float, step: float) -> float:
    s = Decimal(str(step))
    return float((Decimal(str(qty)) / s).to_integral_value(ROUND_UP) * s)


def loss_per_unit(entry: float, sl: float, fee_rate: float) -> float:
    """Lỗ trên mỗi đơn vị khi chạm SL, gồm phí hai chiều."""
    return abs(entry - sl) + fee_rate * (entry + sl)


def fee_in_r(entry: float, sl: float, fee_rate: float) -> float:
    return fee_rate * (entry + sl) / abs(entry - sl)


def position_size(entry: float, sl: float, risk_usdt: float, fee_rate: float, max_notional: float) -> tuple[float, bool]:
    """Khối lượng để chạm SL thì lỗ đúng `risk_usdt`, kèm cờ bị kẹp bởi ký quỹ."""
    qty, cap = risk_usdt / loss_per_unit(entry, sl, fee_rate), max_notional / entry
    return (cap, True) if qty > cap else (qty, False)


def split_legs(qty: float, entry: float, step: float, min_qty: float, min_notional: float) -> tuple[float, float, float]:
    """(TP1, TP2, phần chạy theo SL đuổi). Quá nhỏ để chia ba thì chia hai, nhỏ nữa thì chỉ đặt một TP2."""

    def ok(q: float) -> bool:
        return q >= min_qty and q * entry >= min_notional

    total = Decimal(str(qty))
    third, half = floor_step(qty / 3, step), floor_step(qty / 2, step)
    if ok(third):
        return third, third, float(total - 2 * Decimal(str(third)))
    if ok(half):
        return half, 0.0, float(total - Decimal(str(half)))
    return 0.0, qty, 0.0


def breakeven_price(entry: float, side: str, fee_rate: float) -> float:
    """Giá thoát mà lãi vừa đủ trả phí hai chiều, cộng chút trượt giá."""
    return entry * (1 + side_sign(side) * (2 * fee_rate + 0.0002))


def atr(highs: list, lows: list, closes: list, n: int = 14) -> float:
    """ATR Wilder trên các nến ĐÃ ĐÓNG."""
    value = highs[0] - lows[0]
    for high, low, prev in zip(highs[1:], lows[1:], closes[:-1]):
        value += (max(high - low, abs(high - prev), abs(low - prev)) - value) / n
    return float(value)
