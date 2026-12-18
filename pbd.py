"""
Mô hình PBD của Patrick Nill trên khung 15m: cú đẩy mạnh (impulse) -> hộp cân bằng (range) -> đánh cái HỘP.

Những gì lấy từ các bản tóm tắt phỏng vấn công khai của Nill:
- P = đẩy LÊN rồi đi ngang; b = đẩy XUỐNG rồi đi ngang. Không bao giờ đuổi theo cú đẩy.
- Hộp 15m cần nửa ngày tới một ngày để hình thành và có ít nhất 3 lần chạm biên.
- Vào lệnh khi (1) phá hộp -> hồi về biên -> đóng nến xác nhận, hoặc (2) phá vỡ giả rồi quay lại trong hộp.
- SL đặt sau cấu trúc, mục tiêu là vùng giá cân bằng kế tiếp hoặc ~3R, chốt non ~30%.
- Hộp nằm ngay VAH/VAL tuần thì mạnh hơn.

Nill không công bố công thức chính xác, nên các NGƯỠNG SỐ dưới đây là diễn giải của bot, không phải của Nill.
KẾT QUẢ KIỂM CHỨNG (12/2026): thua lỗ trên cả rổ chính lẫn hai tập dữ liệu chưa từng dùng (PF 0.65 - 0.78),
nên module này KHÔNG được bot chạy thật sử dụng. Chạy lại: `python backtest_montecarlo.py --strategy pbd`.

"D" không được định nghĩa trong các nguồn trên: ở đây là hộp có POC nằm giữa và không có cú đẩy, chỉ để gắn nhãn.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from indicators import compute_volume_profile_arrays


@dataclass(frozen=True)
class PbdParams:
    box_lengths: tuple = (48, 72, 96)  # 12h, 18h, 24h trên khung 15m
    impulse_bars: int = 32
    min_impulse_atr: float = 6.0
    max_box_to_impulse: float = 0.5
    min_touches: int = 3
    touch_zone: float = 0.20
    trigger_window: int = 16
    stop_buffer_atr: float = 0.25
    min_stop_pct: float = 0.006
    max_stop_pct: float = 0.045
    min_target_r: float = 2.0
    target_r: float = 3.0
    tp1_r: float = 1.5
    tp1_ratio: float = 0.30
    require_shape: bool = True
    setups: tuple = ("BREAKOUT_RETEST", "FAILED_BREAK")
    require_weekly_edge: bool = False


@dataclass(frozen=True)
class PbdBox:
    shape: str  # "P", "b" hoặc "D"
    start: int
    end: int  # nến cuối cùng của hộp (tính cả)
    high: float
    low: float
    impulse_origin: float

    @property
    def height(self) -> float:
        return self.high - self.low


def count_alternating_touches(high: np.ndarray, low: np.ndarray, top: float, bottom: float, zone: float) -> int:
    """Đếm số lần giá chạm luân phiên hai biên của hộp."""
    band = (top - bottom) * zone
    touches, last = 0, 0
    for hi, lo in zip(high, low):
        side = 1 if hi >= top - band else (-1 if lo <= bottom + band else 0)
        if side and side != last:
            touches += 1
            last = side
    return touches


def classify_profile_shape(
    high: np.ndarray, low: np.ndarray, volume: np.ndarray, start: int, end: int
) -> str:
    """P: khối lượng dồn ở nửa trên, b: dồn ở nửa dưới, D: cân bằng ở giữa."""
    vp = compute_volume_profile_arrays(low, high, volume, end, 0.0, lookback_bars=end - start + 1, num_bins=24)
    if not vp["valid"]:
        return "D"
    top, bottom = float(high[start : end + 1].max()), float(low[start : end + 1].min())
    pos = (vp["poc"] - bottom) / max(top - bottom, 1e-10)
    return "P" if pos >= 0.60 else ("b" if pos <= 0.40 else "D")


def find_box(a, end: int, n: int, p: PbdParams) -> Optional[PbdBox]:
    """Tìm hộp dài `n` nến kết thúc tại `end`, có cú đẩy đủ lớn ngay phía trước."""
    start = end - n + 1
    imp0 = start - p.impulse_bars
    if imp0 < 20:
        return None
    top, bottom = float(a.high[start : end + 1].max()), float(a.low[start : end + 1].min())
    height = top - bottom
    atr = float(a.atr[start])
    if height <= 0 or not atr > 0:
        return None
    up = top - float(a.low[imp0:start].min())
    down = float(a.high[imp0:start].max()) - bottom
    impulse = max(up, down)
    if impulse < p.min_impulse_atr * atr or height > p.max_box_to_impulse * impulse:
        return None
    if count_alternating_touches(a.high[start : end + 1], a.low[start : end + 1], top, bottom, p.touch_zone) < p.min_touches:
        return None
    shape = "P" if up > down else "b"
    if p.require_shape and classify_profile_shape(a.high, a.low, a.volume, imp0, end) != shape:
        return None
    origin = float(a.low[imp0:start].min()) if shape == "P" else float(a.high[imp0:start].max())
    return PbdBox(shape, start, end, top, bottom, origin)


def _trigger(a, i: int, box: PbdBox, sign: int, p: PbdParams) -> Optional[tuple[str, float]]:
    """Trả về (tên setup, cực trị để đặt SL phía sau) nếu nến `i` là nến xác nhận."""
    edge = box.high if sign > 0 else box.low
    opposite = box.low if sign > 0 else box.high
    first = box.end + 1
    closes, probes = a.close[first : i + 1], (a.low if sign > 0 else a.high)[first : i + 1]

    if "BREAKOUT_RETEST" in p.setups and len(closes) >= 3:
        # nến đầu tiên phá hộp -> hồi chạm biên -> nến i đóng vượt qua nến phá hộp
        if sign * (closes[0] - edge) > 0:
            breakout = (a.high if sign > 0 else a.low)[first]
            pulled = sign * (probes[1:] - edge) <= 0.10 * box.height
            confirmed_before = np.any(sign * (closes[1:-1] - breakout) > 0)
            if pulled.any() and not confirmed_before and sign * (closes[-1] - breakout) > 0:
                extreme = float(probes[1:].min() if sign > 0 else probes[1:].max())
                if sign * (extreme - (box.high + box.low) / 2) > 0:
                    return "BREAKOUT_RETEST", extreme

    if "FAILED_BREAK" in p.setups and len(closes) >= 2:
        # phá biên đối diện nhưng đóng nến trở lại trong hộp
        outside_before = np.all(sign * (closes[:-1] - opposite) < 0)
        if outside_before and sign * (closes[-1] - opposite) > 0 and sign * (edge - closes[-1]) > 0:
            return "FAILED_BREAK", float(probes.min() if sign > 0 else probes.max())
    return None


def find_pbd_signal(a, i: int, p: PbdParams = PbdParams()) -> Optional[dict]:
    """
    Tìm kèo PBD tại nến 15m đã đóng `i`. `a` cần các mảng open/high/low/close/volume/atr.
    Hộp phải kết thúc ngay trước nến phá vỡ đầu tiên, nên chỉ thử các điểm kết thúc có nến đóng ra ngoài.
    """
    price, atr = float(a.close[i]), float(a.atr[i])
    if i < 200 or not atr > 0:
        return None
    for back in range(2, p.trigger_window + 1):
        end = i - back
        for n in p.box_lengths:
            top, bottom = a.high[end - n + 1 : end + 1].max(), a.low[end - n + 1 : end + 1].min()
            if bottom <= a.close[end + 1] <= top:
                continue
            up_break = a.close[end + 1] > top
            # Phá lên: hoặc theo (LONG retest) hoặc phá giả (SHORT); phá xuống thì ngược lại
            sides = ((1, "BREAKOUT_RETEST"), (-1, "FAILED_BREAK")) if up_break else (
                (-1, "BREAKOUT_RETEST"), (1, "FAILED_BREAK"))
            box = None
            for sign, setup in sides:
                if sign * (price - a.open[i]) <= 0:
                    continue
                box = box or find_box(a, end, n, p)
                if box is None:
                    break
                hit = _trigger(a, i, box, sign, p)
                if hit is None or hit[0] != setup:
                    continue
                sig = _build_signal(a, i, box, sign, setup, hit[1], price, atr, p)
                if sig:
                    return sig
    return None


def precompute_pbd_signals(a, p: PbdParams = PbdParams()) -> dict[int, dict]:
    """Toàn bộ tín hiệu của 1 mã. Chỉ xét quanh các điểm phá hộp hợp lệ, kết quả giống gọi từng nến một."""
    high, low, atr = pd.Series(a.high), pd.Series(a.low), pd.Series(a.atr)
    next_close = np.append(a.close[1:], np.nan)
    last = len(a.close) - 1
    bars: set[int] = set()
    for n in p.box_lengths:
        top, bottom = high.rolling(n).max().to_numpy(), low.rolling(n).min().to_numpy()
        prior_top = high.rolling(p.impulse_bars).max().shift(n).to_numpy()
        prior_bottom = low.rolling(p.impulse_bars).min().shift(n).to_numpy()
        impulse = np.maximum(top - prior_bottom, prior_top - bottom)
        ok = (
            ((next_close > top) | (next_close < bottom))
            & (impulse >= p.min_impulse_atr * atr.shift(n - 1).to_numpy())
            & (top - bottom <= p.max_box_to_impulse * impulse)
        )
        for end in np.flatnonzero(ok):
            bars.update(range(end + 2, min(last, end + p.trigger_window) + 1))
    found = {i: find_pbd_signal(a, i, p) for i in sorted(bars)}
    return {i: s for i, s in found.items() if s}


def _build_signal(a, i, box, sign, setup, extreme, price, atr, p) -> Optional[dict]:
    risk = max(sign * (price - (extreme - sign * p.stop_buffer_atr * atr)), p.min_stop_pct * price)
    if risk > p.max_stop_pct * price:
        return None
    with_impulse = (sign > 0) == (box.shape == "P")
    if setup == "FAILED_BREAK":
        target = box.high if sign > 0 else box.low  # biên bên kia của hộp
    elif with_impulse:
        target = price + sign * p.target_r * risk
    else:
        target = box.impulse_origin  # trả lại toàn bộ cú đẩy
    reward_r = sign * (target - price) / risk
    if reward_r < p.min_target_r:
        return None

    vp = compute_volume_profile_arrays(a.low, a.high, a.volume, box.end, price, lookback_bars=672)
    mid = (box.high + box.low) / 2
    at_weekly_edge = bool(vp["valid"]) and min(abs(mid - vp["vah"]), abs(mid - vp["val"])) <= box.height
    if p.require_weekly_edge and not at_weekly_edge:
        return None
    return {
        "side": "LONG" if sign > 0 else "SHORT",
        "setup": setup,
        "shape": box.shape,
        "with_impulse": with_impulse,
        "at_weekly_edge": at_weekly_edge,
        "entry_price": price,
        "sl_price": price - sign * risk,
        "tp1_price": price + sign * min(p.tp1_r, 0.6 * reward_r) * risk,
        "tp2_price": target,
        "sl_pct_actual": risk / price,
        "reward_r": reward_r,
        "tp1_ratio": p.tp1_ratio,
        "score": 80.0 + (5.0 if at_weekly_edge else 0.0) + min(5.0, reward_r),
        "market_regime": "TRENDING",
        "vol_scale_factor": 1.0,
    }
