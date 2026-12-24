"""
Cảnh báo thời gian thực trong phiên: chạm vùng -> Push -> Balance, và quét thanh khoản.

`Detector` chỉ phụ thuộc vào nến: cho cùng dãy nến thì luôn ra cùng cảnh báo. Nhờ vậy bot bật lại giữa phiên chỉ cần chạy lại
các nến đầu phiên để lấy lại trạng thái, và có thể đo số cảnh báo trên dữ liệu quá khứ bằng đúng code này.
Mốc giá tính từ các nến TRƯỚC nến đang xét, và đóng băng từ lúc Mỹ mở cửa.
"""
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from hybrid.brief import BEFORE_OPEN, BRIEF_TIME, NAMES, VN, us_open
from hybrid.levels import BAR_MS, MAX_STALE_MS, MERGE_ATR, STOP_BUFFER_ATR, Levels, compute_levels, fetch_rows, us_open_ms, zones
from market_calendar import us_market_holidays

logger = logging.getLogger("hybrid")
NEAR_ATR = 0.5
PUSH_RANGE_ATR = 1.5
PUSH_VOLUME = 2.0
PUSH_COOLDOWN_BARS = 2
BALANCE_BARS = 3
BALANCE_WITHIN_BARS = 8  # Balance phải hình thành trong 2 giờ sau Push
SWEEPABLE = {"PDH": 1, "LH": 1, "PDL": -1, "LL": -1}  # 1: đỉnh, -1: đáy
POLL_SECONDS = 15
OUTAGE_SECONDS = 180
TOUCH_GRACE_MS = 2 * 60_000  # chạm ở những giây cuối nến chỉ thấy được sau khi nến đã đóng
ALERT_TTL_SECONDS = 15 * 60


@dataclass(frozen=True)
class Alert:
    kind: str  # touch, push, sweep, balance
    ts: int  # thời điểm phát hiện (ms)
    text: str
    loud: bool
    stops: tuple[tuple[str, str], ...] = ()  # (long/short, SL theo cấu trúc hoặc rỗng để bot tự tính) cho nút vào lệnh
    # Cho nhật ký (hybrid.journal): giá tham chiếu, vùng hoặc hộp giá, hướng giá đi tới vùng (1 từ dưới lên, -1 từ trên xuống)
    price: float = 0.0
    zone: tuple[float, float] = (0.0, 0.0)
    dir: int = 0
    atr: float = 0.0


def order_buttons(base: str, stops: tuple[tuple[str, str], ...], ts_ms: int = 0) -> Optional[list]:
    """Nút vào lệnh. `ts_ms`: lúc phát hiện cảnh báo, để bot từ chối nút đã cũ."""
    names = {"long": "🟢 LONG", "short": "🔴 SHORT"}
    when = f":{ts_ms // 1000}" if ts_ms else ""
    return [[(f"{names[side]} {base}", f"trade:{side}:{base}:{sl}{when}") for side, sl in stops]] if stops else None


def label(names: list[str]) -> str:
    return " + ".join(NAMES[n] for n in names)


class Detector:
    """Trạng thái cảnh báo của một mã trong một buổi. Cột nến như `levels.fetch_rows`."""

    def __init__(self, base: str, kind: str, start_ms: int, fmt: Callable[[float], str]):
        self.base, self.kind, self.start, self.fmt = base, kind, start_ms, fmt
        self.us_open = us_open_ms(datetime.fromtimestamp(start_ms / 1000, VN).date())
        self._touched: dict[str, float] = {}  # tên mốc -> giá mốc lúc báo
        self._swept: set[str] = set()
        self._push: Optional[tuple[int, int, float]] = None  # (giờ mở nến, hướng, biên độ) của Push gần nhất
        self._balanced = False
        self._next = start_ms  # giờ mở của nến kế tiếp cần xét
        self._frozen: Optional[Levels] = None

    def _levels(self, bars: np.ndarray, i: int) -> Levels:
        if self._frozen:
            return self._frozen
        lv = compute_levels(self.kind, bars[:i])
        if bars[i, 0] >= self.us_open:
            self._frozen = lv
            # Trước giờ Mỹ mở, đỉnh/đáy Âu và VAH/VAL còn thay đổi. Mốc đã dời hẳn thì là mốc mới, được báo lại.
            self._touched = {n: x for n, x in self._touched.items() if abs(lv.marks.get(n, x) - x) < MERGE_ATR * lv.atr_us}
        return lv

    def update(self, bars: np.ndarray, closed: int) -> list[Alert]:
        """`bars[:closed]` là nến đã đóng; nến sau đó (nếu có) đang chạy và chỉ dùng để báo chạm vùng."""
        alerts: list[Alert] = []
        for i in range(int(np.searchsorted(bars[:, 0], self._next)), len(bars)):
            lv = self._levels(bars, i)
            found = zones(lv)
            self._check_touch(bars[i], bars[i - 1, 4], lv, found, alerts)
            if i < closed:
                self._check_closed(bars, i, lv, found, alerts)
                self._next = int(bars[i, 0]) + BAR_MS
        return alerts

    def _check_touch(self, bar, before: float, lv: Levels, found, alerts: list[Alert]) -> None:
        """Chỉ báo khi giá thật sự chạm vào vùng. `before`: giá đóng nến trước, để biết giá đi tới từ phía nào."""
        for lo, hi, names in found:
            if bar[3] <= hi and bar[2] >= lo and not set(names) <= set(self._touched):
                self._touched.update({n: lv.marks[n] for n in names})
                way = 1 if before < lo else -1 if before > hi else 0
                what = {1: "🔺 {} chạm High", -1: "🔻 {} chạm Low", 0: "📍 {} đang ở vùng"}[way]
                where = self.fmt(lo) if lo == hi else f"{self.fmt(lo)} - {self.fmt(hi)}"
                text = f"<b>{what.format(self.base)} {where}</b>\n{label(names)}. Giá hiện tại {self.fmt(bar[4])}, mở chart xem."
                edge = lo if way > 0 else hi if way < 0 else float(bar[4])
                alerts.append(Alert("touch", int(bar[0]), text, True, (("long", ""), ("short", "")), edge, (lo, hi), way, float(lv.atr_us)))

    def _check_closed(self, bars: np.ndarray, i: int, lv: Levels, found, alerts: list[Alert]) -> None:
        t, o, h, lo, c, vol = bars[i, :6]
        done, unit = int(t) + BAR_MS, lv.atr_us

        def near(low: float, high: float) -> list[str]:
            pad = NEAR_ATR * unit
            return [n for a, b, names in found if low <= b + pad and high >= a - pad for n in names]

        # Quét thanh khoản: vượt đỉnh/đáy rồi đóng nến quay lại, trong một hoặc hai nến
        for side in (1, -1):
            extreme, names = (h if side > 0 else lo), []
            for name, s in SWEEPABLE.items():
                x = lv.marks.get(name)
                if s != side or x is None or name in self._swept or side * (c - x) >= 0:
                    continue
                prev = bars[i - 1]
                one_bar = side * (o - x) <= 0 and side * (extreme - x) > 0
                two_bars = side * (prev[1] - x) <= 0 and side * (prev[4] - x) > 0
                if one_bar or two_bars:
                    names.append(name)
                    if two_bars:
                        extreme = side * max(side * extreme, side * (prev[2] if side > 0 else prev[3]))
            if names:
                self._swept |= set(names)
                order, stop = ("short", extreme + STOP_BUFFER_ATR * unit) if side > 0 else ("long", extreme - STOP_BUFFER_ATR * unit)
                alerts.append(Alert("sweep", done, (
                    f"🪤 <b>{self.base} Liquidity Sweep {label(names)}</b> (đóng nến quay lại)\nRâu tới {self.fmt(extreme)}, đóng {self.fmt(c)}\n"
                    f"Chart xác nhận đảo chiều thì {order.upper()}, SL {self.fmt(stop)}"
                ), True, ((order, self._plain(stop)),), float(c), (extreme, extreme), side, unit))  # fmt: skip

        # Push: nến rộng VÀ khối lượng lớn
        body, size = c - o, h - lo
        if size > PUSH_RANGE_ATR * unit and vol > PUSH_VOLUME * bars[i - 20 : i, 5].mean():
            side = 1 if body >= 0 else -1
            repeated = self._push and self._push[1] == side and t - self._push[0] <= PUSH_COOLDOWN_BARS * BAR_MS
            self._push, self._balanced = (int(t), side, size), False
            at = near(lo, h)
            if at and not repeated:
                alerts.append(Alert("push", done, (
                    f"{'🚀' if side > 0 else '🔻'} <b>{self.base} Push {'lên' if side > 0 else 'xuống'}</b> gần {label(at)}\n"
                    f"Nến {size / unit:.1f} ATR, volume x{vol / bars[i - 20 : i, 5].mean():.1f}. Đừng đuổi theo, chờ Balance."
                ), False, (), float(c), (float(lo), float(h)), side, unit))  # fmt: skip
            return

        # Balance: ba nến sau Push có thân hẹp dần, sát vùng quan trọng
        if not self._push or self._balanced:
            return
        since = round((t - self._push[0]) / BAR_MS)
        if not BALANCE_BARS <= since <= BALANCE_WITHIN_BARS:
            return
        box = bars[i - BALANCE_BARS + 1 : i + 1]
        bodies = np.abs(box[:, 4] - box[:, 1])
        top, bottom = float(box[:, 2].max()), float(box[:, 3].min())
        at = near(bottom, top)
        if at and np.all(np.diff(bodies) < 0) and top - bottom < self._push[2]:
            self._balanced = True
            pad = STOP_BUFFER_ATR * unit
            alerts.append(Alert("balance", done, (
                f"⏳ <b>{self.base} đang Balance</b> sau Push {'lên' if self._push[1] > 0 else 'xuống'}, sát {label(at)}\n"
                f"Hộp {self.fmt(bottom)} - {self.fmt(top)}. Mở chart chờ Decision.\n"
                f"Phá lên: LONG, SL {self.fmt(bottom - pad)}\nPhá xuống: SHORT, SL {self.fmt(top + pad)}"
            ), True, (("long", self._plain(bottom - pad)), ("short", self._plain(top + pad))), float(c), (bottom, top), self._push[1], unit))  # fmt: skip

    def _plain(self, price: float) -> str:
        return self.fmt(price).replace(",", "")  # để gắn vào nút vào lệnh


def session_start(now: datetime) -> Optional[datetime]:
    """Giờ bắt đầu canh của buổi đang diễn ra (tới 0h VN), hoặc None. Nghỉ cuối tuần và ngày lễ Mỹ."""
    now = now.astimezone(VN)
    day = now.date()
    if day.weekday() >= 5 or day in us_market_holidays(day.year):
        return None
    start = min(datetime.combine(day, BRIEF_TIME, VN), us_open(day) - BEFORE_OPEN)
    return start if now >= start else None


class Monitor:
    """Luồng nền canh các mã đang chọn. Chỉ đọc dữ liệu công khai và gửi tin, không đụng tới lệnh."""

    def __init__(self, kinds: dict[str, str], fmt: Callable[[str, float], str], send: Callable[..., None], log_file: Path):
        self.kinds, self.fmt, self.send, self.log_file = kinds, fmt, send, log_file
        self.focus: tuple[str, ...] = ()  # luồng chính gán lại nguyên bộ, không sửa tại chỗ
        self._detectors: dict[tuple[str, int], Detector] = {}
        self._rows: dict[str, np.ndarray] = {}
        self._failing: dict[str, float] = {}
        self._told: set[str] = set()

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                self.step(datetime.now(timezone.utc))
            except Exception:
                logger.exception("Lỗi vòng cảnh báo")
            time.sleep(POLL_SECONDS)

    def step(self, now: datetime) -> None:
        start = session_start(now)
        if start is None:
            self._detectors.clear()
            self._rows.clear()
            self._failing.clear()
            return
        for base in self.focus:
            if base not in self.kinds:
                continue
            try:
                self._check(base, int(start.timestamp() * 1000), int(now.timestamp() * 1000))
            except Exception as exc:
                logger.warning(f"[{base}] Chưa canh được: {type(exc).__name__}: {exc}")
                since = self._failing.setdefault(base, time.time())
                if time.time() - since > OUTAGE_SECONDS and base not in self._told:
                    self._told.add(base)
                    self.send(f"⚠️ {base}: hơn {OUTAGE_SECONDS // 60} phút chưa lấy được giá, tạm thời không có cảnh báo.")
                continue
            self._failing.pop(base, None)
            if base in self._told:
                self._told.discard(base)
                self.send(f"✅ {base}: đã có giá trở lại.")

    def _check(self, base: str, start_ms: int, now_ms: int) -> None:
        rows = self._load(base)
        closed = int(np.searchsorted(rows[:, 0], now_ms - BAR_MS, side="right"))
        if now_ms - (rows[closed - 1, 0] + BAR_MS) > MAX_STALE_MS:
            raise LookupError("nến quá cũ")
        key = (base, start_ms)
        if key not in self._detectors:
            self._detectors[key] = Detector(base, self.kinds[base], start_ms, lambda x: self.fmt(base, x))
        for alert in self._detectors[key].update(rows, closed):
            if now_ms - alert.ts > BAR_MS + (TOUCH_GRACE_MS if alert.kind == "touch" else 0):
                continue  # chuyện cũ trước khi bot bật hoặc trước khi chọn mã này
            logger.info(alert.text.replace("\n", " | "))
            self.send(alert.text, buttons=order_buttons(base, alert.stops, alert.ts), silent=not alert.loud, ttl=ALERT_TTL_SECONDS)
            self._log(base, alert)

    def _load(self, base: str) -> np.ndarray:
        old = self._rows.get(base)
        rows = fetch_rows(base, 1000 if old is None else 50)
        if old is not None:
            if rows[0, 0] > old[-1, 0] + BAR_MS:  # mất mạng quá lâu nên bị hở
                rows = fetch_rows(base, 1000)
            else:
                rows = np.vstack([old[old[:, 0] < rows[0, 0]], rows])[-1100:]
        self._rows[base] = rows
        return rows

    def _log(self, base: str, alert: Alert) -> None:
        stops = [[side, float(sl) if sl else None] for side, sl in alert.stops]
        row = {"ts": alert.ts, "at": datetime.fromtimestamp(alert.ts / 1000, VN).isoformat(timespec="minutes"),
               "symbol": base, "kind": alert.kind, "text": alert.text, "price": alert.price, "lo": alert.zone[0],
               "hi": alert.zone[1], "dir": alert.dir, "atr": alert.atr, "stops": stops}  # fmt: skip
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

