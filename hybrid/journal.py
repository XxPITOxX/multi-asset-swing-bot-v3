"""
Nhật ký: chấm điểm hành vi từ lệnh thật, và "tài khoản bóng" (shadow) vào mọi cảnh báo theo luật cố định.

Chỉ đọc hai file log của bot và nến công khai của Binance, không đụng tới lệnh, nên chạy cùng lúc với bot vẫn an toàn.
Lời/lỗ giả lập quản lý lệnh đúng như bot trên nến 1 phút: một TP cho cả lệnh (hoặc TP1 1/3, TP2 1/3, phần cuối SL đuổi
khi bật HYBRID_SPLIT_TP), giá tới 1R thì SL còn 0.5R, tới 1.5R thì hòa vốn.
Nến nào chạm cả SL lẫn TP thì tính SL, nên giả lập hơi bi quan. Không tính funding.

Chạy tay trên VPS: `python -m hybrid.journal 7` (số ngày nhìn lại).
"""
import html
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests

from hybrid.brief import VN
from hybrid.config import ALERTS_FILE, TRADES_FILE, HybridConfig
from hybrid.levels import BAR_MS, KLINES_URL, _us_morning_range, auto_stop
from hybrid.risk import breakeven_price, loss_per_unit, side_sign

MIN_MS = 60_000
DAY_MS = 86_400_000
SIM_HOURS = 24  # lệnh giả lập chưa đóng sau 24 giờ thì tính theo giá lúc đó
CHASE_BARS, CHASE_ATR = 4, 1.5  # giá đã chạy quá 1.5 ATR khỏi đáy/đỉnh 1 giờ trước khi vào: đuổi giá (bằng một nến Push)
HISTORY_DAYS = 8  # nến 15m trước khoảng xem, đủ 5 phiên Mỹ để tính ATR như bot
MAX_PART = 3500  # Telegram cắt tin ở 4096 ký tự
RETRY_SECONDS = 5
RUNNING = "đang chạy"
LINK_MINUTES = 60  # lệnh mở trong 60 phút sau cảnh báo cùng mã thì coi là vào theo cảnh báo đó
STALE_MINUTES = 15  # như nút LONG/SHORT của cảnh báo hết hạn
FLIP_MINUTES = 60
DISPOSITION_RATIO = 1.2  # giữ lệnh lỗ lâu hơn lệnh lời từ mức này: dấu hiệu gồng lỗ, cắt lời sớm
BUSY_DAY = 3
MIN_SAMPLE = 20
BALANCE_WAIT_BARS = 8  # hộp Balance phải bị phá trong 2 giờ
SHADOW_GROUPS = (
    ("sweep", "Liquidity Sweep, đánh đảo chiều"),
    ("balance", "Balance, vào khi nến đóng ngoài hộp"),
    ("fade", "Chạm High/Low, đánh ngược lại"),
    ("follow", "Chạm High/Low, đánh theo hướng"),
)


# ---------------------------------------------------------------- dữ liệu
def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # dòng ghi dở khi bot tắt đột ngột
    return rows


def fetch_range(base: str, interval: str, start_ms: int, end_ms: int, http=requests) -> np.ndarray:
    """Nến đã đóng trong [start, end). Cột như `levels.fetch_rows`: giờ mở (ms), open, high, low, close, volume, volume USDT."""
    step = MIN_MS if interval == "1m" else BAR_MS
    end_ms = min(end_ms, int(time.time() * 1000) // step * step)
    out, t = [], start_ms
    while t < end_ms:
        params = {"symbol": f"{base}USDT", "interval": interval, "startTime": t, "endTime": end_ms - 1, "limit": 1500}
        r = http.get(KLINES_URL, params=params, timeout=(5, 15))
        if r.status_code == 429 or r.status_code >= 500:  # sàn đang giới hạn tần suất: chờ rồi thử lại một lần
            time.sleep(RETRY_SECONDS)
            r = http.get(KLINES_URL, params=params, timeout=(5, 15))
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        out += [[float(x) for x in (*k[:6], k[7])] for k in rows]
        t = int(rows[-1][0]) + step
    return np.array(out, dtype=float).reshape(-1, 7)


class Market:
    """Nến 1m và 15m của từng mã cho cả khoảng xem, tải một lần."""

    def __init__(self, start_ms: int, end_ms: int, fetch: Callable[..., np.ndarray] = fetch_range):
        self.start, self.end, self.fetch = start_ms, end_ms, fetch
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, base: str) -> tuple[np.ndarray, np.ndarray]:
        if base not in self._cache:
            m15 = self.fetch(base, "15m", self.start - HISTORY_DAYS * DAY_MS, self.end)
            m1 = self.fetch(base, "1m", self.start, self.end + SIM_HOURS * 3_600_000)
            self._cache[base] = (m1, m15)
        return self._cache[base]


# ---------------------------------------------------------------- giả lập quản lý lệnh
@dataclass(frozen=True)
class Sim:
    r: float  # đã trừ phí, cùng thang với R thật của bot
    why: str  # SL, hòa vốn, SL đuổi, hết giờ, đang chạy
    best: float  # giá đi thuận xa nhất, tính bằng R
    minutes: int


def simulate(side: str, entry: float, sl: float, m1: np.ndarray, m15: np.ndarray, h: HybridConfig) -> Optional[Sim]:
    """`m1`: nến 1 phút bắt đầu ngay sau lúc vào lệnh. `m15`: nến 15 phút để tính SL đuổi."""
    if not len(m1) or (entry - sl) * side_sign(side) <= 0:
        return None
    s, dist, fee = side_sign(side), abs(entry - sl), h.fee_rate
    if h.split_tp:
        tp, part = [entry + s * h.tp1_r * dist, entry + s * h.tp2_r * dist], 1 / 3
    else:
        tp, part = [entry + s * h.tp2_r * dist], 1.0
    stop, left, pnl, taken, best = sl, 1.0, -fee * entry, 0, 0.0
    why, end, last, t = "", m1[0, 0] + SIM_HOURS * 3_600_000, float(m1[0, 1]), m1[0, 0]
    for t, o, hi, lo, c in m1[:, :5]:
        if t >= end:
            why = "hết giờ"
            break
        if h.split_tp and taken == len(tp):  # hết TP: phần còn lại SL đuổi theo đáy/đỉnh các nến 15m đã đóng
            done = m15[m15[:, 0] + BAR_MS <= t][-h.trail_bars :]
            if len(done):
                x = done[:, 3].min() if s > 0 else done[:, 2].max()
                if s * (x - stop) > 0 and s * (o - x) > 0:
                    stop, why = x, "SL đuổi"
        if s * ((lo if s > 0 else hi) - stop) <= 0:
            last = o if s * (o - stop) < 0 else stop  # mở cửa đã nhảy qua SL thì khớp ở giá mở
            why = why or ("SL" if stop == sl else "SL sau 1R")
            break
        fav, last = (hi if s > 0 else lo), c
        best = max(best, s * (fav - entry) / dist)
        while taken < len(tp) and s * (fav - tp[taken]) >= 0:
            pnl += (s * (tp[taken] - entry) - fee * tp[taken]) * part
            left -= part
            taken += 1
        if left <= 1e-9:
            why = "TP"
            break
        if best >= h.tp1_r:  # như bot: sau TP1, hoặc khi giá chạm 1R nếu không có TP1
            target = entry - s * h.tp1_stop_r * dist
            if best >= h.breakeven_r:
                target = breakeven_price(entry, side, fee)
                why = why or "hòa vốn"
            if s * (target - stop) > 0:
                stop = target
    else:
        why = RUNNING if t + 2 * MIN_MS >= time.time() * 1000 else "hết giờ"
    pnl += left * (s * (last - entry) - fee * last)
    minutes = int((t - m1[0, 0]) // MIN_MS) + 1
    return Sim(pnl / loss_per_unit(entry, sl, fee), why, best, minutes)


def after(m1: np.ndarray, t_ms: int) -> np.ndarray:
    return m1[m1[:, 0] >= t_ms]


# ---------------------------------------------------------------- shadow: vào mọi cảnh báo theo luật
@dataclass(frozen=True)
class Shadow:
    group: str
    alert: dict
    side: str = ""
    entry: float = 0.0
    sl: float = 0.0
    sim: Optional[Sim] = None


def shadow_trades(alert: dict, m1: np.ndarray, m15: np.ndarray, h: HybridConfig) -> list[Shadow]:
    kind, ts = alert.get("kind"), int(alert["ts"])
    stops = {side.upper(): sl for side, sl in alert.get("stops") or []}
    if "lo" not in alert:  # cảnh báo ghi trước khi có dữ liệu cấu trúc
        return []
    out: list[Shadow] = []

    def add(group: str, side: str, entry: float, sl: float, start: int) -> None:
        out.append(Shadow(group, alert, side, entry, sl, simulate(side, entry, sl, after(m1, start), m15, h)))

    if kind == "sweep" and stops:
        side, sl = next(iter(stops.items()))
        first = after(m1, ts)
        if len(first):
            add("sweep", side, float(first[0, 1]), sl, int(first[0, 0]))
    elif kind == "balance":
        lo, hi = alert["lo"], alert["hi"]
        for bar in m15[(m15[:, 0] >= ts) & (m15[:, 0] < ts + BALANCE_WAIT_BARS * BAR_MS)]:
            side = "LONG" if bar[4] > hi else "SHORT" if bar[4] < lo else ""
            if side:
                first = after(m1, int(bar[0]) + BAR_MS)
                if len(first):
                    add("balance", side, float(first[0, 1]), stops[side], int(first[0, 0]))
                break
        else:
            out.append(Shadow("balance", alert))  # hộp không bị phá: không vào lệnh
    elif kind == "touch" and alert.get("dir") and alert.get("atr"):
        lo, hi, edge, way = alert["lo"], alert["hi"], alert["price"], alert["dir"]
        bar = next((b for b in m1[(m1[:, 0] >= ts) & (m1[:, 0] < ts + 2 * BAR_MS)] if b[3] <= hi and b[2] >= lo), None)
        before = m15[m15[:, 0] + BAR_MS <= ts]
        if bar is not None and len(before):
            for group, side in (("fade", "SHORT" if way > 0 else "LONG"), ("follow", "LONG" if way > 0 else "SHORT")):
                add(group, side, edge, auto_stop(side, edge, before, alert["atr"]), int(bar[0]) + MIN_MS)
    return out


# ---------------------------------------------------------------- lệnh thật
@dataclass
class Trade:
    row: dict
    sim: Optional[Sim] = None  # cùng điểm vào, nếu để bot quản lý từ đầu tới cuối
    chase: Optional[float] = None  # giá đã đi bao nhiêu ATR khỏi đáy/đỉnh 1 giờ trước khi vào
    alert_age: Optional[float] = None  # phút, từ cảnh báo gần nhất cùng mã
    flipped: bool = False  # đảo chiều ngay sau lệnh trước cùng mã

    @property
    def opened_ms(self) -> int:
        return int(self.row["opened_ts"] * 1000)

    @property
    def hold(self) -> Optional[float]:
        closed = self.row.get("closed_ts") or _parse_ts(self.row.get("closed_at"))
        return (closed - self.row["opened_ts"]) / 60 if closed else None


def _parse_ts(text: Optional[str]) -> Optional[float]:
    return datetime.fromisoformat(text).timestamp() if text else None


def trade_sl(row: dict, fee: float) -> float:
    """SL ban đầu. Dòng cũ chưa ghi SL thì suy ra từ rủi ro: risk = qty × (|entry - sl| + phí × (entry + sl))."""
    if row.get("sl"):
        return float(row["sl"])
    e, per = row["entry"], row["risk_usdt"] / row["qty"]
    return (e * (1 + fee) - per) / (1 - fee) if row["side"] == "LONG" else (per + e * (1 - fee)) / (1 + fee)


def review_trades(rows: list[dict], alerts: list[dict], market: Market, h: HybridConfig) -> list[Trade]:
    trades = [Trade(r) for r in sorted(rows, key=lambda r: r["opened_ts"])]
    for i, t in enumerate(trades):
        r, base = t.row, t.row["symbol"]
        seen = [a for a in alerts if a["symbol"] == base and a.get("kind") != "push" and 0 <= t.opened_ms - a["ts"] <= LINK_MINUTES * MIN_MS]
        if seen:
            t.alert_age = (t.opened_ms - max(a["ts"] for a in seen)) / MIN_MS
        prev = [p for p in trades[:i] if p.row["symbol"] == base and p.row["side"] != r["side"]]
        closed = [(p.row.get("closed_ts") or _parse_ts(p.row.get("closed_at")) or 0) for p in prev]
        t.flipped = any(0 <= r["opened_ts"] - c <= FLIP_MINUTES * 60 for c in closed)
        try:
            m1, m15 = market.get(base)
        except Exception:
            continue
        before = m15[m15[:, 0] + BAR_MS <= t.opened_ms]
        try:
            unit = _us_morning_range(before)  # cùng đơn vị ATR với cảnh báo và SL tự tính
        except Exception:
            unit = 0.0  # chưa đủ phiên Mỹ trong dữ liệu
        if unit > 0:
            s, recent = side_sign(r["side"]), before[-CHASE_BARS:]
            swing = recent[:, 3].min() if s > 0 else recent[:, 2].max()
            t.chase = s * (r["entry"] - swing) / unit
        start = (t.opened_ms // MIN_MS + 1) * MIN_MS
        t.sim = simulate(r["side"], r["entry"], trade_sl(r, h.fee_rate), after(m1, start), m15, h)
    return trades


# ---------------------------------------------------------------- báo cáo
def _when(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, VN).strftime("%d/%m %H:%M")


def _num(x: float) -> str:
    return f"{x:,.2f}" if abs(x) >= 100 else f"{x:.4g}"


def _stat(rs: list[float]) -> str:
    if not rs:
        return "chưa có"
    return f"{len(rs)} lệnh, thắng {sum(r > 0 for r in rs)}, TB <b>{np.mean(rs):+.2f}R</b>, tổng {sum(rs):+.2f}R"


def _streak(rs: list[float]) -> int:
    best = run = 0
    for r in rs:
        run = run + 1 if r < 0 else 0
        best = max(best, run)
    return best


def trade_line(t: Trade) -> str:
    r = t.row
    flags = []
    if t.chase is not None:
        flags.append(f"{'🏃 đuổi giá, ' if t.chase >= CHASE_ATR else ''}đã chạy {t.chase:.1f} ATR trong 1 giờ trước khi vào")
    if t.alert_age is not None and t.alert_age > STALE_MINUTES:
        flags.append(f"⏰ cảnh báo đã {t.alert_age:.0f}'")
    if t.flipped:
        flags.append("🔁 đảo chiều")
    sim = f" | bot giữ: {t.sim.r:+.2f}R ({t.sim.why})" if t.sim else ""
    hold = f", giữ {t.hold:.0f}'" if t.hold is not None else ""
    line = f"{_when(t.opened_ms)} {r['symbol']} {r['side']} @{_num(r['entry'])}: <b>{r['r']:+.2f}R</b> ({r['net_usdt']:+.2f}{hold}){sim}"
    return line + ("\n   " + " ".join(flags) if flags else "")


def behaviour(trades: list[Trade]) -> list[str]:
    def share(flag: Callable[[Trade], bool], what: str) -> str:
        hit = [t.row["r"] for t in trades if flag(t)]
        rest = [t.row["r"] for t in trades if not flag(t)]
        avg = f": TB {np.mean(hit):+.2f}R so với {np.mean(rest):+.2f}R các lệnh còn lại" if hit and rest else ""
        return f"• {what}: {len(hit)}/{len(trades)}{avg}"

    lines = [
        share(lambda t: t.chase is not None and t.chase >= CHASE_ATR, f"Đuổi giá (vào khi giá đã chạy ≥{CHASE_ATR:g} ATR trong 1 giờ)"),
        share(lambda t: t.alert_age is not None and t.alert_age > STALE_MINUTES, f"Vào theo cảnh báo cũ hơn {STALE_MINUTES}'"),
        share(lambda t: t.flipped, f"Đảo chiều trong {FLIP_MINUTES}' sau lệnh trước cùng mã"),
    ]
    wins = [t.hold for t in trades if t.row["r"] > 0 and t.hold is not None]
    losses = [t.hold for t in trades if t.row["r"] < 0 and t.hold is not None]
    if wins and losses:
        ratio = np.mean(losses) / max(np.mean(wins), 1)
        warn = " ⚠️ giữ lệnh lỗ lâu hơn lệnh lời" if ratio >= DISPOSITION_RATIO else ""
        lines.append(f"• Thời gian giữ: lệnh lỗ {np.mean(losses):.0f}', lệnh lời {np.mean(wins):.0f}' (x{ratio:.1f}){warn}")
    days: dict[str, list[float]] = {}
    for t in trades:
        days.setdefault(_when(t.opened_ms)[:5], []).append(t.row["r"])
    busy = [sum(v) for v in days.values() if len(v) >= BUSY_DAY]
    quiet = [sum(v) for v in days.values() if len(v) < BUSY_DAY]
    if busy and quiet:
        lines.append(f"• Ngày ≥{BUSY_DAY} lệnh: TB {np.mean(busy):+.2f}R/ngày, ngày ít lệnh hơn: {np.mean(quiet):+.2f}R/ngày")
    return lines


def build_report(log_dir: Path, h: HybridConfig, days: int, now: datetime, fetch: Callable[..., np.ndarray] = fetch_range) -> list[str]:
    end = int(now.timestamp() * 1000)
    start = end - days * DAY_MS
    rows = [r for r in read_rows(log_dir / TRADES_FILE) if r["opened_ts"] * 1000 >= start]
    alerts = [a for a in read_rows(log_dir / ALERTS_FILE) if start <= a["ts"] <= end]
    market = Market(start, end, fetch)
    missing: set[str] = set()
    trades = review_trades(rows, alerts, market, h)
    shadows: list[Shadow] = []
    for a in alerts:
        try:
            m1, m15 = market.get(a["symbol"])
        except Exception:
            missing.add(a["symbol"])
            continue
        shadows += shadow_trades(a, m1, m15, h)

    head = f"📒 <b>Nhật ký {days} ngày</b> ({_when(start)[:5]} - {_when(end)[:5]})"
    parts, out = [], [head, ""]
    if trades:
        rs = [t.row["r"] for t in trades]
        costs = [t.row for t in trades if "fees" in t.row]
        cost = f", gồm phí {sum(x['fees'] for x in costs):+,.2f} và funding {sum(x['funding'] for x in costs):+,.2f}" if costs else ""
        if costs and len(costs) < len(trades):
            cost += f" ({len(trades) - len(costs)} lệnh cũ chưa ghi phí)"
        out += [
            f"<b>1. Lệnh thật</b>: {_stat(rs)}",
            f"{sum(t.row['net_usdt'] for t in trades):+,.2f} USDT{cost}. Chuỗi thua dài nhất: {_streak(rs)}",
        ]
        by_symbol: dict[str, list[float]] = {}
        for t in trades:
            by_symbol.setdefault(t.row["symbol"], []).append(t.row["r"])
        out.append("Theo mã: " + ", ".join(f"{k} {sum(v):+.2f}R ({len(v)})" for k, v in sorted(by_symbol.items())))
        parts.append("\n".join(out))
        out = ["<b>2. Từng lệnh</b>"]
        for line in map(trade_line, trades):
            if sum(len(x) + 1 for x in out) + len(line) > MAX_PART:
                parts.append("\n".join(out))
                out = []
            out.append(line)
        parts.append("\n".join(out))
        out = ["<b>3. Thói quen</b>"] + behaviour(trades)
        sims = [t for t in trades if t.sim]
        if sims:
            real, kept = sum(t.row["r"] for t in sims), sum(t.sim.r for t in sims)
            out += ["", "<b>4. Quản lý lệnh</b>",
                    f"Cùng điểm vào, để bot giữ tới cuối: {kept:+.2f}R, thực tế {real:+.2f}R (chênh {real - kept:+.2f}R do đóng tay, dời SL/TP).",
                    "Thực tế cao hơn: bạn thoát tốt hơn luật. Thấp hơn: can thiệp đang làm mất R."]  # fmt: skip
    else:
        out.append("Chưa có lệnh nào đóng trong khoảng này.")
    parts.append("\n".join(out))

    out = ["<b>5. Shadow: vào MỌI cảnh báo theo luật</b>", "Cùng cách quản lý lệnh của bot, chưa tính funding."]
    for group, name in SHADOW_GROUPS:
        items = [x for x in shadows if x.group == group]
        done = [x.sim.r for x in items if x.sim and x.sim.why != RUNNING]
        running = sum(1 for x in items if x.sim and x.sim.why == RUNNING)
        skipped = sum(1 for x in items if not x.sim)
        note = f", {skipped} lần hộp không bị phá" if group == "balance" and skipped else ""
        note += f", {running} lệnh chưa xong chưa tính" if running else ""
        note = f" ({note[2:]})" if note else ""
        out.append(f"• {name}: {_stat(done)}{note}")
    mine = [t.sim.r for t in trades if t.sim]
    if mine:
        out.append(f"• Điểm vào của bạn, cùng luật thoát: {_stat(mine)}")
    old = sum(1 for a in alerts if "lo" not in a and a.get("kind") != "push")
    if old:
        out.append(f"<i>{old} cảnh báo ghi trước khi có dữ liệu giá nên chưa chấm được.</i>")
    if missing:
        out.append(f"<i>Chưa tải được nến: {', '.join(sorted(missing))}.</i>")
    if len(trades) < MIN_SAMPLE:
        out += ["", f"⚠️ Mới có {len(trades)} lệnh thật. Dưới {MIN_SAMPLE} lệnh, các con số chỉ là dấu hiệu, chưa đủ để kết luận hay chỉnh luật."]
    parts.append("\n".join(out))
    return parts


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    h = HybridConfig.from_env(require_credentials=False)
    for part in build_report(h.base.state_file.parent, h, days, datetime.now(timezone.utc)):
        print(html.unescape(re.sub(r"<[^>]+>", "", part)) + "\n")


if __name__ == "__main__":
    main()
