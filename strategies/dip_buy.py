"""
DipBuy: mua cổ phiếu/ETF Mỹ khi giảm mạnh trong xu hướng tăng. Chỉ LONG, khung ngày.

- Vào : phiên vừa xong có IBS < 0.25, RSI(5) < 25 và đóng cửa trên SMA(200). Mua trong phiên kế tiếp.
- SL  : 2 x ATR(14) ngày, đặt sẵn trên sàn. SL xa hơn `MAX_STOP_PCT` thì bỏ qua tín hiệu.
- Ra  : phiên đóng cửa trên đỉnh phiên trước, hoặc IBS > 0.8, hoặc đã giữ 7 phiên. Đóng đầu phiên kế tiếp. Không TP.

IBS = (đóng - đáy) / (đỉnh - đáy): gần 0 là đóng cửa sát đáy. Chỉ dùng nến phiên chính Mỹ (`daily_bars.py`).
Đừng dò lại ngưỡng trên cùng dữ liệu vì sẽ chỉ khớp với quá khứ.
"""
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd

from config import MultiBotV3Config
from indicators import compute_atr, compute_rsi
from market_calendar import NEW_YORK, US_OPEN, to_new_york
from strategies import DIP_BUY
from strategy import AssetSignalPlan

SMA_BARS = 200
MAX_IBS = 0.25
RSI_BARS = 5
MAX_RSI = 25.0
EXIT_IBS = 0.8
MAX_HOLD_SESSIONS = 7
SL_ATR = 2.0
MAX_STOP_PCT = 0.10
MIN_BARS = 250
ENTRY_WINDOW_MINUTES = 30  # chỉ vào trong 30 phút đầu tiên được phép, không đuổi theo giá
MAX_PRICE_GAP = 0.015  # giá Binance lệch giá cổ phiếu thật quá mức này thì không vào


def add_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    d = bars.copy()
    span = d["high"] - d["low"]
    d["ibs"] = ((d["close"] - d["low"]) / span.where(span > 0)).fillna(0.5)
    d["rsi"] = compute_rsi(d["close"], RSI_BARS)
    d["sma"] = d["close"].rolling(SMA_BARS).mean()
    d["atr"] = compute_atr(d)
    d["entry"] = (d["close"] > d["sma"]) & (d["ibs"] < MAX_IBS) & (d["rsi"] < MAX_RSI)
    d["exit"] = (d["close"] > d["high"].shift()) | (d["ibs"] > EXIT_IBS)
    return d


def exit_reason(bars: pd.DataFrame, entry_date: date) -> str:
    """Lý do phải đóng vị thế, xét MỌI phiên đã xong từ ngày vào, nên bot tắt vài ngày rồi bật lại vẫn đúng."""
    held = add_indicators(bars)
    held = held[held["date"] >= entry_date]
    if held["exit"].any():
        r = held[held["exit"]].iloc[0]
        return f"giá đã hồi phục (phiên {r['date']}, IBS={r['ibs']:.2f})"
    if len(held) >= MAX_HOLD_SESSIONS:
        return f"đã giữ {len(held)} phiên"
    return ""


def bar_ts(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def entry_window_open(cfg: MultiBotV3Config, now_ms: int) -> bool:
    ny = to_new_york(now_ms)
    skip = cfg.session_skip_open_minutes if cfg.enable_session_filter else 0
    since_open = (ny - datetime.combine(ny.date(), US_OPEN, tzinfo=NEW_YORK)).total_seconds() / 60
    return skip <= since_open < skip + ENTRY_WINDOW_MINUTES


def evaluate_live(
    symbol: str, bars: pd.DataFrame, live_price: float, cfg: MultiBotV3Config, now_ms: Optional[int] = None
) -> AssetSignalPlan:
    now_ms = int(now_ms if now_ms is not None else pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    if len(bars) < MIN_BARS:
        raise ValueError(f"Chưa đủ lịch sử nến ngày ({len(bars)})")
    last = add_indicators(bars).iloc[-1]
    price = live_price if live_price > 0 else float(last["close"])
    distance = SL_ATR * float(last["atr"])
    sl_pct = distance / price
    stats = f"IBS={last['ibs']:.2f}, RSI5={last['rsi']:.0f}"
    action = "HOLD"
    if not last["close"] > last["sma"]:
        reason = f"Dưới SMA200 ({stats})"
    elif not last["entry"]:
        reason = f"Chưa giảm đủ sâu ({stats})"
    elif not sl_pct <= MAX_STOP_PCT:
        reason = f"Có tín hiệu nhưng SL quá xa: {sl_pct*100:.1f}% > {MAX_STOP_PCT*100:.0f}%"
    elif live_price <= 0:
        reason = "Có tín hiệu nhưng chưa đọc được giá Binance"
    elif not entry_window_open(cfg, now_ms):
        reason = f"Có tín hiệu ({stats}), chỉ vào lệnh đầu phiên Mỹ"
    else:
        action, reason = "LONG", f"Giảm mạnh trong xu hướng tăng ({stats}), SL cách {sl_pct*100:.1f}%"

    return AssetSignalPlan(
        symbol=symbol,
        asset_group="TRADFI",
        action=action,
        score=round(90.0 + 10.0 * (MAX_IBS - float(last["ibs"])), 2) if action == "LONG" else 0.0,
        reason=reason,
        htf_bias="NEUTRAL",
        market_regime="D1",
        vol_scale_factor=1.0,
        vp_zone="",
        entry_price=price,
        sl_price=price - distance,
        tp1_price=0.0,
        tp2_price=0.0,
        sl_pct_actual=sl_pct,
        tp1_pct_actual=0.0,
        tp2_pct_actual=0.0,
        metrics={
            "live_price": round(price, 2),
            "sma": float(last["sma"]),
            "ibs": float(last["ibs"]),
            "rsi": float(last["rsi"]),
            "bar_date": str(last["date"]),
        },
        strategy=DIP_BUY,
        exit_mode="signal",
        signal_bar_ts=bar_ts(last["date"]),
    )
