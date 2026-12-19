"""
CryptoTrend: theo xu hướng BTC/ETH trên nến 4H, cả LONG lẫn SHORT.

- Vào : nến đóng vượt đỉnh/đáy 20 nến trước + khối lượng > trung bình 20 nến + ADX(14) > 20.
- SL  : 2 x ATR(14).
- Ra  : KHÔNG có TP. SL bám theo đáy/đỉnh 10 nến gần nhất, chỉ dời theo chiều có lợi.

`decide()` và `trailing_stop()` dùng chung cho bot thật và backtest. Các con số được chọn TRƯỚC khi kiểm thử;
đừng dò lại ngưỡng trên cùng dữ liệu vì sẽ chỉ khớp với quá khứ.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from config import MultiBotV3Config, classify_asset_category
from indicators import compute_adx, compute_atr
from strategies import CRYPTO_TREND
from strategy import AssetSignalPlan, _timeframe_to_minutes, keep_closed_bars

TIMEFRAME = "4h"
TF_MS = 4 * 3_600_000
ENTRY_BARS = 20
EXIT_BARS = 10
VOLUME_BARS = 20
MIN_ADX = 20.0
SL_ATR = 2.0
MIN_BARS = 150  # ATR/ADX cần đủ nến để hội tụ
FETCH_BARS = 400


class TrendArrays:
    """Chỉ báo của một mã. CHỈ nạp nến ĐÃ ĐÓNG; mọi giá trị tại `i` chỉ dùng nến <= i."""

    def __init__(self, closed: pd.DataFrame):
        d = closed
        self.ts = d["timestamp"].to_numpy(dtype=np.int64)
        self.close = d["close"].to_numpy(dtype=float)
        self.entry_high = d["high"].rolling(ENTRY_BARS).max().shift(1).to_numpy(dtype=float)
        self.entry_low = d["low"].rolling(ENTRY_BARS).min().shift(1).to_numpy(dtype=float)
        self.exit_low = d["low"].rolling(EXIT_BARS).min().to_numpy(dtype=float)
        self.exit_high = d["high"].rolling(EXIT_BARS).max().to_numpy(dtype=float)
        self.vol_ratio = (d["volume"] / d["volume"].rolling(VOLUME_BARS).mean()).to_numpy(dtype=float)
        self.atr = compute_atr(d).to_numpy(dtype=float)
        self.adx = compute_adx(d)[0].to_numpy(dtype=float)


@dataclass
class TrendDecision:
    action: str
    reason: str


def decide(a: TrendArrays, i: int) -> TrendDecision:
    if i < MIN_BARS:
        return TrendDecision("HOLD", "Chưa đủ lịch sử nến")
    c = a.close[i]
    if c > a.entry_high[i]:
        side, label = "LONG", f"vượt đỉnh {ENTRY_BARS} nến {a.entry_high[i]:.2f}"
    elif c < a.entry_low[i]:
        side, label = "SHORT", f"thủng đáy {ENTRY_BARS} nến {a.entry_low[i]:.2f}"
    else:
        return TrendDecision("HOLD", "Giá còn trong biên 20 nến")
    stats = f"ADX={a.adx[i]:.1f}, KL={a.vol_ratio[i]:.2f}x"
    # `not (>)` để NaN cũng bị loại
    if not a.vol_ratio[i] > 1.0:
        return TrendDecision("HOLD", f"{label} nhưng khối lượng yếu ({stats})")
    if not a.adx[i] > MIN_ADX:
        return TrendDecision("HOLD", f"{label} nhưng xu hướng yếu ({stats})")
    return TrendDecision(side, f"Nến 4H {label} ({stats})")


def initial_stop(side: str, entry: float, atr: float) -> float:
    return entry - SL_ATR * atr if side == "LONG" else entry + SL_ATR * atr


def stop_is_safe(entry: float, stop: float, leverage: int) -> bool:
    """SL phải nằm cách xa giá thanh lý (ký quỹ isolated cháy ở khoảng 1/đòn bẩy)."""
    return 0 < abs(entry - stop) / entry <= 0.8 / max(leverage, 1) and stop > 0


def trailing_stop(a: TrendArrays, side: str, current_stop: float, signal_bar_ts: int) -> float:
    """
    SL mới theo MỌI nến đã đóng sau nến tín hiệu, nên bot tắt vài nến rồi bật lại vẫn ra đúng mức.
    Không bao giờ nới SL.
    """
    held = a.ts > signal_bar_ts
    if side == "LONG":
        levels = a.exit_low[held]
        levels = levels[~np.isnan(levels)]
        return max(current_stop, float(levels.max())) if len(levels) else current_stop
    levels = a.exit_high[held]
    levels = levels[~np.isnan(levels)]
    return min(current_stop, float(levels.min())) if len(levels) else current_stop


def evaluate_live(
    symbol: str, df_raw: pd.DataFrame, live_price: float, cfg: MultiBotV3Config, now_ms: Optional[int] = None
) -> AssetSignalPlan:
    now_ms = int(now_ms if now_ms is not None else pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    df = keep_closed_bars(df_raw, TIMEFRAME, now_ms)
    if len(df) <= MIN_BARS:
        raise ValueError(f"Chưa đủ lịch sử nến ({len(df)} nến {TIMEFRAME})")
    a = TrendArrays(df)
    i = len(df) - 1
    price = live_price if live_price > 0 else float(a.close[i])
    d = decide(a, i)
    signal = d.action
    stop = initial_stop(signal, price, a.atr[i]) if signal != "HOLD" else 0.0

    age_min = (now_ms - int(a.ts[i])) / 60_000.0 - _timeframe_to_minutes(TIMEFRAME)
    if signal != "HOLD" and age_min > cfg.max_signal_age_minutes:
        d = TrendDecision("HOLD", f"[TÍN HIỆU CŨ] {signal} đã {age_min:.0f} phút -> chờ nến 4H mới")
    elif signal != "HOLD" and not stop_is_safe(price, stop, cfg.leverage):
        d = TrendDecision("HOLD", "Biến động quá lớn: SL nằm gần giá thanh lý")

    return AssetSignalPlan(
        symbol=symbol,
        asset_group=classify_asset_category(symbol, "COIN"),
        action=d.action,
        score=100.0 if d.action != "HOLD" else 0.0,
        reason=d.reason,
        htf_bias="NEUTRAL",
        market_regime="TRENDING" if a.adx[i] > MIN_ADX else "SIDEWAYS",
        vol_scale_factor=1.0,
        vp_zone="",
        entry_price=price,
        sl_price=stop,
        tp1_price=0.0,
        tp2_price=0.0,
        sl_pct_actual=abs(price - stop) / price if stop else 0.0,
        tp1_pct_actual=0.0,
        tp2_pct_actual=0.0,
        metrics={
            "live_price": round(price, 2),
            "atr": float(a.atr[i]),
            "adx": float(a.adx[i]),
            "vol_ratio": float(a.vol_ratio[i]),
            "entry_high": float(a.entry_high[i]),
            "entry_low": float(a.entry_low[i]),
        },
        strategy=CRYPTO_TREND,
        exit_mode="trail",
        signal_bar_ts=int(a.ts[i]),
    )
