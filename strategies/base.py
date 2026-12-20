"""Phần dùng chung cho mọi chiến lược: cấu trúc tín hiệu và hàm lọc nến đã đóng."""
from dataclasses import dataclass

import pandas as pd


@dataclass
class AssetSignalPlan:
    symbol: str
    asset_group: str
    action: str  # "LONG", "SHORT" hoặc "HOLD"
    score: float  # chỉ để xếp thứ tự khi có nhiều tín hiệu cùng lúc
    reason: str
    market_regime: str
    entry_price: float
    sl_price: float
    sl_pct_actual: float
    metrics: dict
    strategy: str
    exit_mode: str  # "trail" = SL bám giá, "signal" = chiến lược tự báo lúc đóng. Cả hai đều không có TP
    signal_bar_ts: int = 0
    tp1_price: float = 0.0
    tp2_price: float = 0.0


def timeframe_to_ms(tf: str) -> int:
    tf = tf.strip().lower()
    unit = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}.get(tf[-1:])
    if unit is None:
        raise ValueError(f"Timeframe không hỗ trợ: {tf}")
    return int(tf[:-1]) * unit


def keep_closed_bars(df: pd.DataFrame, timeframe: str, now_ms: int) -> pd.DataFrame:
    """Chỉ giữ nến đã đóng thật (không giả định nến cuối cùng luôn là nến đang chạy)."""
    return df[df["timestamp"] + timeframe_to_ms(timeframe) <= now_ms].reset_index(drop=True)
