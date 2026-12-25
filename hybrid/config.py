import os
from dataclasses import dataclass, replace

from config import BASE_DIR, MultiBotV3Config, _get_symbols

# Nhật ký, nằm cạnh file trạng thái. Bot chỉ ghi thêm dòng; `hybrid.journal` đọc để chấm điểm.
TRADES_FILE = "hybrid_trades.jsonl"
ALERTS_FILE = "hybrid_alerts.jsonl"


@dataclass(frozen=True)
class HybridConfig:
    base: MultiBotV3Config  # khóa API, demo, đòn bẩy, danh sách mã, file trạng thái
    telegram_token: str = ""
    telegram_user_id: int = 0
    risk_pct: float = 0.015  # vốn mất nếu chạm SL, đã gồm phí. Vào cả vốn với SL cách 1.5% thì đúng bằng mức này
    max_risk_pct: float = 0.015  # quá mức này: từ chối lệnh Telegram, báo đỏ với lệnh tay
    daily_loss_pct: float = 0.03
    max_positions: int = 3
    fee_rate: float = 0.0005  # phí taker mỗi chiều
    fallback_sl_atr: float = 1.5  # SL dự phòng cho lệnh tay chưa có SL, tính theo ATR 15m
    trail_bars: int = 10  # SL đuổi theo đáy/đỉnh N nến 15m đã đóng
    split_tp: bool = False  # False: một TP cho cả lệnh ở tp2_r. True: 1/3 ở tp1_r, 1/3 ở tp2_r, phần còn lại SL đuổi
    tp1_r: float = 1.0  # một TP: giá tới đây thì SL còn tp1_stop_r. Chia ba: TP1
    tp2_r: float = 2.0
    tp1_stop_r: float = 0.5  # khớp TP1 thì SL dời lên còn 0.5R rủi ro, chưa về hòa vốn ngay (dễ bị nhiễu quét)
    breakeven_r: float = 1.5  # giá đi được 1.5R mới dời SL về hòa vốn
    confirm_seconds: int = 60
    cycle_seconds: float = 3.0

    @classmethod
    def from_env(cls, require_credentials: bool = True) -> "HybridConfig":
        def num(key: str, default: float) -> float:
            return float(os.getenv(key, "").strip() or default)

        base = replace(
            MultiBotV3Config.from_env(require_credentials),
            watchlist=_get_symbols("HYBRID_SYMBOLS", "BTC,ETH,XAU,SPY,QQQ,NVDA,MU,ANT"),
            margin_mode="isolated",
            state_file=BASE_DIR / "hybrid_state.json",
        )
        cfg = cls(
            base=base,
            telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_user_id=int(num("TELEGRAM_USER_ID", 0)),
            risk_pct=num("HYBRID_RISK_PCT", cls.risk_pct),
            max_risk_pct=num("HYBRID_MAX_RISK_PCT", cls.max_risk_pct),
            daily_loss_pct=num("HYBRID_DAILY_LOSS_PCT", 0.03),
            max_positions=int(num("HYBRID_MAX_POSITIONS", 3)),
            split_tp=os.getenv("HYBRID_SPLIT_TP", "").strip().lower() in ("1", "true", "yes"),
        )
        if not 0 < cfg.risk_pct <= cfg.max_risk_pct <= 0.05:
            raise ValueError("Cần 0 < HYBRID_RISK_PCT <= HYBRID_MAX_RISK_PCT <= 0.05 (số thập phân, 0.005 = 0.5%)")
        if not 0 < cfg.daily_loss_pct < 1:
            raise ValueError("HYBRID_DAILY_LOSS_PCT phải là số thập phân, vd 0.03 = 3%")
        return cfg
