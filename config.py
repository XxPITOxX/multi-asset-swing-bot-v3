import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def classify_asset_group(symbol: str, underlying_type: str = "") -> tuple[str, float]:
    base = symbol.split("/")[0].upper()
    utype = (underlying_type or "").upper()

    if base in ("BTC", "ETH"):
        return "CRYPTO_CORE", 10.0
    if base in ("XAU", "XAG", "XPT", "XPD") or utype == "COMMODITY":
        return "COMMODITY", 9.0
    if base in ("SOL", "BNB", "XRP"):
        return "CRYPTO_TOP", 8.5
    if utype in ("EQUITY", "HK_EQUITY", "INDEX") or base in (
        "NVDA",
        "SPY",
        "QQQ",
        "TSLA",
        "GOOGL",
        "AMZN",
        "META",
        "MU",
        "MSFT",
        "AAPL",
        "COIN",
        "MSTR",
        "PLTR",
        "SOXL",
        "ANT",
        "SNDK",
        "SPCX",
        "SKHYNIX",
        "SAMSUNG",
    ):
        return "TRADFI", 8.0
    return "OTHER", 5.0


@dataclass
class MultiBotV3Config:
    api_key: str
    api_secret: str
    demo_mode: bool

    watchlist: list[str]
    timeframe: str
    htf_timeframe: str

    # Portfolio 2+1 Dynamic Slot & Futures-Only Auto Capital Management
    base_concurrent_positions: int
    max_concurrent_positions: int
    third_slot_min_score: float
    leverage: int
    margin_mode: str
    portfolio_reserve_ratio: float
    futures_budget_cap_usdt: float
    min_signal_score: float

    # [V3 Upgrade 1] Consistent Patrick Nill Risk Sizing & EWMA/GARCH Volatility Scaling
    enable_risk_based_sizing: bool
    risk_per_trade_pct: float
    enable_vol_scaling: bool
    ewma_lambda: float
    vol_scale_start_ratio: float
    vol_scale_min_factor: float

    # [V3 Upgrade 2] Market Regime & 1H Macro Alignment Filter
    enable_regime_filter: bool
    require_htf_macro_alignment: bool
    regime_min_adx_trend: float
    regime_min_adx_transition: float
    regime_max_chop_trend: float
    regime_max_chop_sideways: float
    regime_max_chop_ltf: float

    # [V3 Upgrade 3] Rolling Volume Profile (POC/VAH/VAL) & Patrick Nill Anti-Impulse
    enable_volume_profile: bool
    vp_lookback_bars: int
    vp_num_bins: int
    vp_value_area_pct: float
    vp_min_room_to_boundary_r: float
    max_impulse_ext_atr: float
    max_3bar_impulse_atr: float

    # [V3 Upgrade 4] Streak Cooldown ("Nghỉ lấy nhịp") & Post-SL Symbol Cooldown
    enable_streak_guard: bool
    streak_loss_trigger: int
    streak_cooldown_minutes: int
    streak_recovery_size_factor: float
    symbol_sl_cooldown_minutes: int

    # SL / Partial TP
    tp1_close_ratio: float
    sl_pct: float
    tp1_pct: float
    tp2_pct: float
    use_atr_dynamic_sl_tp: bool

    # Gate 5: Volatility Circuit Breaker
    enable_circuit_breaker: bool
    cb_max_atr_spike_ratio: float
    cb_max_candle_range_pct: float
    cb_max_1h_swing_pct: float
    cb_max_atr_pct: float

    poll_interval_seconds: int
    state_file: Path

    @classmethod
    def from_env(cls) -> "MultiBotV3Config":
        api_key = os.getenv("BINANCE_API_KEY", "").strip()
        api_secret = os.getenv("BINANCE_API_SECRET", "").strip()
        if not api_key or not api_secret:
            raise ValueError("Thiếu BINANCE_API_KEY hoặc BINANCE_API_SECRET trong file .env!")

        raw_watchlist = os.getenv(
            "WATCHLIST",
            "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,XAU/USDT:USDT,NVDA/USDT:USDT,SPY/USDT:USDT,QQQ/USDT:USDT,TSLA/USDT:USDT,MU/USDT:USDT",
        )
        watchlist = [s.strip() for s in raw_watchlist.split(",") if s.strip()]
        if not watchlist:
            raise ValueError("WATCHLIST không được để trống!")

        max_pos = max(1, int(os.getenv("MAX_CONCURRENT_POSITIONS", "3")))
        base_pos = min(max_pos, max(1, int(os.getenv("BASE_CONCURRENT_POSITIONS", "2"))))

        return cls(
            api_key=api_key,
            api_secret=api_secret,
            demo_mode=_get_bool("DEMO_MODE", True),
            watchlist=watchlist,
            timeframe=os.getenv("TIMEFRAME", "15m").strip(),
            htf_timeframe=os.getenv("HTF_TIMEFRAME", "1h").strip(),
            base_concurrent_positions=base_pos,
            max_concurrent_positions=max_pos,
            third_slot_min_score=float(os.getenv("THIRD_SLOT_MIN_SCORE", "84.0")),
            leverage=int(os.getenv("LEVERAGE", "5")),
            margin_mode=os.getenv("MARGIN_MODE", "isolated").strip().lower(),
            portfolio_reserve_ratio=float(os.getenv("PORTFOLIO_RESERVE_RATIO", "0.20")),
            futures_budget_cap_usdt=float(os.getenv("FUTURES_BUDGET_CAP_USDT", "0.0")),
            min_signal_score=float(os.getenv("MIN_SIGNAL_SCORE", "70.0")),
            enable_risk_based_sizing=_get_bool("ENABLE_RISK_BASED_SIZING", True),
            risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.008")),
            enable_vol_scaling=_get_bool("ENABLE_VOL_SCALING", True),
            ewma_lambda=float(os.getenv("EWMA_LAMBDA", "0.94")),
            vol_scale_start_ratio=float(os.getenv("VOL_SCALE_START_RATIO", "1.25")),
            vol_scale_min_factor=float(os.getenv("VOL_SCALE_MIN_FACTOR", "0.35")),
            enable_regime_filter=_get_bool("ENABLE_REGIME_FILTER", True),
            require_htf_macro_alignment=_get_bool("REQUIRE_HTF_MACRO_ALIGNMENT", True),
            regime_min_adx_trend=float(os.getenv("REGIME_MIN_ADX_TREND", "22.0")),
            regime_min_adx_transition=float(os.getenv("REGIME_MIN_ADX_TRANSITION", "17.5")),
            regime_max_chop_trend=float(os.getenv("REGIME_MAX_CHOP_TREND", "58.5")),
            regime_max_chop_sideways=float(os.getenv("REGIME_MAX_CHOP_SIDEWAYS", "60.5")),
            regime_max_chop_ltf=float(os.getenv("REGIME_MAX_CHOP_LTF", "61.5")),
            enable_volume_profile=_get_bool("ENABLE_VOLUME_PROFILE", True),
            vp_lookback_bars=max(60, int(os.getenv("VP_LOOKBACK_BARS", "480"))),
            vp_num_bins=max(16, int(os.getenv("VP_NUM_BINS", "48"))),
            vp_value_area_pct=min(0.90, max(0.50, float(os.getenv("VP_VALUE_AREA_PCT", "0.70")))),
            vp_min_room_to_boundary_r=float(os.getenv("VP_MIN_ROOM_TO_BOUNDARY_R", "0.85")),
            max_impulse_ext_atr=float(os.getenv("MAX_IMPULSE_EXT_ATR", "1.65")),
            max_3bar_impulse_atr=float(os.getenv("MAX_3BAR_IMPULSE_ATR", "2.60")),
            enable_streak_guard=_get_bool("ENABLE_STREAK_GUARD", True),
            streak_loss_trigger=max(1, int(os.getenv("STREAK_LOSS_TRIGGER", "2"))),
            streak_cooldown_minutes=max(15, int(os.getenv("STREAK_COOLDOWN_MINUTES", "180"))),
            streak_recovery_size_factor=min(
                1.0, max(0.20, float(os.getenv("STREAK_RECOVERY_SIZE_FACTOR", "1.00")))
            ),
            symbol_sl_cooldown_minutes=max(0, int(os.getenv("SYMBOL_SL_COOLDOWN_MINUTES", "240"))),
            tp1_close_ratio=float(os.getenv("TP1_CLOSE_RATIO", "0.50")),
            sl_pct=float(os.getenv("SL_PCT", "0.030")),
            tp1_pct=float(os.getenv("TP1_PCT", "0.020")),
            tp2_pct=float(os.getenv("TP2_PCT", "0.045")),
            use_atr_dynamic_sl_tp=_get_bool("USE_ATR_DYNAMIC_SL_TP", True),
            enable_circuit_breaker=_get_bool("ENABLE_CIRCUIT_BREAKER", True),
            cb_max_atr_spike_ratio=float(os.getenv("CB_MAX_ATR_SPIKE_RATIO", "2.2")),
            cb_max_candle_range_pct=float(os.getenv("CB_MAX_CANDLE_RANGE_PCT", "0.028")),
            cb_max_1h_swing_pct=float(os.getenv("CB_MAX_1H_SWING_PCT", "0.048")),
            cb_max_atr_pct=float(os.getenv("CB_MAX_ATR_PCT", "0.015")),
            poll_interval_seconds=int(os.getenv("POLL_INTERVAL_SECONDS", "45")),
            state_file=BASE_DIR / "portfolio_state.json",
        )
