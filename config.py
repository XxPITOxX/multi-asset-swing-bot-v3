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


def normalize_watchlist_entry(raw: str) -> str:
    """
    Chuẩn hóa thông minh mọi cách gõ mã về chuẩn CCXT Binance USD-M Futures:
    - 'BTC' hoặc 'btc'       -> 'BTC/USDT:USDT'
    - 'NVDAUSDT'             -> 'NVDA/USDT:USDT'
    - 'XAU/USDT:USDT'        -> 'XAU/USDT:USDT'
    """
    s = raw.strip().upper()
    if not s:
        return ""
    if "/" in s:
        return s if ":" in s else f"{s}:USDT"
    if s.endswith("USDT") and len(s) > 4:
        base = s[:-4]
        return f"{base}/USDT:USDT"
    return f"{s}/USDT:USDT"


def load_watchlist_from_single_source(base_dir: Path) -> list[str]:
    """
    Đọc danh sách tài sản từ 1 nguồn duy nhất `watchlist.txt` (hỗ trợ comment `#` trên từng dòng).
    Chỉ fallback sang biến môi trường `WATCHLIST` trong `.env` nếu không dùng file `watchlist.txt`.
    """
    wl_filename = os.getenv("WATCHLIST_FILE", "watchlist.txt").strip() or "watchlist.txt"
    wl_path = base_dir / wl_filename
    symbols: list[str] = []
    seen: set[str] = set()

    if wl_path.exists():
        for raw_line in wl_path.read_text(encoding="utf-8").splitlines():
            clean_line = raw_line.split("#", 1)[0].strip()
            if not clean_line:
                continue
            for token in clean_line.replace(",", " ").split():
                norm = normalize_watchlist_entry(token)
                if norm and norm not in seen:
                    seen.add(norm)
                    symbols.append(norm)
        if symbols:
            return symbols

    raw_env = os.getenv("WATCHLIST", "")
    for token in raw_env.split(","):
        norm = normalize_watchlist_entry(token)
        if norm and norm not in seen:
            seen.add(norm)
            symbols.append(norm)

    if not symbols:
        raise ValueError(
            f"Danh sách tài sản trống! Hãy điền ít nhất 1 mã (vd: BTC, XAU, NVDA) vào file {wl_path.name}."
        )
    return symbols


def classify_asset_category(symbol: str, underlying_type: str = "") -> str:
    """
    Tự động nhận diện nhãn nhóm tài sản từ `underlyingType` của API Binance mà KHÔNG cần sửa code
    và KHÔNG gán điểm thiên vị cố định theo tên mã (tránh overfitting theo quá khứ).
    """
    base = symbol.split("/")[0].upper()
    utype = (underlying_type or "").upper()

    if utype == "COMMODITY" or base in ("XAU", "XAG", "XPT", "XPD", "WTI", "BRENT"):
        return "COMMODITY"
    if utype in ("EQUITY", "HK_EQUITY", "INDEX", "TRADFI"):
        return "TRADFI"
    if utype == "COIN" or base in ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK"):
        return "CRYPTO"
    return "TRADFI" if base.isalpha() and len(base) <= 5 else "OTHER"


def _get_symbols(key: str, default: str) -> list[str]:
    raw = os.getenv(key, default).split("#", 1)[0].replace(",", " ").split()
    return list(dict.fromkeys(normalize_watchlist_entry(s) for s in raw))


@dataclass
class MultiBotV3Config:
    api_key: str
    api_secret: str
    demo_mode: bool

    watchlist_file: Path
    watchlist: list[str]

    # Vốn & rủi ro chung (chỉ ví USD-M Futures)
    max_concurrent_positions: int
    leverage: int
    margin_mode: str
    portfolio_reserve_ratio: float
    futures_budget_cap_usdt: float
    max_signal_age_minutes: float
    enable_risk_based_sizing: bool
    risk_per_trade_pct: float
    tp1_close_ratio: float  # chỉ dùng cho vị thế có TP1/TP2, hiện không chiến lược nào đặt
    sl_pct: float  # SL dự phòng khi gặp vị thế không có kế hoạch (vd mở tay)

    # Bộ lọc phiên & lịch báo cáo thu nhập (chỉ chặn MỞ lệnh mới)
    enable_session_filter: bool
    session_skip_open_minutes: int
    session_skip_close_minutes: int
    enable_earnings_filter: bool
    earnings_days_before: int
    earnings_days_after: int
    earnings_manual_file: Path
    earnings_cache_file: Path

    # [V4] Phân công chiến lược (mỗi mã chỉ một chiến lược) & cầu dao lỗ ngày
    crypto_trend_symbols: list[str]
    crypto_trend_max_positions: int
    dip_buy_symbols: list[str]
    max_daily_loss_pct: float

    poll_interval_seconds: int
    state_file: Path

    @classmethod
    def from_env(cls, require_credentials: bool = True) -> "MultiBotV3Config":
        api_key = os.getenv("BINANCE_API_KEY", "").strip()
        api_secret = os.getenv("BINANCE_API_SECRET", "").strip()
        if require_credentials and (not api_key or not api_secret):
            raise ValueError("Thiếu BINANCE_API_KEY hoặc BINANCE_API_SECRET trong file .env!")

        wl_filename = os.getenv("WATCHLIST_FILE", "watchlist.txt").strip() or "watchlist.txt"
        wl_path = BASE_DIR / wl_filename
        watchlist = load_watchlist_from_single_source(BASE_DIR)

        max_pos = max(1, int(os.getenv("MAX_CONCURRENT_POSITIONS", "4")))

        trend_symbols = _get_symbols("CRYPTO_TREND_SYMBOLS", "BTC,ETH")
        dip_symbols = _get_symbols("DIP_BUY_SYMBOLS", "SPY,QQQ,NVDA,MU")
        assigned = trend_symbols + dip_symbols
        both = {s for s in assigned if assigned.count(s) > 1}
        if both:
            raise ValueError(f"Mỗi mã chỉ được thuộc một chiến lược, đang bị trùng: {', '.join(sorted(both))}")
        max_daily_loss = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.03"))
        if not 0 <= max_daily_loss < 1:
            raise ValueError("MAX_DAILY_LOSS_PCT phải là số thập phân, vd 0.03 = 3% (0 = tắt)")

        return cls(
            api_key=api_key,
            api_secret=api_secret,
            demo_mode=_get_bool("DEMO_MODE", True),
            watchlist_file=wl_path,
            watchlist=watchlist,
            max_concurrent_positions=max_pos,
            leverage=int(os.getenv("LEVERAGE", "5")),
            margin_mode=os.getenv("MARGIN_MODE", "isolated").strip().lower(),
            portfolio_reserve_ratio=float(os.getenv("PORTFOLIO_RESERVE_RATIO", "0.20")),
            futures_budget_cap_usdt=float(os.getenv("FUTURES_BUDGET_CAP_USDT", "0.0")),
            max_signal_age_minutes=max(2.0, float(os.getenv("MAX_SIGNAL_AGE_MINUTES", "10"))),
            enable_risk_based_sizing=_get_bool("ENABLE_RISK_BASED_SIZING", True),
            risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.007")),
            tp1_close_ratio=float(os.getenv("TP1_CLOSE_RATIO", "0.45")),
            sl_pct=float(os.getenv("SL_PCT", "0.030")),
            enable_session_filter=_get_bool("ENABLE_SESSION_FILTER", True),
            session_skip_open_minutes=max(0, int(os.getenv("SESSION_SKIP_OPEN_MINUTES", "30"))),
            session_skip_close_minutes=max(0, int(os.getenv("SESSION_SKIP_CLOSE_MINUTES", "30"))),
            enable_earnings_filter=_get_bool("ENABLE_EARNINGS_FILTER", True),
            earnings_days_before=max(0, int(os.getenv("EARNINGS_DAYS_BEFORE", "1"))),
            earnings_days_after=max(0, int(os.getenv("EARNINGS_DAYS_AFTER", "1"))),
            earnings_manual_file=BASE_DIR / "earnings_dates.txt",
            earnings_cache_file=BASE_DIR / "earnings_cache.json",
            crypto_trend_symbols=trend_symbols,
            crypto_trend_max_positions=max(1, int(os.getenv("CRYPTO_TREND_MAX_POSITIONS", "2"))),
            dip_buy_symbols=dip_symbols,
            max_daily_loss_pct=max_daily_loss,
            poll_interval_seconds=int(os.getenv("POLL_INTERVAL_SECONDS", "45")),
            state_file=BASE_DIR / "portfolio_state.json",
        )
