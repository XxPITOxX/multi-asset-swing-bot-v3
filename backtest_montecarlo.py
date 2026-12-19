import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import ccxt
import numpy as np
import pandas as pd

from config import BASE_DIR, MultiBotV3Config, classify_asset_category, normalize_watchlist_entry
from earnings_calendar import EarningsCalendar
from market_calendar import session_block_reason, to_new_york
from risk_guard import is_blocked, update_daily_guard
from strategies import crypto_trend
from pbd import precompute_pbd_signals
from strategy import MIN_HTF_BARS, MIN_LTF_BARS, SymbolArrays, decide_signal


CACHE_DIR = BASE_DIR / "backtest_cache"

DEFAULT_5X_MAX_NOTIONAL = {
    "BTC": 30_000_000.0,
    "ETH": 15_000_000.0,
    "SOL": 2_000_000.0,
    "XAU": 125_000.0,
    "NVDA": 50_000.0,
    "SPY": 10_000.0,
    "QQQ": 10_000.0,
    "MU": 10_000.0,
    "TSLA": 5_000.0,
    "ANT": 10_000.0,
    "SNDK": 10_000.0,
    "SPCX": 10_000.0,
}


def timeframe_to_ms(tf: str) -> int:
    tf = tf.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1]) * 60_000
    if tf.endswith("h"):
        return int(tf[:-1]) * 3_600_000
    if tf.endswith("d"):
        return int(tf[:-1]) * 86_400_000
    raise ValueError(f"Timeframe không hỗ trợ: {tf}")


def classify_v2_legacy_priority(symbol: str, underlying_type: str = "") -> tuple[str, float]:
    """Bảng điểm ưu tiên cũ của Bot v2 (thiên vị +10đ cho BTC/ETH) để giữ nguyên đối chiếu trung thực."""
    base = symbol.split("/")[0].upper()
    utype = (underlying_type or "").upper()
    if base in ("BTC", "ETH"):
        return "CRYPTO_CORE", 10.0
    if base in ("XAU", "XAG", "XPT", "XPD") or utype == "COMMODITY":
        return "COMMODITY", 9.0
    if base in ("SOL", "BNB", "XRP"):
        return "CRYPTO_TOP", 8.5
    if utype in ("EQUITY", "HK_EQUITY", "INDEX") or base in (
        "NVDA", "SPY", "QQQ", "TSLA", "MU", "ANT", "SNDK", "SPCX"
    ):
        return "TRADFI", 8.0
    return "OTHER", 5.0


def resample_ohlcv_df(df_src: pd.DataFrame, target_tf_ms: int) -> pd.DataFrame:
    if df_src.empty:
        return df_src.copy()
    d = df_src.copy()
    bucket = (d["timestamp"] // target_tf_ms) * target_tf_ms
    grouped = (
        d.groupby(bucket, as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )
    grouped["timestamp"] = grouped["timestamp"].astype(np.int64)
    grouped = grouped.sort_values("timestamp").reset_index(drop=True)
    grouped["datetime"] = pd.to_datetime(grouped["timestamp"], unit="ms", utc=True)
    return grouped


class HistoricalDataManager:
    """
    Tải và lưu đệm (cache) nến lịch sử thật từ Binance Mainnet USD-M Futures (Public API).
    Tự động tái sử dụng và tổng hợp khung 4H từ cache 1H sẵn có nếu đã tải trước đó.
    """

    def __init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.exchange = ccxt.binance(
            {
                "enableRateLimit": True,
                "options": {"defaultType": "future"},
            }
        )

    def load_or_fetch_dataset(
        self,
        watchlist: list[str],
        timeframes: list[str],
        days: int,
        warmup_days: int = 12,
        refresh: bool = False,
    ) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, dict]]:
        meta_path = CACHE_DIR / "mainnet_markets_meta.json"
        markets_meta = {}
        if meta_path.exists() and not refresh:
            try:
                markets_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                markets_meta = {}

        missing_in_meta = [s for s in watchlist if s not in markets_meta]
        if not markets_meta or missing_in_meta or refresh:
            try:
                print("• Đang đồng bộ thông số thị trường Binance Mainnet cho danh mục watchlist.txt...")
                markets = self.exchange.load_markets()
                for sym in watchlist:
                    m = markets.get(sym)
                    if not m:
                        continue
                    status = str((m.get("info") or {}).get("status") or "TRADING")
                    if not m.get("active", True) or status != "TRADING":
                        continue
                    base = sym.split("/")[0].upper()
                    limits = m.get("limits") or {}
                    prec = m.get("precision") or {}
                    min_notional = float((limits.get("cost") or {}).get("min") or 5.0)
                    min_amount = float((limits.get("amount") or {}).get("min") or 0.001)
                    amount_step = float(prec.get("amount") or min_amount)
                    utype = str((m.get("info") or {}).get("underlyingType") or "")
                    default_cap = (
                        1_000_000.0
                        if classify_asset_category(sym, utype) == "CRYPTO"
                        else 10_000.0
                    )
                    markets_meta[sym] = {
                        "symbol": sym,
                        "base": base,
                        "min_notional": min_notional,
                        "min_amount": min_amount,
                        "amount_step": amount_step if amount_step > 0 else min_amount,
                        "underlying_type": utype,
                        "max_notional_5x": DEFAULT_5X_MAX_NOTIONAL.get(base, default_cap),
                    }
                meta_path.write_text(json.dumps(markets_meta, indent=2), encoding="utf-8")
            except Exception as exc:
                if not markets_meta:
                    raise
                print(f"  (Đang chạy ngoại tuyến với thông số cache sẵn có: {exc})")

        unique_tfs = list(dict.fromkeys(t.strip().lower() for t in timeframes))
        now_ms = int(time.time() * 1000)
        total_span_days = days + warmup_days
        since_ms = now_ms - total_span_days * 86_400_000

        data_bundle: dict[str, dict[str, pd.DataFrame]] = {}
        valid_syms = [s for s in watchlist if s in markets_meta]
        print(
            f"• Chuẩn bị dữ liệu lịch sử {days} ngày (khung {', '.join(unique_tfs)}) "
            f"cho {len(valid_syms)} mã trên Binance Mainnet..."
        )

        for idx, sym in enumerate(valid_syms, start=1):
            base = sym.split("/")[0].upper()
            sym_tfs: dict[str, pd.DataFrame] = {}
            for tf in unique_tfs:
                sym_tfs[tf] = self._get_symbol_tf_df(
                    sym, base, tf, total_span_days, since_ms, now_ms, refresh, existing_tfs=sym_tfs
                )
            primary_df = sym_tfs[unique_tfs[0]]
            if len(primary_df) < 40:
                print(f"  [{idx}/{len(valid_syms)}] Bỏ qua {base}: dữ liệu quá ngắn.")
                continue
            data_bundle[sym] = sym_tfs
            span_actual_days = (
                int(primary_df["timestamp"].iloc[-1]) - int(primary_df["timestamp"].iloc[0])
            ) / 86_400_000.0
            counts_str = " | ".join(f"{len(sym_tfs[t]):>5} nến {t}" for t in unique_tfs)
            print(f"  [{idx:>2}/{len(valid_syms)}] {base:<6}: {counts_str} (~{span_actual_days:.1f} ngày)")

        return data_bundle, markets_meta

    def load_funding(self, symbol: str, since_ms: int, refresh: bool = False) -> pd.Series:
        """Funding thật (tỷ lệ theo notional), index = thời điểm thu. Dương: LONG trả, SHORT nhận."""
        path = CACHE_DIR / f"{symbol.split('/')[0].upper()}_funding.csv"
        rows: list[tuple[int, float]] = []
        if path.exists() and not refresh:
            old = pd.read_csv(path)
            if len(old) and int(old["asked_since"].iloc[0]) <= since_ms:
                rows = list(zip(old["timestamp"].astype(int), old["rate"].astype(float)))
        asked = min(since_ms, int(old["asked_since"].iloc[0])) if rows else since_ms
        cursor = rows[-1][0] + 1 if rows else since_ms
        while True:
            batch = self.exchange.fetch_funding_rate_history(symbol, since=cursor, limit=1000)
            if not batch:
                break
            rows.extend((int(x["timestamp"]), float(x["fundingRate"])) for x in batch)
            cursor = rows[-1][0] + 1
            if len(batch) < 1000:
                break
        df = pd.DataFrame(rows, columns=["timestamp", "rate"]).drop_duplicates("timestamp")
        df.assign(asked_since=asked).to_csv(path, index=False)
        return df.set_index("timestamp")["rate"].sort_index()

    def _find_compatible_cache(self, base: str, timeframe: str, min_span_days: int) -> Optional[Path]:
        exact = CACHE_DIR / f"{base}_{timeframe}_{min_span_days}d.csv"
        if exact.exists():
            return exact
        # Ưu tiên lấy file cache dài nhất hiện có >= min_span_days để EMA200 khung 4H hội tụ chuẩn nhất
        ge_candidates = []
        any_candidates = []
        prefix = f"{base}_{timeframe}_"
        for p in CACHE_DIR.glob(f"{prefix}*d.csv"):
            num_part = p.stem[len(prefix) : -1]
            if num_part.isdigit():
                span_val = int(num_part)
                any_candidates.append((span_val, p))
                if span_val >= min_span_days:
                    ge_candidates.append((span_val, p))
        if ge_candidates:
            ge_candidates.sort(key=lambda x: x[0], reverse=True)
            return ge_candidates[0][1]
        # Nếu chạy gần chạm trần cache đã tải (vd 300d với cache 312d), tái sử dụng file dài nhất nếu lệch <= 35 ngày
        if any_candidates:
            any_candidates.sort(key=lambda x: x[0], reverse=True)
            if any_candidates[0][0] >= min_span_days - 35:
                return any_candidates[0][1]
        return None

    def _get_symbol_tf_df(
        self,
        symbol: str,
        base: str,
        timeframe: str,
        total_span_days: int,
        since_ms: int,
        end_ms: int,
        refresh: bool,
        existing_tfs: Optional[dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        if not refresh:
            cached_path = self._find_compatible_cache(base, timeframe, total_span_days)
            if cached_path is not None:
                df = pd.read_csv(cached_path)
                df = df[df["timestamp"] >= since_ms].reset_index(drop=True)
                df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                return df

            # Tự tổng hợp 4h từ dữ liệu 1h đã cache nếu có sẵn
            if timeframe == "4h":
                src_1h = (existing_tfs or {}).get("1h")
                if src_1h is None:
                    p1h = self._find_compatible_cache(base, "1h", total_span_days)
                    if p1h is not None:
                        src_1h = pd.read_csv(p1h)
                        src_1h = src_1h[src_1h["timestamp"] >= since_ms].reset_index(drop=True)
                if src_1h is not None and not src_1h.empty:
                    df4h = resample_ohlcv_df(src_1h, 14_400_000)
                    out_file = CACHE_DIR / f"{base}_4h_{total_span_days}d.csv"
                    df4h.drop(columns=["datetime"]).to_csv(out_file, index=False)
                    return df4h

        tf_ms = timeframe_to_ms(timeframe)
        cursor = since_ms
        rows: list[list] = []

        while cursor < end_ms - tf_ms:
            batch = self.exchange.fetch_ohlcv(
                symbol, timeframe=timeframe, since=cursor, limit=1500
            )
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1][0])
            if last_ts <= cursor or len(batch) < 5:
                break
            cursor = last_ts + tf_ms
            if last_ts >= end_ms - tf_ms:
                break

        if not rows:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "datetime"])

        df = pd.DataFrame(
            rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if len(df) > 1 and int(df["timestamp"].iloc[-1]) + tf_ms > int(time.time() * 1000):
            df = df.iloc[:-1].reset_index(drop=True)

        cache_file = CACHE_DIR / f"{base}_{timeframe}_{total_span_days}d.csv"
        df.to_csv(cache_file, index=False)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df


class PreparedSymbolArrays(SymbolArrays):
    """Mảng của bot thật (`strategy.SymbolArrays`) + phần phụ trợ tra cứu thời gian cho backtest."""

    def __init__(
        self,
        symbol: str,
        df_ltf_raw: pd.DataFrame,
        df_htf_raw: pd.DataFrame,
        htf_name: str,
        meta: dict,
        ewma_lambda: float,
        use_legacy_v2_priority: bool = False,
    ):
        super().__init__(df_ltf_raw, df_htf_raw, ewma_lambda)
        self.symbol = symbol
        self.meta = meta
        utype = meta.get("underlying_type", "")
        self.legacy_priority_bonus = 0.0
        self.asset_group = classify_asset_category(symbol, utype)
        if use_legacy_v2_priority:
            self.asset_group, self.legacy_priority_bonus = classify_v2_legacy_priority(symbol, utype)
        self.ts_to_idx = {int(t): i for i, t in enumerate(self.ltf_ts)}
        self.htf_close_ts = self.htf_ts + timeframe_to_ms(htf_name)


@dataclass
class SimPosition:
    symbol: str
    side: str
    entry_ts: int
    entry_price: float
    initial_qty: float
    remaining_qty: float
    tp1_qty: float
    tp2_qty: float
    margin_locked: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp1_hit: bool
    realized_pnl_so_far: float
    equity_at_entry: float
    score: float
    setup: str = ""
    exit_mode: str = "tp"
    signal_bar_ts: int = 0
    risk_usdt: float = 0.0


@dataclass
class ClosedTradeRecord:
    symbol: str
    side: str
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_reason: str
    initial_margin: float
    net_pnl_usdt: float
    equity_return_pct: float
    hold_hours: float
    score: float = 0.0
    setup: str = ""
    r_multiple: float = 0.0


def round_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    return math.floor((qty + 1e-12) / step) * step


def evaluate_bar_signal(
    prep: PreparedSymbolArrays,
    i: int,
    ltf_ms: int,
    cfg: MultiBotV3Config,
    version: str,
) -> Optional[dict]:
    """Tín hiệu tại nến `i` (đã đóng). v3 gọi thẳng `strategy.decide_signal()` mà bot thật đang dùng."""
    if i < MIN_LTF_BARS:
        return None
    decision_ts = int(prep.ltf_ts[i]) + ltf_ms
    h_idx = int(np.searchsorted(prep.htf_close_ts, decision_ts, side="right") - 1)
    if h_idx < MIN_HTF_BARS:
        return None
    if float(prep.volume[i - 2 : i + 1].sum()) <= 0:
        return None
    if int(prep.ltf_ts[i]) - int(prep.ltf_ts[i - 1]) > ltf_ms * 4:
        return None
    if version == "v2":
        return _evaluate_v2_bar(prep, i, h_idx)

    price = float(prep.close[i])
    d = decide_signal(prep, i, h_idx, price, cfg)
    if d.action == "HOLD":
        return None
    return {
        "symbol": prep.symbol,
        "side": d.action,
        "score": d.score,
        "market_regime": d.market_regime,
        "entry_price": price,
        "sl_price": d.sl_price,
        "tp1_price": d.tp1_price,
        "tp2_price": d.tp2_price,
        "sl_pct_actual": d.sl_pct,
        "vol_scale_factor": d.vol_scale_factor,
    }


def _evaluate_v2_bar(prep: PreparedSymbolArrays, i: int, h_idx: int) -> Optional[dict]:
    """Luật cũ của Bot v2, giữ nguyên chỉ để đối chiếu."""
    h_close, h_ema20, h_ema50 = prep.h_close[h_idx], prep.h_ema20[h_idx], prep.h_ema50[h_idx]
    h_ema20_prev = prep.h_ema20[h_idx - 1]
    bull = h_close > h_ema50 and h_ema20 >= h_ema50 * 0.998
    bear = h_close < h_ema50 and h_ema20 <= h_ema50 * 1.002
    if bull == bear:
        return None

    w = slice(max(0, i - 3), i + 1)
    w_low = float(prep.low[w].min())
    w_swing = (float(prep.high[w].max()) - w_low) / max(w_low, 1e-10)
    atr_spike = float(prep.atr_spike_ratio[i])
    if atr_spike > 2.2 or prep.candle_range_pct[w].max() > 0.028 or w_swing > 0.048 or prep.atr_pct[i] > 0.015:
        return None

    c_close, c_open, c_high, c_low = prep.close[i], prep.open[i], prep.high[i], prep.low[i]
    c_ema20, c_ema50, p_ema20, p_ema50 = prep.ema20[i], prep.ema50[i], prep.ema20[i - 1], prep.ema50[i - 1]
    c_rsi, c_atr, c_macd, p_macd = prep.rsi[i], prep.atr[i], prep.macd_hist[i], prep.macd_hist[i - 1]
    if bull:
        side = "LONG"
        is_crossover = p_ema20 <= p_ema50 and c_ema20 > c_ema50
        pullback = c_ema20 > c_ema50 and c_low <= c_ema20 + 0.35 * c_atr and c_close > c_ema20 and c_close > c_open
        ok = 44.0 <= c_rsi <= 68.0 and (c_macd > 0 or c_macd > p_macd)
    else:
        side = "SHORT"
        is_crossover = p_ema20 >= p_ema50 and c_ema20 < c_ema50
        pullback = c_ema20 < c_ema50 and c_high >= c_ema20 - 0.35 * c_atr and c_close < c_ema20 and c_close < c_open
        ok = 32.0 <= c_rsi <= 56.0 and (c_macd < 0 or c_macd < p_macd)
    if not ok or not (is_crossover or pullback):
        return None

    atr_p = c_atr / max(c_close, 1e-10)
    sl_p = min(max(2.0 * atr_p, 0.016), 0.032)
    tp1_p = min(max(1.6 * atr_p, 0.014), 0.025)
    tp2_p = min(max(3.4 * atr_p, 0.030), 0.055)
    sl_price = c_close * (1.0 - sl_p) if side == "LONG" else c_close * (1.0 + sl_p)
    tp1_price = c_close * (1.0 + tp1_p) if side == "LONG" else c_close * (1.0 - tp1_p)
    tp2_price = c_close * (1.0 + tp2_p) if side == "LONG" else c_close * (1.0 - tp2_p)

    score = 18.0
    if side == "LONG":
        if h_ema20 > h_ema20_prev:
            score += 7.0
        ema_gap = max(0.0, (h_ema20 - h_ema50) / max(h_ema50, 1e-10))
    else:
        if h_ema20 < h_ema20_prev:
            score += 7.0
        ema_gap = max(0.0, (h_ema50 - h_ema20) / max(h_ema50, 1e-10))
    score += min(5.0, ema_gap * 500.0)
    score += 18.0 if not is_crossover else 17.0
    body_ratio = abs(c_close - c_open) / max(c_high - c_low, 1e-10)
    score += min(7.0, body_ratio * 9.0)
    if (side == "LONG" and c_macd > 0 and c_macd > p_macd) or (side == "SHORT" and c_macd < 0 and c_macd < p_macd):
        score += 10.0
    else:
        score += 6.0
    score += min(10.0, max(2.0, float(prep.vol_ratio[i]) * 6.5))
    ideal_rsi = 54.0 if side == "LONG" else 46.0
    score += max(2.0, 10.0 - abs(c_rsi - ideal_rsi) * 0.55)
    score += 5.0 if 0.65 <= atr_spike <= 1.35 else (3.0 if atr_spike <= 1.75 else 1.0)
    score += min(10.0, prep.legacy_priority_bonus)

    if score < 58.0:
        return None

    return {
        "symbol": prep.symbol,
        "side": side,
        "score": round(min(100.0, score), 1),
        "market_regime": "TRENDING",
        "entry_price": c_close,
        "sl_price": sl_price,
        "tp1_price": tp1_price,
        "tp2_price": tp2_price,
        "sl_pct_actual": sl_p,
        "vol_scale_factor": 1.0,
    }


def run_portfolio_backtest(
    prepared_map: dict[str, PreparedSymbolArrays],
    ltf_name: str,
    cfg: MultiBotV3Config,
    version: str,
    initial_capital: float,
    eval_days: int,
    fee_pct: float = 0.0005,
    slippage_pct: float = 0.0002,
    end_ts: Optional[int] = None,
    entry_block: Optional[Callable[[PreparedSymbolArrays, int], bool]] = None,
    signal_fn: Optional[Callable[[PreparedSymbolArrays, int], Optional[dict]]] = None,
    trail_fn: Optional[Callable[[SimPosition, int], float]] = None,
    funding: Optional[dict[str, pd.Series]] = None,
    use_streak_guard: bool = True,
    max_positions: Optional[int] = None,
) -> dict:
    """
    - `end_ts`      : chỉ chạy tới mốc này (để tách giai đoạn tối ưu và giai đoạn kiểm chứng).
    - `entry_block` : trả về True thì không mở lệnh mới (bộ lọc phiên, lịch báo cáo).
    - `signal_fn`   : thay nguồn tín hiệu (dùng để thử chiến lược khác trên cùng bộ máy quản lý vốn).
    - `trail_fn`    : SL mới sau khi nến đóng, cho vị thế `exit_mode="trail"` (không có TP).
    - `funding`     : lịch sử funding theo mã; không truyền thì KHÔNG tính funding.
    - `use_streak_guard`, `max_positions`: luật nghỉ sau chuỗi thua và trần vị thế riêng của chiến lược.
    """
    ltf_ms = timeframe_to_ms(ltf_name)
    all_ts_sets = [set(p.ltf_ts.tolist()) for p in prepared_map.values()]
    merged_ts = sorted(set().union(*all_ts_sets))
    if not merged_ts:
        raise ValueError("Không có dữ liệu nến để chạy Backtest!")

    max_ts = min(merged_ts[-1], end_ts) if end_ts else merged_ts[-1]
    eval_start_ts = max_ts - eval_days * 86_400_000
    timeline = [t for t in merged_ts if eval_start_ts <= t <= max_ts]

    wallet_balance = float(initial_capital)
    open_positions: dict[str, SimPosition] = {}
    closed_trades: list[ClosedTradeRecord] = []

    peak_equity = wallet_balance
    max_drawdown_pct = 0.0
    equity_curve: list[float] = []

    consec_losses = 0
    loss_timestamps_ms: list[int] = []
    cooldown_until_ms = 0
    in_recovery_mode = False
    symbol_sl_cooldown_until_ms: dict[str, int] = {}
    streak_pauses_triggered = 0
    third_slot_activations = 0

    cost_rate = fee_pct + slippage_pct
    streak_on = version == "v3" and cfg.enable_streak_guard and use_streak_guard
    slot_cap = min(cfg.max_concurrent_positions, max_positions or cfg.max_concurrent_positions)
    funding_paid = 0.0
    funding_by_bar = {
        sym: rates.groupby(rates.index // ltf_ms * ltf_ms).sum().to_dict() for sym, rates in (funding or {}).items()
    }
    daily_guard: dict = {}
    daily_stop_days: set[str] = set()
    tp1_ratio = 0.50 if version == "v2" else cfg.tp1_close_ratio
    be_buf = 0.0012 if version == "v2" else 0.0015

    for ts in timeline:
        now_close_ms = ts + ltf_ms
        if version == "v3":
            floating = sum(
                (prepared_map[s].open[k] - p.entry_price) * p.remaining_qty * (1 if p.side == "LONG" else -1)
                for s, p in open_positions.items()
                if (k := prepared_map[s].ts_to_idx.get(ts)) is not None
            )
            daily_guard = update_daily_guard(
                daily_guard, wallet_balance + floating, ts / 1000.0, cfg.max_daily_loss_pct
            )

        to_close_syms = []
        for sym, pos in list(open_positions.items()):
            prep = prepared_map[sym]
            idx = prep.ts_to_idx.get(ts)
            if idx is None:
                continue

            rate = funding_by_bar.get(sym, {}).get(ts, 0.0)
            if rate and pos.entry_ts <= ts:
                paid = rate * pos.remaining_qty * prep.open[idx] * (1 if pos.side == "LONG" else -1)
                wallet_balance -= paid
                funding_paid += paid
                pos.realized_pnl_so_far -= paid

            b_high = prep.high[idx]
            b_low = prep.low[idx]

            sl_hit = (b_low <= pos.sl_price) if pos.side == "LONG" else (b_high >= pos.sl_price)
            if sl_hit:
                if pos.exit_mode == "trail":  # Giá mở nến nhảy qua SL thì khớp ở giá xấu hơn
                    worse = min if pos.side == "LONG" else max
                    pos.sl_price = worse(pos.sl_price, float(prep.open[idx]))
                gross = (
                    (pos.sl_price - pos.entry_price) * pos.remaining_qty
                    if pos.side == "LONG"
                    else (pos.entry_price - pos.sl_price) * pos.remaining_qty
                )
                exit_cost = pos.remaining_qty * pos.sl_price * cost_rate
                leg_pnl = gross - exit_cost
                wallet_balance += leg_pnl
                total_trade_pnl = pos.realized_pnl_so_far + leg_pnl
                reason = "TRAIL" if pos.exit_mode == "trail" else "TP1+BE" if pos.tp1_hit else "SL"
                closed_trades.append(
                    ClosedTradeRecord(
                        symbol=sym,
                        side=pos.side,
                        entry_ts=pos.entry_ts,
                        exit_ts=now_close_ms,
                        entry_price=pos.entry_price,
                        exit_reason=reason,
                        initial_margin=pos.margin_locked,
                        net_pnl_usdt=total_trade_pnl,
                        equity_return_pct=(total_trade_pnl / max(pos.equity_at_entry, 1e-6)),
                        hold_hours=(now_close_ms - pos.entry_ts) / 3_600_000.0,
                        score=pos.score,
                        setup=pos.setup,
                    )
                )
                closed_trades[-1].r_multiple = total_trade_pnl / pos.risk_usdt if pos.risk_usdt else 0.0
                to_close_syms.append((sym, total_trade_pnl))
                continue

            if pos.exit_mode == "trail":
                if trail_fn is not None:
                    pos.sl_price = trail_fn(pos, idx)
                continue

            if not pos.tp1_hit and pos.tp1_qty > 0:
                tp1_trig = (b_high >= pos.tp1_price) if pos.side == "LONG" else (b_low <= pos.tp1_price)
                if tp1_trig:
                    gross1 = (
                        (pos.tp1_price - pos.entry_price) * pos.tp1_qty
                        if pos.side == "LONG"
                        else (pos.entry_price - pos.tp1_price) * pos.tp1_qty
                    )
                    cost1 = pos.tp1_qty * pos.tp1_price * fee_pct
                    leg1_pnl = gross1 - cost1
                    wallet_balance += leg1_pnl
                    pos.realized_pnl_so_far += leg1_pnl
                    pos.remaining_qty = pos.tp2_qty
                    pos.tp1_hit = True
                    pos.sl_price = (
                        pos.entry_price * (1.0 + be_buf)
                        if pos.side == "LONG"
                        else pos.entry_price * (1.0 - be_buf)
                    )

            tp2_trig = (b_high >= pos.tp2_price) if pos.side == "LONG" else (b_low <= pos.tp2_price)
            if tp2_trig and pos.remaining_qty > 0:
                gross2 = (
                    (pos.tp2_price - pos.entry_price) * pos.remaining_qty
                    if pos.side == "LONG"
                    else (pos.entry_price - pos.tp2_price) * pos.remaining_qty
                )
                cost2 = pos.remaining_qty * pos.tp2_price * fee_pct
                leg2_pnl = gross2 - cost2
                wallet_balance += leg2_pnl
                total_trade_pnl = pos.realized_pnl_so_far + leg2_pnl
                reason = "TP1+TP2" if pos.tp1_qty > 0 else "TP2"
                closed_trades.append(
                    ClosedTradeRecord(
                        symbol=sym,
                        side=pos.side,
                        entry_ts=pos.entry_ts,
                        exit_ts=now_close_ms,
                        entry_price=pos.entry_price,
                        exit_reason=reason,
                        initial_margin=pos.margin_locked,
                        net_pnl_usdt=total_trade_pnl,
                        equity_return_pct=(total_trade_pnl / max(pos.equity_at_entry, 1e-6)),
                        hold_hours=(now_close_ms - pos.entry_ts) / 3_600_000.0,
                        score=pos.score,
                        setup=pos.setup,
                    )
                )
                to_close_syms.append((sym, total_trade_pnl))

        for sym, net_pnl in to_close_syms:
            del open_positions[sym]
            if streak_on:
                cutoff_ms = now_close_ms - 86_400_000
                loss_timestamps_ms = [t for t in loss_timestamps_ms if t >= cutoff_ms]
                if net_pnl > 0:
                    consec_losses = 0
                    loss_timestamps_ms = []
                    cooldown_until_ms = 0
                    in_recovery_mode = False
                elif net_pnl < 0:
                    if cfg.symbol_sl_cooldown_minutes > 0:
                        symbol_sl_cooldown_until_ms[sym] = (
                            now_close_ms + cfg.symbol_sl_cooldown_minutes * 60_000
                        )
                    consec_losses += 1
                    loss_timestamps_ms.append(now_close_ms)
                    if consec_losses >= cfg.streak_loss_trigger and len(loss_timestamps_ms) >= cfg.streak_loss_trigger:
                        mult = 2.0 if consec_losses >= (cfg.streak_loss_trigger + 1) else 1.0
                        pause_ms = int(cfg.streak_cooldown_minutes * 60_000 * mult)
                        cooldown_until_ms = max(cooldown_until_ms, now_close_ms + pause_ms)
                        in_recovery_mode = cfg.streak_recovery_size_factor < 0.999
                        streak_pauses_triggered += 1

        floating_close_pnl = 0.0
        floating_worst_pnl = 0.0
        used_margin = 0.0
        for sym, pos in open_positions.items():
            used_margin += pos.margin_locked
            prep = prepared_map[sym]
            idx = prep.ts_to_idx.get(ts)
            if idx is None:
                continue
            px_close = prep.close[idx]
            px_worst = prep.low[idx] if pos.side == "LONG" else prep.high[idx]
            if pos.side == "LONG":
                floating_close_pnl += (px_close - pos.entry_price) * pos.remaining_qty
                floating_worst_pnl += (px_worst - pos.entry_price) * pos.remaining_qty
            else:
                floating_close_pnl += (pos.entry_price - px_close) * pos.remaining_qty
                floating_worst_pnl += (pos.entry_price - px_worst) * pos.remaining_qty

        eq_close = wallet_balance + floating_close_pnl
        eq_worst = wallet_balance + floating_worst_pnl
        peak_equity = max(peak_equity, eq_close)
        if peak_equity > 0:
            dd_pct = max(0.0, (peak_equity - min(eq_close, eq_worst)) / peak_equity * 100.0)
            max_drawdown_pct = max(max_drawdown_pct, dd_pct)
        equity_curve.append(eq_close)

        if version == "v3":
            # Bot thật kiểm tra liên tục, nên xét cả mức xấu nhất trong nến
            daily_guard = update_daily_guard(daily_guard, eq_worst, ts / 1000.0, cfg.max_daily_loss_pct)
            if is_blocked(daily_guard, cfg.max_daily_loss_pct):
                daily_stop_days.add(daily_guard["day"])
                next_day = pd.Timestamp(now_close_ms, unit="ms").strftime("%Y-%m-%d") != daily_guard["day"]
                if not next_day:
                    continue

        slots_left = slot_cap - len(open_positions)
        if slots_left <= 0:
            continue
        if streak_on and now_close_ms < cooldown_until_ms:
            continue

        candidates = []
        for sym, prep in prepared_map.items():
            if sym in open_positions:
                continue
            if version == "v3" and now_close_ms < symbol_sl_cooldown_until_ms.get(sym, 0):
                continue
            idx = prep.ts_to_idx.get(ts)
            if idx is None:
                continue
            if entry_block is not None and entry_block(prep, now_close_ms):
                continue
            if signal_fn is not None:
                sig = signal_fn(prep, idx)
            else:
                sig = evaluate_bar_signal(prep, idx, ltf_ms, cfg, version=version)
            if sig is not None:
                candidates.append(sig)

        if not candidates:
            continue

        candidates.sort(key=lambda x: x["score"], reverse=True)

        for cand in candidates:
            cur_open = len(open_positions)
            if cur_open >= slot_cap:
                break

            if (
                version == "v3"
                and cand.get("exit_mode") != "trail"
                and cur_open >= cfg.base_concurrent_positions
                and not (
                    cand.get("market_regime") == "TRENDING"
                    and float(cand["score"]) >= cfg.third_slot_min_score
                )
            ):
                continue

            sym = cand["symbol"]
            meta = prepared_map[sym].meta
            cur_slots_left = cfg.max_concurrent_positions - cur_open
            eff_budget = max(0.0, wallet_balance + floating_close_pnl)
            reserve = eff_budget * cfg.portfolio_reserve_ratio
            deployable = max(0.0, eff_budget - reserve)
            target_slot_margin = deployable / cfg.max_concurrent_positions
            free_above_reserve = max(0.0, (wallet_balance - used_margin) - reserve)
            slot_ceiling = min(target_slot_margin, free_above_reserve / max(1, cur_slots_left))

            if slot_ceiling <= 0:
                break

            if version == "v2" or not cfg.enable_risk_based_sizing:
                trade_margin = slot_ceiling
            else:
                eff_sl_loss = max(float(cand["sl_pct_actual"]), 0.005) + 0.0012
                risk_notional = (eff_budget * cfg.risk_per_trade_pct) / eff_sl_loss
                risk_margin = risk_notional / cfg.leverage
                base_margin = min(slot_ceiling, risk_margin)
                streak_fac = cfg.streak_recovery_size_factor if in_recovery_mode else 1.0
                trade_margin = min(slot_ceiling, base_margin * float(cand["vol_scale_factor"]) * streak_fac)

            target_notional = trade_margin * cfg.leverage
            max_notional_cap = float(meta["max_notional_5x"]) * 0.95
            if target_notional > max_notional_cap:
                target_notional = max_notional_cap

            min_notional = float(meta["min_notional"])
            min_amount = float(meta["min_amount"])
            step = float(meta["amount_step"])
            entry_px = float(cand["entry_price"])

            if target_notional < min_notional:
                continue

            total_qty = round_step(target_notional / entry_px, step)
            if total_qty < min_amount:
                total_qty = min_amount
            if total_qty * entry_px < min_notional:
                total_qty = round_step(total_qty + step, step)

            actual_notional = total_qty * entry_px
            actual_margin = actual_notional / cfg.leverage
            if actual_margin > max(trade_margin * 1.15, trade_margin + 1.0) or actual_margin > free_above_reserve:
                continue

            entry_cost = actual_notional * cost_rate
            wallet_balance -= entry_cost
            used_margin += actual_margin

            tp1_qty = round_step(total_qty * cand.get("tp1_ratio", tp1_ratio), step)
            tp2_qty = round_step(total_qty - tp1_qty, step)
            if cand.get("exit_mode") == "trail" or tp1_qty < min_amount or tp2_qty < min_amount or (tp1_qty * entry_px < min_notional) or (tp2_qty * entry_px < min_notional):
                tp1_qty = 0.0
                tp2_qty = total_qty

            if version == "v3" and len(open_positions) == cfg.base_concurrent_positions:
                third_slot_activations += 1

            open_positions[sym] = SimPosition(
                symbol=sym,
                side=cand["side"],
                entry_ts=now_close_ms,
                entry_price=entry_px,
                initial_qty=total_qty,
                remaining_qty=total_qty,
                tp1_qty=tp1_qty,
                tp2_qty=tp2_qty,
                margin_locked=actual_margin,
                sl_price=cand["sl_price"],
                tp1_price=cand["tp1_price"],
                tp2_price=cand["tp2_price"],
                tp1_hit=False,
                realized_pnl_so_far=-entry_cost,
                equity_at_entry=eff_budget,
                score=cand["score"],
                setup=str(cand.get("setup", "")),
                exit_mode=cand.get("exit_mode", "tp"),
                signal_bar_ts=int(ts),
                risk_usdt=abs(entry_px - cand["sl_price"]) * total_qty,
            )

    final_equity = equity_curve[-1] if equity_curve else wallet_balance
    wins = [t for t in closed_trades if t.net_pnl_usdt > 0]
    losses = [t for t in closed_trades if t.net_pnl_usdt <= 0]
    gross_profit = sum(t.net_pnl_usdt for t in wins)
    gross_loss = abs(sum(t.net_pnl_usdt for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_profit > 0 else 0.0)
    win_rate = (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0

    max_hist_loss_streak = 0
    cur_ls = 0
    for t in closed_trades:
        if t.net_pnl_usdt <= 0:
            cur_ls += 1
            max_hist_loss_streak = max(max_hist_loss_streak, cur_ls)
        else:
            cur_ls = 0

    avg_hold_h = float(np.mean([t.hold_hours for t in closed_trades])) if closed_trades else 0.0

    return {
        "version": version,
        "initial_capital": initial_capital,
        "final_equity": round(final_equity, 2),
        "net_return_pct": round((final_equity - initial_capital) / initial_capital * 100.0, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "total_trades": len(closed_trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "max_hist_loss_streak": max_hist_loss_streak,
        "avg_hold_hours": round(avg_hold_h, 1),
        "streak_pauses_triggered": streak_pauses_triggered,
        "third_slot_activations": third_slot_activations,
        "trades": closed_trades,
        "funding_paid": round(funding_paid, 2),
        "daily_stop_days": len(daily_stop_days),
        "equity_curve": equity_curve,
    }


def build_verdict(median_return_pct: float, prob_loss_pct: float, dd95_100_trades: float, dd95_full: float) -> str:
    """Xét LỢI NHUẬN trước, sụt vốn sau: một hệ thống thua lỗ chậm không bao giờ được coi là an toàn."""
    if median_return_pct <= 0:
        return f"KHÔNG ĐẠT - HỆ THỐNG KHÔNG CÓ LÃI (lợi nhuận trung vị {median_return_pct:+.2f}%)"
    if prob_loss_pct > 5.0:
        return (
            f"CHƯA CHỨNG MINH ĐƯỢC LỢI THẾ (xác suất lỗ {prob_loss_pct:.1f}% > 5%) "
            f"-> Chưa nên chạy tiền thật, dù sụt vốn 95% là {dd95_full:.2f}%"
        )
    if dd95_100_trades <= 10.0 and dd95_full <= 15.0:
        return "ĐẠT CHUẨN VÀNG PATRICK NILL (có lãi & 95% MaxDD <= 10%/Quý & <= 15% Toàn kỳ)"
    if dd95_100_trades <= 15.0 and dd95_full <= 21.0:
        return f"ĐẠT CHUẨN AN TOÀN GIỮ VỐN (95% MaxDD 100 lệnh = {dd95_100_trades:.2f}% | Toàn kỳ = {dd95_full:.2f}%)"
    if dd95_100_trades <= 20.0:
        return f"CHẤP NHẬN ĐƯỢC NHƯNG CẦN THẬN TRỌNG (95% MaxDD 100 lệnh = {dd95_100_trades:.2f}%)"
    return "CẢNH BÁO RỦI RO CAO (> 20% MaxDD -> Nên giảm RISK_PER_TRADE_PCT!)"


def make_entry_block(
    cfg: MultiBotV3Config, calendar: EarningsCalendar
) -> Callable[[PreparedSymbolArrays, int], bool]:
    """Bộ lọc phiên + báo cáo cho backtest. Chỉ dùng ngày báo cáo thật (ngoài đời được công bố trước nhiều tuần)."""
    blackout: dict[str, set] = {}

    def blocked(prep: PreparedSymbolArrays, ts_ms: int) -> bool:
        base = prep.symbol.split("/")[0]
        if cfg.enable_session_filter and session_block_reason(
            prep.meta.get("underlying_type", ""),
            prep.asset_group,
            ts_ms,
            cfg.session_skip_open_minutes,
            cfg.session_skip_close_minutes,
        ):
            return True
        if not cfg.enable_earnings_filter or prep.asset_group != "TRADFI":
            return False
        if base not in blackout:
            offsets = range(-cfg.earnings_days_before, cfg.earnings_days_after + 1)
            blackout[base] = {d + timedelta(days=k) for d in calendar.actual_dates(base) for k in offsets}
        return to_new_york(ts_ms).date() in blackout[base]

    return blocked


def run_monte_carlo_simulation(
    trades: list[ClosedTradeRecord],
    initial_capital: float,
    num_simulations: int = 10_000,
    horizon_trades: Optional[int] = None,
    seed: int = 2026,
) -> dict:
    if len(trades) < 5:
        return {
            "valid": False,
            "reason": f"Số lượng lệnh lịch sử quá ít ({len(trades)} lệnh) để chạy Monte Carlo.",
        }

    rng = np.random.default_rng(seed)
    returns = np.array([t.equity_return_pct for t in trades], dtype=float)
    n_hist = len(returns)
    m_steps = horizon_trades if (horizon_trades and horizon_trades > 0) else n_hist

    block_size = 3
    num_blocks = math.ceil(m_steps / block_size)
    starts = rng.integers(0, n_hist, size=(num_simulations, num_blocks))
    offsets = np.arange(block_size)[None, None, :]
    indices = ((starts[:, :, None] + offsets) % n_hist).reshape(num_simulations, num_blocks * block_size)[:, :m_steps]

    sampled_rets = returns[indices]
    adverse_jitter = np.abs(sampled_rets) * rng.uniform(-0.04, 0.01, size=sampled_rets.shape)
    stressed_rets = np.clip(sampled_rets + adverse_jitter, -0.95, 5.0)

    growth_factors = 1.0 + stressed_rets
    cum_growth = np.cumprod(growth_factors, axis=1)
    full_curves = np.hstack([np.ones((num_simulations, 1)), cum_growth]) * initial_capital

    running_peaks = np.maximum.accumulate(full_curves, axis=1)
    drawdowns_pct = (running_peaks - full_curves) / np.maximum(running_peaks, 1e-9) * 100.0
    max_dd_per_sim = drawdowns_pct.max(axis=1)

    # Đo thêm MaxDD chuẩn hóa trên 100 lệnh đầu (~1 quý vận hành thực tế)
    q_steps = min(m_steps, 100)
    q_curves = full_curves[:, : q_steps + 1]
    q_peaks = np.maximum.accumulate(q_curves, axis=1)
    q_dd_95 = float(np.percentile(((q_peaks - q_curves) / np.maximum(q_peaks, 1e-9) * 100.0).max(axis=1), 95))

    final_equities = full_curves[:, -1]
    total_returns_pct = (final_equities - initial_capital) / initial_capital * 100.0

    is_loss = stressed_rets <= 0
    max_streaks = np.zeros(num_simulations, dtype=int)
    cur_streaks = np.zeros(num_simulations, dtype=int)
    for col in range(m_steps):
        lose_col = is_loss[:, col]
        cur_streaks = np.where(lose_col, cur_streaks + 1, 0)
        max_streaks = np.maximum(max_streaks, cur_streaks)

    dd_95 = float(np.percentile(max_dd_per_sim, 95))
    dd_99 = float(np.percentile(max_dd_per_sim, 99))

    median_return = float(np.median(total_returns_pct))
    prob_loss = float(np.mean(total_returns_pct <= 0) * 100.0)
    verdict = build_verdict(median_return, prob_loss, q_dd_95, dd_95)

    return {
        "valid": True,
        "num_simulations": num_simulations,
        "horizon_trades": m_steps,
        "median_return_pct": round(median_return, 2),
        "prob_loss_pct": round(prob_loss, 2),
        "p05_return_pct": round(float(np.percentile(total_returns_pct, 5)), 2),
        "p95_return_pct": round(float(np.percentile(total_returns_pct, 95)), 2),
        "median_final_equity": round(float(np.median(final_equities)), 2),
        "p05_final_equity": round(float(np.percentile(final_equities, 5)), 2),
        "median_max_dd_pct": round(float(np.median(max_dd_per_sim)), 2),
        "p95_max_dd_pct": round(dd_95, 2),
        "p95_100trades_dd_pct": round(q_dd_95, 2),
        "p99_max_dd_pct": round(dd_99, 2),
        "p95_losing_streak": int(np.percentile(max_streaks, 95)),
        "prob_dd_gt_10_pct": round(float(np.mean(max_dd_per_sim > 10.0) * 100.0), 2),
        "prob_dd_gt_15_pct": round(float(np.mean(max_dd_per_sim > 15.0) * 100.0), 2),
        "prob_dd_gt_20_pct": round(float(np.mean(max_dd_per_sim > 20.0) * 100.0), 2),
        "risk_of_ruin_50pct": round(float(np.mean(max_dd_per_sim >= 50.0) * 100.0), 2),
        "verdict": verdict,
    }


def print_comparison_report(
    days: int,
    capital: float,
    cfg: MultiBotV3Config,
    bt_v2: Optional[dict],
    mc_v2: Optional[dict],
    bt_v3: dict,
    mc_v3: dict,
) -> None:
    print("\n" + "=" * 108)
    print(
        f" BÁO CÁO KIỂM ĐỊNH BACKTEST ({days} NGÀY) + MONTE CARLO (10,000 KỊCH BẢN) | VỐN GIẢ ĐỊNH: {capital:.2f} USDT"
    )
    print("=" * 108)
    print(
        f"• Cấu hình v3: Khung {cfg.timeframe.upper()}+{cfg.htf_timeframe.upper()} | Đòn bẩy x{cfg.leverage} | "
        f"Cơ chế {cfg.base_concurrent_positions}+1 Slots (Slot 3 khi TRENDING & Score>={cfg.third_slot_min_score:.0f}) | "
        f"Đều tay {cfg.risk_per_trade_pct*100:.2f}% ví/lệnh + VolScale + 4H EMA200 + Weekly VP"
    )
    print("• Chi phí mô phỏng: Đã trừ phí Taker 2 chiều (0.05%/chiều) + Trượt giá (0.02%/chiều) + Nhiễu Monte Carlo")
    print("-" * 108)

    if bt_v2 and mc_v2:
        v3_hdr = f"BOT v3 ({cfg.timeframe.upper()}+{cfg.htf_timeframe.upper()} Mới)"
        print(f"{'CHỈ SỐ ĐÁNH GIÁ':<46} | {'BOT v2 (15m+1H Cũ)':>26} | {v3_hdr:>28}")
        print("-" * 108)
        print(f"{'1. Vốn cuối kỳ (Historical Backtest)':<46} | {bt_v2['final_equity']:>21.2f} USDT | {bt_v3['final_equity']:>23.2f} USDT")
        print(f"{'2. Tỷ suất lợi nhuận ròng sau phí (%)':<46} | {bt_v2['net_return_pct']:>+25.2f}% | {bt_v3['net_return_pct']:>+27.2f}%")
        print(f"{'3. Tổng số lệnh đã vào (Tiết kiệm phí sàn)':<46} | {bt_v2['total_trades']:>20} lệnh | {bt_v3['total_trades']:>22} lệnh")
        print(f"{'4. Tỷ lệ thắng (Win Rate %)':<46} | {bt_v2['win_rate_pct']:>25.2f}% | {bt_v3['win_rate_pct']:>27.2f}%")
        print(f"{'5. Hệ số Lãi/Lỗ (Profit Factor)':<46} | {bt_v2['profit_factor']:>26.2f} | {bt_v3['profit_factor']:>28.2f}")
        print(f"{'6. Thời gian giữ lệnh trung bình':<46} | {bt_v2['avg_hold_hours']:>22.1f} giờ | {bt_v3['avg_hold_hours']:>24.1f} giờ")
        print(f"{'7. Số lần kích hoạt Nghỉ lấy nhịp (Cooldown)':<46} | {'0 lần':>26} | {str(bt_v3['streak_pauses_triggered']) + ' lần':>28}")
        print(f"{'8. Sụt vốn lịch sử (Historical Max Drawdown)':<46} | {bt_v2['max_drawdown_pct']:>25.2f}% | {bt_v3['max_drawdown_pct']:>27.2f}%")
        print("-" * 108)
        print(" KẾT QUẢ THỬ LỬA 10,000 KỊCH BẢN MONTE CARLO (ĐO ĐỘ BỀN GIỮ VỐN TRƯỚC KHI CHẠY TIỀN THẬT):")
        print("-" * 108)
        if mc_v2.get("valid") and mc_v3.get("valid"):
            print(f"{'• Lợi nhuận kỳ vọng trung vị (Median Return)':<46} | {mc_v2['median_return_pct']:>+25.2f}% | {mc_v3['median_return_pct']:>+27.2f}%")
            print(f"{'• Kịch bản xui top 5% (5th Pct Return)':<46} | {mc_v2['p05_return_pct']:>+25.2f}% | {mc_v3['p05_return_pct']:>+27.2f}%")
            print(f"{'• Max Drawdown trung vị (Median MaxDD)':<46} | {mc_v2['median_max_dd_pct']:>25.2f}% | {mc_v3['median_max_dd_pct']:>27.2f}%")
            print(f"{'• MaxDD XẤU TOP 5% chuẩn mỗi 100 lệnh (~1 Quý)':<46} | {mc_v2['p95_100trades_dd_pct']:>25.2f}% | {mc_v3['p95_100trades_dd_pct']:>27.2f}%")
            print(f"{'• MaxDD XẤU TOP 5% toàn kỳ (95th Pct MaxDD)':<46} | {mc_v2['p95_max_dd_pct']:>25.2f}% | {mc_v3['p95_max_dd_pct']:>27.2f}%")
            print(f"{'• MaxDD CỰC ĐOAN 1% toàn kỳ (99th Pct MaxDD)':<46} | {mc_v2['p99_max_dd_pct']:>25.2f}% | {mc_v3['p99_max_dd_pct']:>27.2f}%")
            print(f"{'• Chuỗi thua liên tiếp xấu top 5%':<46} | {str(mc_v2['p95_losing_streak']) + ' lệnh':>26} | {str(mc_v3['p95_losing_streak']) + ' lệnh':>28}")
            print(f"{'• Xác suất vi phạm trần 20% Patrick Nill':<46} | {mc_v2['prob_dd_gt_20_pct']:>25.2f}% | {mc_v3['prob_dd_gt_20_pct']:>27.2f}%")
            print(f"{'• Nguy cơ cháy/mất 50% tài khoản (Ruin 50%)':<46} | {mc_v2['risk_of_ruin_50pct']:>25.2f}% | {mc_v3['risk_of_ruin_50pct']:>27.2f}%")
        else:
            print(f"  Lưu ý Monte Carlo: v2={mc_v2.get('reason', 'OK')} | v3={mc_v3.get('reason', 'OK')}")
    else:
        print(f"• Vốn cuối kỳ v3 : {bt_v3['final_equity']:.2f} USDT ({bt_v3['net_return_pct']:+.2f}%)")
        print(f"• Tổng số lệnh   : {bt_v3['total_trades']} lệnh | Win Rate: {bt_v3['win_rate_pct']:.2f}% | Profit Factor: {bt_v3['profit_factor']:.2f}")
        print(f"• MaxDD lịch sử  : {bt_v3['max_drawdown_pct']:.2f}% | Nghỉ lấy nhịp kích hoạt: {bt_v3['streak_pauses_triggered']} lần")
        if mc_v3.get("valid"):
            print(
                f"• Monte Carlo 10k: Median Return = {mc_v3['median_return_pct']:+.2f}% | "
                f"95% MaxDD (100 lệnh) = {mc_v3['p95_100trades_dd_pct']:.2f}% | 95% MaxDD (Toàn kỳ) = {mc_v3['p95_max_dd_pct']:.2f}%"
            )

    print("-" * 108)
    if mc_v3.get("valid"):
        rets = np.array([t.equity_return_pct for t in bt_v3["trades"]])
        t_stat = float(rets.mean() / rets.std(ddof=1) * math.sqrt(len(rets))) if rets.std(ddof=1) > 0 else 0.0
        print(
            f"• Độ tin cậy của lợi thế v3   : t-stat = {t_stat:.2f} (cần >= 2) | "
            f"Xác suất lỗ theo Monte Carlo = {mc_v3['prob_loss_pct']:.1f}%"
        )
        print(f" >>> KẾT LUẬN ĐỘ AN TOÀN CHO VERSION 3: {mc_v3['verdict']}")

    if bt_v3["trades"]:
        by_sym: dict[str, list[float]] = {}
        by_year: dict[str, list[float]] = {}
        for tr in bt_v3["trades"]:
            by_sym.setdefault(tr.symbol.split("/")[0], []).append(tr.net_pnl_usdt)
            yr = pd.to_datetime(tr.entry_ts, unit="ms", utc=True).strftime("%Y")
            by_year.setdefault(yr, []).append(tr.net_pnl_usdt)

        if len(by_year) > 1 or days >= 365:
            yr_parts = [
                f"Năm {yr}: {len(pnls)} lệnh ({sum(pnls):+.2f}$, WR={sum(1 for x in pnls if x > 0)/len(pnls)*100:.1f}%)"
                for yr, pnls in sorted(by_year.items())
            ]
            print(f"• Hiệu suất v3 theo từng năm   : {' | '.join(yr_parts)}")

        ranked_syms = sorted(by_sym.items(), key=lambda kv: sum(kv[1]), reverse=True)
        summary_parts = [
            f"{sym}: {len(pnls)} lệnh ({sum(pnls):+.2f}$)" for sym, pnls in ranked_syms[:6]
        ]
        print(f"• Phân bổ lệnh đóng góp tốt nhất: {' | '.join(summary_parts)}")
    print("=" * 108 + "\n")


def build_trend_backtest(
    data: dict[str, pd.DataFrame],
    metas: dict[str, dict],
    cfg: MultiBotV3Config,
    capital: float,
    eval_days: int,
    funding: Optional[dict[str, pd.Series]] = None,
    end_ts: Optional[int] = None,
    **kwargs,
) -> dict:
    """CryptoTrend trên bộ máy danh mục: dùng đúng `decide()` và luật dời SL của bot thật."""
    prep = {
        s: PreparedSymbolArrays(s, df, df, crypto_trend.TIMEFRAME, metas[s], cfg.ewma_lambda) for s, df in data.items()
    }
    arrays = {s: crypto_trend.TrendArrays(df) for s, df in data.items()}

    def signal_fn(p: PreparedSymbolArrays, i: int) -> Optional[dict]:
        a = arrays[p.symbol]
        side = crypto_trend.decide(a, i).action
        if side == "HOLD":
            return None
        price = float(a.close[i])
        stop = crypto_trend.initial_stop(side, price, a.atr[i])
        if not crypto_trend.stop_is_safe(price, stop, cfg.leverage):
            return None
        return {
            "symbol": p.symbol, "side": side, "score": 100.0, "market_regime": "TRENDING", "entry_price": price,
            "sl_price": stop, "tp1_price": 0.0, "tp2_price": 0.0, "sl_pct_actual": abs(price - stop) / price,
            "vol_scale_factor": 1.0, "exit_mode": "trail", "setup": "TREND",
        }  # fmt: skip

    def trail_fn(pos: SimPosition, i: int) -> float:
        a = arrays[pos.symbol]
        # SL đã dời theo các nến trước nên chỉ cần mức của nến vừa đóng
        return max(pos.sl_price, a.exit_low[i]) if pos.side == "LONG" else min(pos.sl_price, a.exit_high[i])

    return run_portfolio_backtest(
        prep, crypto_trend.TIMEFRAME, cfg, version="v3", initial_capital=capital, eval_days=eval_days, end_ts=end_ts,
        signal_fn=signal_fn, trail_fn=trail_fn, funding=funding,
        **{"use_streak_guard": False, "max_positions": cfg.crypto_trend_max_positions, **kwargs},
    )  # fmt: skip


def run_trend_backtest(cfg: MultiBotV3Config, args: argparse.Namespace) -> None:
    symbols = cfg.watchlist if args.symbols else cfg.crypto_trend_symbols
    end_ts = int(args.end.timestamp() * 1000) if args.end else None
    days_since_end = math.ceil((time.time() * 1000 - end_ts) / 86_400_000) if end_ts else 0
    mgr = HistoricalDataManager()
    span = args.days + days_since_end
    bundle, metas = mgr.load_or_fetch_dataset(symbols, [crypto_trend.TIMEFRAME], span, 70, args.refresh_data)
    data = {s: tfs[crypto_trend.TIMEFRAME] for s, tfs in bundle.items()}
    since = int(time.time() * 1000) - (span + 70) * 86_400_000
    funding = {s: mgr.load_funding(s, since, args.refresh_data) for s in data}
    res = build_trend_backtest(data, metas, cfg, args.capital, args.days, funding, end_ts)
    mc = run_monte_carlo_simulation(res["trades"], initial_capital=args.capital, num_simulations=args.sims)
    print_trend_report(args.days, cfg, res, mc)


def print_trend_report(days: int, cfg: MultiBotV3Config, res: dict, mc: dict) -> None:
    trades = res["trades"]
    print("\n" + "=" * 100)
    print(f" CRYPTOTREND 4H | {days} NGÀY | VỐN {res['initial_capital']:.0f} USDT | RỦI RO {cfg.risk_per_trade_pct*100:.2f}%/LỆNH")
    print("=" * 100)
    print("• Đã trừ phí 0.05% + trượt giá 0.02% mỗi chiều và funding thật của Binance")
    print(f"• Vốn cuối     : {res['final_equity']:.2f} USDT ({res['net_return_pct']:+.2f}%) | Funding đã trả: {res['funding_paid']:+.2f} USDT")
    print(f"• Số lệnh      : {res['total_trades']} | Thắng {res['win_rate_pct']:.1f}% | Profit Factor {res['profit_factor']:.2f} | Giữ TB {res['avg_hold_hours']:.0f} giờ")
    print(f"• Sụt vốn lớn nhất: {res['max_drawdown_pct']:.2f}% | Chuỗi thua dài nhất: {res['max_hist_loss_streak']} | Ngày chạm cầu dao lỗ: {res['daily_stop_days']}")
    if mc.get("valid"):
        r = np.array([t.equity_return_pct for t in trades])
        t_stat = float(r.mean() / r.std(ddof=1) * math.sqrt(len(r))) if r.std(ddof=1) > 0 else 0.0
        print(f"• Độ tin cậy   : t-stat = {t_stat:.2f} (cần >= 2) | Xác suất lỗ theo Monte Carlo = {mc['prob_loss_pct']:.1f}%")
        print(f"• Sụt vốn xấu 5% (Monte Carlo): {mc['p95_max_dd_pct']:.1f}%")
        print(f" >>> KẾT LUẬN: {mc['verdict']}")
    for label, key in (
        ("Theo năm", lambda t: pd.to_datetime(t.entry_ts, unit="ms").strftime("%Y")),
        ("Theo mã", lambda t: t.symbol.split("/")[0]),
        ("Theo chiều", lambda t: t.side),
    ):
        groups: dict[str, list] = {}
        for t in trades:
            groups.setdefault(key(t), []).append(t)
        parts = [f"{k}: {len(v)} lệnh ({sum(x.r_multiple for x in v):+.1f}R)" for k, v in sorted(groups.items())]
        print(f"• {label:<12} : {' | '.join(parts)}")
    print("=" * 100 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Công cụ Backtest Lịch sử + Giả lập 10,000 kịch bản Monte Carlo (So sánh Bot v2 15m+1H vs Bot v3 1H+4H)"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Số ngày lịch sử kiểm định trên Binance Mainnet (vd: 90, 180, 300)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=500.0,
        help="Số vốn ví USD-M Futures giả định ban đầu (USDT), vd: --capital 100 hoặc --capital 500",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Ghi đè mức rủi ro tối đa mỗi lệnh của v3 (vd: 0.007 = 0.7%% ví)",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=10_000,
        help="Số vòng giả lập Monte Carlo (mặc định: 10000)",
    )
    parser.add_argument(
        "--v3-only",
        action="store_true",
        help="Chỉ chạy kiểm định cho v3 (không tải nến 15m của v2, chạy cực nhanh)",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Tải mới lại toàn bộ nến lịch sử từ Binance thay vì đọc từ cache",
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc),
        default=None,
        metavar="YYYY-MM-DD",
        help="Kết thúc backtest tại ngày này, dùng để kiểm chứng trên giai đoạn chưa từng tối ưu",
    )
    parser.add_argument(
        "--strategy",
        choices=("trend", "swing", "pbd"),
        default="trend",
        help="trend = CryptoTrend 4H bot đang chạy | swing = luật 1H cũ | pbd = mô hình PBD 15m của Patrick Nill (chỉ để nghiên cứu)",
    )
    parser.add_argument(
        "--symbols",
        default="",
        help="Thử trên các mã khác thay cho watchlist.txt, vd: --symbols SOL,BNB,XRP",
    )
    args = parser.parse_args()

    cfg = MultiBotV3Config.from_env(require_credentials=False)
    if args.symbols:
        cfg.watchlist = [normalize_watchlist_entry(s) for s in args.symbols.split(",") if s.strip()]
    if args.strategy == "trend":
        run_trend_backtest(cfg, args)
        return
    end_ts = int(args.end.timestamp() * 1000) if args.end else None
    days_since_end = math.ceil((time.time() * 1000 - end_ts) / 86_400_000) if end_ts else 0
    if args.risk_pct is not None:
        cfg.risk_per_trade_pct = float(args.risk_pct)

    is_pbd = args.strategy == "pbd"
    if is_pbd:
        cfg.timeframe = "15m"
        args.v3_only = True
    v3_ltf = cfg.timeframe.lower()
    v3_htf = cfg.htf_timeframe.lower()
    needed_tfs = [v3_ltf, v3_htf] if args.v3_only else ["15m", "1h", v3_ltf, v3_htf]
    # Khung 4H cần tối thiểu ~40 ngày warmup (240 nến 4H) để đường EMA200 hội tụ đầy đủ
    warmup_days = 40 if "4h" in needed_tfs else 12

    t_start = time.time()
    mgr = HistoricalDataManager()
    data_bundle, markets_meta = mgr.load_or_fetch_dataset(
        watchlist=cfg.watchlist,
        timeframes=needed_tfs,
        days=args.days + days_since_end,
        warmup_days=warmup_days,
        refresh=args.refresh_data,
    )

    bt_v2 = None
    mc_v2 = None
    if not args.v3_only:
        print("• Đang tiền xử lý & chạy Backtest + Monte Carlo cho BOT v2 (15m + 1H Cũ)...")
        prep_v2 = {
            sym: PreparedSymbolArrays(
                sym,
                tfs["15m"],
                tfs["1h"],
                "1h",
                markets_meta[sym],
                cfg.ewma_lambda,
                use_legacy_v2_priority=True,
            )
            for sym, tfs in data_bundle.items()
            if len(tfs["15m"]) >= 80 and len(tfs["1h"]) >= 40
        }
        bt_v2 = run_portfolio_backtest(
            prep_v2, "15m", cfg, version="v2", initial_capital=args.capital, eval_days=args.days, end_ts=end_ts
        )
        mc_v2 = run_monte_carlo_simulation(
            bt_v2["trades"], initial_capital=args.capital, num_simulations=args.sims
        )

    print(f"• Đang tiền xử lý & chạy Backtest + Monte Carlo cho BOT v3 ({v3_ltf.upper()} + {v3_htf.upper()} Mới)...")
    prep_v3 = {
        sym: PreparedSymbolArrays(
            sym,
            tfs[v3_ltf],
            tfs[v3_htf],
            v3_htf,
            markets_meta[sym],
            cfg.ewma_lambda,
            use_legacy_v2_priority=False,
        )
        for sym, tfs in data_bundle.items()
        if len(tfs[v3_ltf]) >= 60 and len(tfs[v3_htf]) >= 30
    }
    calendar = EarningsCalendar(cfg.earnings_cache_file, cfg.earnings_manual_file)
    if cfg.enable_earnings_filter:
        calendar.refresh_if_needed([p.symbol.split("/")[0] for p in prep_v3.values() if p.asset_group == "TRADFI"])
    signal_fn = None
    if is_pbd:
        print("• Đang quét cấu trúc PBD trên khung 15m...")
        pbd_signals = {sym: precompute_pbd_signals(p) for sym, p in prep_v3.items()}

        def signal_fn(prep: PreparedSymbolArrays, idx: int) -> Optional[dict]:
            sig = pbd_signals[prep.symbol].get(idx)
            return {**sig, "symbol": prep.symbol} if sig else None

    bt_v3 = run_portfolio_backtest(
        prep_v3,
        v3_ltf,
        cfg,
        version="v3",
        initial_capital=args.capital,
        eval_days=args.days,
        end_ts=end_ts,
        entry_block=make_entry_block(cfg, calendar),
        signal_fn=signal_fn,
    )
    mc_v3 = run_monte_carlo_simulation(
        bt_v3["trades"], initial_capital=args.capital, num_simulations=args.sims
    )

    print_comparison_report(args.days, args.capital, cfg, bt_v2, mc_v2, bt_v3, mc_v3)
    print(f"(Hoàn tất toàn bộ quy trình kiểm định trong {time.time() - t_start:.1f} giây)")


if __name__ == "__main__":
    main()
