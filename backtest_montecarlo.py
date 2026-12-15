import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import ccxt
import numpy as np
import pandas as pd

from config import BASE_DIR, MultiBotV3Config, classify_asset_group
from indicators import enrich_indicators
from strategy import calculate_sl_tp_levels, compute_vol_scale_factor


CACHE_DIR = BASE_DIR / "backtest_cache"

# Bảng trần Notional x5 tham chiếu chuẩn của Binance USD-M Futures (dự phòng khi chạy public API không auth)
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


class HistoricalDataManager:
    """
    Tải và lưu đệm (cache) nến lịch sử thật từ Binance Mainnet USD-M Futures (Public API, không cần API Key).
    Lần đầu tải về lưu tại `backtest_cache/`; các lần chạy sau đọc từ ổ cứng chỉ mất ~1 giây.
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
        ltf: str,
        htf: str,
        days: int,
        warmup_days: int = 12,
        refresh: bool = False,
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        meta_path = CACHE_DIR / "mainnet_markets_meta.json"
        if meta_path.exists() and not refresh:
            markets_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            print("• Đang tải thông số thị trường Binance Mainnet USD-M Futures...")
            markets = self.exchange.load_markets()
            markets_meta = {}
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
                markets_meta[sym] = {
                    "symbol": sym,
                    "base": base,
                    "min_notional": min_notional,
                    "min_amount": min_amount,
                    "amount_step": amount_step if amount_step > 0 else min_amount,
                    "underlying_type": utype,
                    "max_notional_5x": DEFAULT_5X_MAX_NOTIONAL.get(base, 25_000.0),
                }
            meta_path.write_text(json.dumps(markets_meta, indent=2), encoding="utf-8")

        now_ms = int(time.time() * 1000)
        total_span_days = days + warmup_days
        since_ms = now_ms - total_span_days * 86_400_000

        data_bundle: dict[str, dict] = {}
        valid_syms = [s for s in watchlist if s in markets_meta]
        print(
            f"• Chuẩn bị dữ liệu lịch sử {days} ngày (+{warmup_days} ngày warmup chỉ báo) "
            f"cho {len(valid_syms)} mã trên Binance Mainnet..."
        )

        for idx, sym in enumerate(valid_syms, start=1):
            base = sym.split("/")[0].upper()
            ltf_df = self._get_symbol_tf_df(sym, base, ltf, total_span_days, since_ms, now_ms, refresh)
            htf_df = self._get_symbol_tf_df(sym, base, htf, total_span_days, since_ms, now_ms, refresh)
            if len(ltf_df) < 80 or len(htf_df) < 40:
                print(f"  [{idx}/{len(valid_syms)}] Bỏ qua {base}: dữ liệu lịch sử quá ngắn ({len(ltf_df)} nến {ltf}).")
                continue
            data_bundle[sym] = {"ltf": ltf_df, "htf": htf_df}
            span_actual_days = (int(ltf_df["timestamp"].iloc[-1]) - int(ltf_df["timestamp"].iloc[0])) / 86_400_000.0
            print(
                f"  [{idx:>2}/{len(valid_syms)}] {base:<6}: {len(ltf_df):>5} nến {ltf} | "
                f"{len(htf_df):>4} nến {htf} (~{span_actual_days:.1f} ngày dữ liệu)"
            )

        return data_bundle, markets_meta

    def _get_symbol_tf_df(
        self,
        symbol: str,
        base: str,
        timeframe: str,
        total_span_days: int,
        since_ms: int,
        end_ms: int,
        refresh: bool,
    ) -> pd.DataFrame:
        cache_file = CACHE_DIR / f"{base}_{timeframe}_{total_span_days}d.csv"
        if cache_file.exists() and not refresh:
            df = pd.read_csv(cache_file)
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df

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
        # Bỏ cây nến cuối cùng nếu chưa đóng hoàn toàn
        if len(df) > 1 and int(df["timestamp"].iloc[-1]) + tf_ms > int(time.time() * 1000):
            df = df.iloc[:-1].reset_index(drop=True)

        df.to_csv(cache_file, index=False)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df


def fast_volume_profile_arrays(
    lows_arr: np.ndarray,
    highs_arr: np.ndarray,
    vols_arr: np.ndarray,
    end_inclusive_idx: int,
    ref_price: float,
    lookback_bars: int = 480,
    num_bins: int = 48,
    value_area_pct: float = 0.70,
) -> dict:
    """
    Tính nhanh Rolling Volume Profile (POC, VAH, VAL) trực tiếp trên mảng NumPy đã cắt lát [start:end+1].
    Đảm bảo không bao giờ nhìn trộm nến tương lai sau `end_inclusive_idx`.
    """
    start_idx = max(0, end_inclusive_idx - lookback_bars + 1)
    w_lows = lows_arr[start_idx : end_inclusive_idx + 1]
    w_highs = highs_arr[start_idx : end_inclusive_idx + 1]
    w_vols = vols_arr[start_idx : end_inclusive_idx + 1]

    if len(w_lows) < 10:
        return {"valid": False, "poc": ref_price, "vah": ref_price, "val": ref_price, "price_zone": "UNKNOWN"}

    min_low = float(w_lows.min())
    max_high = float(w_highs.max())
    total_vol = float(w_vols.sum())
    if max_high <= min_low or total_vol <= 0:
        return {"valid": False, "poc": ref_price, "vah": max_high, "val": min_low, "price_zone": "UNKNOWN"}

    edges = np.linspace(min_low, max_high, num_bins + 1)
    bin_lows = edges[:-1]
    bin_highs = edges[1:]
    bin_centers = 0.5 * (bin_lows + bin_highs)

    overlap = (w_highs[:, None] >= bin_lows[None, :]) & (w_lows[:, None] <= bin_highs[None, :])
    counts = overlap.sum(axis=1)
    zero_mask = counts == 0
    if np.any(zero_mask):
        nearest_idx = np.clip(np.searchsorted(edges, w_lows[zero_mask], side="right") - 1, 0, num_bins - 1)
        overlap[zero_mask, nearest_idx] = True
        counts = overlap.sum(axis=1)

    weights = overlap / counts[:, None]
    bin_vols = (weights * w_vols[:, None]).sum(axis=0)

    poc_idx = int(np.argmax(bin_vols))
    poc_price = float(bin_centers[poc_idx])

    target_vol = float(bin_vols.sum()) * value_area_pct
    acc_vol = float(bin_vols[poc_idx])
    low_i = poc_idx
    high_i = poc_idx

    while acc_vol < target_vol and (low_i > 0 or high_i < num_bins - 1):
        up_v = float(bin_vols[high_i + 1]) if high_i < num_bins - 1 else -1.0
        dn_v = float(bin_vols[low_i - 1]) if low_i > 0 else -1.0
        if up_v >= dn_v and high_i < num_bins - 1:
            high_i += 1
            acc_vol += up_v
        elif low_i > 0:
            low_i -= 1
            acc_vol += dn_v
        else:
            break

    val_price = float(bin_lows[low_i])
    vah_price = float(bin_highs[high_i])
    if ref_price > vah_price:
        zone = "ABOVE_VAH"
    elif ref_price < val_price:
        zone = "BELOW_VAL"
    elif ref_price >= poc_price:
        zone = "UPPER_VA"
    else:
        zone = "LOWER_VA"

    return {
        "valid": True,
        "poc": poc_price,
        "vah": vah_price,
        "val": val_price,
        "price_zone": zone,
    }


class PreparedSymbolArrays:
    """Tiền xử lý mảng NumPy nhân quả (100% causal, zero lookahead) để chạy Backtest cực nhanh."""

    def __init__(self, symbol: str, df_ltf_raw: pd.DataFrame, df_htf_raw: pd.DataFrame, meta: dict, cfg: MultiBotV3Config):
        self.symbol = symbol
        self.meta = meta
        self.asset_group, self.priority_bonus = classify_asset_group(symbol, meta.get("underlying_type", ""))

        ltf = enrich_indicators(df_ltf_raw, ewma_lambda=cfg.ewma_lambda)
        htf = enrich_indicators(df_htf_raw, ewma_lambda=cfg.ewma_lambda)

        self.ltf_ts = ltf["timestamp"].to_numpy(dtype=np.int64)
        self.ts_to_idx = {int(t): i for i, t in enumerate(self.ltf_ts)}

        self.open = ltf["open"].to_numpy(dtype=float)
        self.high = ltf["high"].to_numpy(dtype=float)
        self.low = ltf["low"].to_numpy(dtype=float)
        self.close = ltf["close"].to_numpy(dtype=float)
        self.volume = ltf["volume"].to_numpy(dtype=float)
        self.ema20 = ltf["ema20"].to_numpy(dtype=float)
        self.ema50 = ltf["ema50"].to_numpy(dtype=float)
        self.rsi = ltf["rsi"].to_numpy(dtype=float)
        self.atr = ltf["atr"].to_numpy(dtype=float)
        self.macd_hist = ltf["macd_hist"].to_numpy(dtype=float)
        self.ltf_chop = np.nan_to_num(ltf["chop"].to_numpy(dtype=float), nan=50.0)
        self.vol_ratio = np.nan_to_num(ltf["vol_ratio"].to_numpy(dtype=float), nan=1.0)
        self.ewma_vol_ratio = np.nan_to_num(ltf["ewma_vol_ratio"].to_numpy(dtype=float), nan=1.0)
        self.atr_spike_ratio = np.nan_to_num(ltf["atr_spike_ratio"].to_numpy(dtype=float), nan=1.0)
        self.atr_pct = np.nan_to_num(ltf["atr_pct"].to_numpy(dtype=float), nan=0.0)
        self.candle_range_pct = np.nan_to_num(ltf["candle_range_pct"].to_numpy(dtype=float), nan=0.0)

        self.htf_ts = htf["timestamp"].to_numpy(dtype=np.int64)
        self.htf_close_ts = self.htf_ts + timeframe_to_ms(cfg.htf_timeframe)
        self.h_close = htf["close"].to_numpy(dtype=float)
        self.h_ema20 = htf["ema20"].to_numpy(dtype=float)
        self.h_ema50 = htf["ema50"].to_numpy(dtype=float)
        self.h_ema200 = htf["ema200"].to_numpy(dtype=float)
        self.h_adx = np.nan_to_num(htf["adx"].to_numpy(dtype=float), nan=20.0)
        self.h_plus_di = np.nan_to_num(htf["plus_di"].to_numpy(dtype=float), nan=20.0)
        self.h_minus_di = np.nan_to_num(htf["minus_di"].to_numpy(dtype=float), nan=20.0)
        self.h_chop = np.nan_to_num(htf["chop"].to_numpy(dtype=float), nan=50.0)
        self.h_ewma_vol_ratio = np.nan_to_num(htf["ewma_vol_ratio"].to_numpy(dtype=float), nan=1.0)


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
    """
    Đánh giá tín hiệu tại thời điểm cây nến 15m thứ `i` VỪA ĐÓNG (`decision_ts = ltf_ts[i] + 15m`).
    Chỉ nhìn dữ liệu đã đóng `<= decision_ts` (100% không nhìn trộm tương lai).
    Hỗ trợ cả `version='v2'` và `version='v3'` để đối chiếu công bằng.
    """
    if i < 55:
        return None

    decision_ts = int(prep.ltf_ts[i]) + ltf_ms
    h_idx = int(np.searchsorted(prep.htf_close_ts, decision_ts, side="right") - 1)
    if h_idx < 25:
        return None

    # Chốt 0: Thanh khoản 3 nến gần nhất và không bị đứt quãng nến (nghỉ cuối tuần XAU/TradFi)
    if (prep.volume[i - 2] + prep.volume[i - 1] + prep.volume[i]) <= 0:
        return None
    if (int(prep.ltf_ts[i]) - int(prep.ltf_ts[i - 1])) > ltf_ms * 4:
        return None

    # Chốt 1: Xu hướng khung lớn 1H (nến h_idx đã đóng hoàn toàn)
    h_close = prep.h_close[h_idx]
    h_ema20 = prep.h_ema20[h_idx]
    h_ema50 = prep.h_ema50[h_idx]
    h_ema200 = prep.h_ema200[h_idx]
    h_ema20_prev = prep.h_ema20[h_idx - 1]
    h_slope_idx = max(0, h_idx - 3)

    htf_bull = (h_close > h_ema50) and (h_ema20 >= h_ema50 * 0.998)
    htf_bear = (h_close < h_ema50) and (h_ema20 <= h_ema50 * 1.002)
    if version == "v3" and cfg.require_htf_macro_alignment:
        htf_bull = (
            htf_bull
            and (h_close > h_ema200)
            and (prep.h_plus_di[h_idx] > prep.h_minus_di[h_idx])
            and (h_ema50 >= prep.h_ema50[h_slope_idx])
        )
        htf_bear = (
            htf_bear
            and (h_close < h_ema200)
            and (prep.h_minus_di[h_idx] > prep.h_plus_di[h_idx])
            and (h_ema50 <= prep.h_ema50[h_slope_idx])
        )
    if htf_bull and not htf_bear:
        htf_bias = "BULLISH"
    elif htf_bear and not htf_bull:
        htf_bias = "BEARISH"
    else:
        return None

    # Chốt 5: Cầu chì bảo vệ vốn (kiểm tra 4 nến 15m vừa đóng)
    w_slice = slice(max(0, i - 3), i + 1)
    max_recent_range = float(prep.candle_range_pct[w_slice].max())
    w_high = float(prep.high[w_slice].max())
    w_low = float(prep.low[w_slice].min())
    w_1h_swing = (w_high - w_low) / max(w_low, 1e-10)
    atr_spike = float(prep.atr_spike_ratio[i])
    atr_pct = float(prep.atr_pct[i])

    if cfg.enable_circuit_breaker:
        if (
            atr_spike > cfg.cb_max_atr_spike_ratio
            or max_recent_range > cfg.cb_max_candle_range_pct
            or w_1h_swing > cfg.cb_max_1h_swing_pct
            or atr_pct > cfg.cb_max_atr_pct
        ):
            return None

    # [Riêng v3] Bộ lọc Chế độ Thị trường (Regime Filter: TRENDING / TRANSITION / SIDEWAYS)
    market_regime = "TRENDING"
    allow_crossover = True
    if version == "v3" and cfg.enable_regime_filter:
        h_adx = float(prep.h_adx[h_idx])
        h_chop = float(prep.h_chop[h_idx])
        ltf_chop = float(prep.ltf_chop[i])
        if (
            h_chop > cfg.regime_max_chop_sideways
            or ltf_chop > cfg.regime_max_chop_ltf
            or h_adx < cfg.regime_min_adx_transition
        ):
            return None  # SIDEWAYS -> Đứng ngoài tránh nhiễu whipsaw
        if h_adx >= cfg.regime_min_adx_trend and h_chop <= cfg.regime_max_chop_trend:
            market_regime = "TRENDING"
            allow_crossover = True
        else:
            market_regime = "TRANSITION"
            allow_crossover = False

    c_close = prep.close[i]
    c_open = prep.open[i]
    c_high = prep.high[i]
    c_low = prep.low[i]
    c_ema20 = prep.ema20[i]
    c_ema50 = prep.ema50[i]
    p_ema20 = prep.ema20[i - 1]
    p_ema50 = prep.ema50[i - 1]
    c_rsi = prep.rsi[i]
    c_atr = prep.atr[i]
    c_macd = prep.macd_hist[i]
    p_macd = prep.macd_hist[i - 1]

    side: Optional[str] = None
    is_crossover = False

    if htf_bias == "BULLISH":
        ema_cross = allow_crossover and (p_ema20 <= p_ema50) and (c_ema20 > c_ema50)
        ema_pull = (
            (c_ema20 > c_ema50)
            and (c_low <= c_ema20 + 0.35 * c_atr)
            and (c_close > c_ema20)
            and (c_close > c_open)
        )
        macd_ok = (c_macd > 0) or (c_macd > p_macd)
        rsi_hi = 66.0 if version == "v3" else 68.0
        rsi_ok = 44.0 <= c_rsi <= rsi_hi
        if rsi_ok and macd_ok and (ema_cross or ema_pull):
            side = "LONG"
            is_crossover = ema_cross
    else:
        ema_cross = allow_crossover and (p_ema20 >= p_ema50) and (c_ema20 < c_ema50)
        ema_pull = (
            (c_ema20 < c_ema50)
            and (c_high >= c_ema20 - 0.35 * c_atr)
            and (c_close < c_ema20)
            and (c_close < c_open)
        )
        macd_ok = (c_macd < 0) or (c_macd < p_macd)
        rsi_lo = 34.0 if version == "v3" else 32.0
        rsi_ok = rsi_lo <= c_rsi <= 56.0
        if rsi_ok and macd_ok and (ema_cross or ema_pull):
            side = "SHORT"
            is_crossover = ema_cross

    if side is None:
        return None

    sl_price, tp1_price, tp2_price, sl_p, tp1_p, tp2_p = calculate_sl_tp_levels(
        side, c_close, c_atr, cfg
    )

    # ------------------------------------------------------------------
    # Chấm điểm & Bộ lọc v2 (Cổ điển) vs v3 (Patrick Nill PBD + VP + VolScale)
    # ------------------------------------------------------------------
    if version == "v2":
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
        score += min(10.0, prep.priority_bonus)

        if score < 58.0:
            return None

        return {
            "symbol": prep.symbol,
            "side": side,
            "score": round(min(100.0, score), 1),
            "entry_price": c_close,
            "sl_price": sl_price,
            "tp1_price": tp1_price,
            "tp2_price": tp2_price,
            "sl_pct_actual": sl_p,
            "vol_scale_factor": 1.0,
        }

    # --- Chế độ v3: Kiểm tra Patrick Nill Anti-Impulse + Rolling Volume Profile ---
    safe_atr = max(c_atr, 1e-10)
    sl_dist = max(abs(c_close - sl_price), 1e-10)
    ref3_idx = max(0, i - 3)
    if side == "LONG":
        ema20_ext = (c_close - c_ema20) / safe_atr
        bar3_move = (c_close - prep.close[ref3_idx]) / safe_atr
    else:
        ema20_ext = (c_ema20 - c_close) / safe_atr
        bar3_move = (prep.close[ref3_idx] - c_close) / safe_atr

    if ema20_ext > cfg.max_impulse_ext_atr or bar3_move > cfg.max_3bar_impulse_atr:
        return None  # Chặn mua/bán đuổi Impulse

    has_pbd = False
    if i >= 17:
        imp_high = float(prep.high[i - 15 : i - 4].max())
        imp_low = float(prep.low[i - 15 : i - 4].min())
        con_high = float(prep.high[i - 5 : i].max())
        con_low = float(prep.low[i - 5 : i].min())
        prior_push = (imp_high - imp_low) / safe_atr
        con_span = (con_high - con_low) / safe_atr
        held = (con_low >= c_ema50 * 0.996) if side == "LONG" else (con_high <= c_ema50 * 1.004)
        has_pbd = (prior_push >= 2.2) and (con_span <= 2.6) and held

    vp = fast_volume_profile_arrays(
        prep.low,
        prep.high,
        prep.volume,
        end_inclusive_idx=i,
        ref_price=c_close,
        lookback_bars=cfg.vp_lookback_bars,
        num_bins=cfg.vp_num_bins,
        value_area_pct=cfg.vp_value_area_pct,
    )
    vp_bonus = 7.5
    if cfg.enable_volume_profile and vp.get("valid", False):
        poc = float(vp["poc"])
        vah = float(vp["vah"])
        val = float(vp["val"])
        if side == "LONG":
            if c_close < vah:
                room_r = (vah - c_close) / sl_dist
                bouncing_poc = abs(c_low - poc) <= 0.45 * safe_atr and c_close > poc
                if room_r < cfg.vp_min_room_to_boundary_r and not bouncing_poc:
                    return None  # Sát trần kháng cự VAH
            if (c_close >= vah and c_low <= vah + 0.55 * safe_atr) or abs(c_low - val) <= 0.60 * safe_atr or abs(c_low - poc) <= 0.45 * safe_atr:
                vp_bonus = 13.0
            elif val <= c_close <= poc:
                vp_bonus = 10.5
        else:
            if c_close > val:
                room_r = (c_close - val) / sl_dist
                rejecting_poc = abs(c_high - poc) <= 0.45 * safe_atr and c_close < poc
                if room_r < cfg.vp_min_room_to_boundary_r and not rejecting_poc:
                    return None  # Sát sàn hỗ trợ VAL
            if (c_close <= val and c_high >= val - 0.55 * safe_atr) or abs(c_high - vah) <= 0.60 * safe_atr or abs(c_high - poc) <= 0.45 * safe_atr:
                vp_bonus = 13.0
            elif poc <= c_close <= vah:
                vp_bonus = 10.5

    vol_scale, vol_heat = compute_vol_scale_factor(
        float(prep.ewma_vol_ratio[i]),
        atr_spike,
        float(prep.h_ewma_vol_ratio[h_idx]),
        cfg,
    )

    score = 17.0 if market_regime == "TRENDING" else 12.0
    if side == "LONG":
        if h_ema20 > h_ema20_prev:
            score += 5.0
        ema_gap = max(0.0, (h_ema20 - h_ema50) / max(h_ema50, 1e-10))
    else:
        if h_ema20 < h_ema20_prev:
            score += 5.0
        ema_gap = max(0.0, (h_ema50 - h_ema20) / max(h_ema50, 1e-10))
    adx_bonus = min(3.0, max(0.0, (float(prep.h_adx[h_idx]) - 18.0) * 0.2))
    score += min(6.0, ema_gap * 350.0 + adx_bonus)

    score += 16.0 if not is_crossover else 13.5
    body_ratio = abs(c_close - c_open) / max(c_high - c_low, 1e-10)
    score += min(5.0, body_ratio * 6.8)
    if has_pbd:
        score += 3.0

    score += min(13.0, vp_bonus)

    if (side == "LONG" and c_macd > 0 and c_macd > p_macd) or (side == "SHORT" and c_macd < 0 and c_macd < p_macd):
        score += 8.0
    else:
        score += 5.0
    score += min(7.0, max(1.5, float(prep.vol_ratio[i]) * 4.8))

    ideal_rsi = 53.0 if side == "LONG" else 47.0
    score += max(1.0, 6.5 - abs(c_rsi - ideal_rsi) * 0.35)
    score += 3.5 if 0.65 <= vol_heat <= 1.25 else (2.0 if vol_heat <= 1.65 else 0.5)
    score += min(10.0, prep.priority_bonus)

    if score < cfg.min_signal_score:
        return None

    return {
        "symbol": prep.symbol,
        "side": side,
        "score": round(min(100.0, score), 1),
        "market_regime": market_regime,
        "entry_price": c_close,
        "sl_price": sl_price,
        "tp1_price": tp1_price,
        "tp2_price": tp2_price,
        "sl_pct_actual": sl_p,
        "vol_scale_factor": vol_scale,
    }


def run_portfolio_backtest(
    prepared_map: dict[str, PreparedSymbolArrays],
    cfg: MultiBotV3Config,
    version: str,
    initial_capital: float,
    eval_days: int,
    fee_pct: float = 0.0005,
    slippage_pct: float = 0.0002,
) -> dict:
    """
    Mô phỏng khớp lệnh danh mục đa tài sản sát thực tế (có phí sàn 2 chiều, trượt giá, tối đa 3 slot,
    chốt lời 50% TP1 + dời SL Hòa Vốn + TP2, và cơ chế Nghỉ lấy nhịp ở v3).
    """
    ltf_ms = timeframe_to_ms(cfg.timeframe)
    all_ts_sets = [set(p.ltf_ts.tolist()) for p in prepared_map.values()]
    merged_ts = sorted(set().union(*all_ts_sets))
    if not merged_ts:
        raise ValueError("Không có dữ liệu nến để chạy Backtest!")

    max_ts = merged_ts[-1]
    eval_start_ts = max_ts - eval_days * 86_400_000
    timeline = [t for t in merged_ts if t >= eval_start_ts]

    wallet_balance = float(initial_capital)
    open_positions: dict[str, SimPosition] = {}
    closed_trades: list[ClosedTradeRecord] = []

    peak_equity = wallet_balance
    max_drawdown_pct = 0.0
    equity_curve: list[float] = []

    # Bộ đếm 'Nghỉ lấy nhịp' & Cooldown riêng cho mã vừa dính SL ở v3
    consec_losses = 0
    loss_timestamps_ms: list[int] = []
    cooldown_until_ms = 0
    in_recovery_mode = False
    symbol_sl_cooldown_until_ms: dict[str, int] = {}
    streak_pauses_triggered = 0
    third_slot_activations = 0

    cost_rate = fee_pct + slippage_pct

    for ts in timeline:
        now_close_ms = ts + ltf_ms

        # 1. Kiểm tra khớp SL / TP1 / TP2 trên cây nến hiện tại cho các vị thế đang mở
        to_close_syms = []
        for sym, pos in list(open_positions.items()):
            prep = prepared_map[sym]
            idx = prep.ts_to_idx.get(ts)
            if idx is None:
                continue

            b_high = prep.high[idx]
            b_low = prep.low[idx]

            # Kiểm tra SL trước (nguyên tắc thận trọng: nếu cùng 1 nến quét cả SL và TP thì tính chạm SL trước)
            sl_hit = (b_low <= pos.sl_price) if pos.side == "LONG" else (b_high >= pos.sl_price)
            if sl_hit:
                gross = (
                    (pos.sl_price - pos.entry_price) * pos.remaining_qty
                    if pos.side == "LONG"
                    else (pos.entry_price - pos.sl_price) * pos.remaining_qty
                )
                exit_cost = pos.remaining_qty * pos.sl_price * cost_rate
                leg_pnl = gross - exit_cost
                wallet_balance += leg_pnl
                total_trade_pnl = pos.realized_pnl_so_far + leg_pnl
                reason = "TP1+BE" if pos.tp1_hit else "SL"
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
                    )
                )
                to_close_syms.append((sym, total_trade_pnl))
                continue

            # Kiểm tra TP1 (50% khối lượng)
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
                        pos.entry_price * 1.0012
                        if pos.side == "LONG"
                        else pos.entry_price * 0.9988
                    )

            # Kiểm tra TP2 cho phần khối lượng còn lại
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
                    )
                )
                to_close_syms.append((sym, total_trade_pnl))

        for sym, net_pnl in to_close_syms:
            del open_positions[sym]
            if version == "v3" and cfg.enable_streak_guard:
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

        # 2. Tính tổng Equity (gồm cả PnL chưa chốt ở râu nến xấu nhất & giá đóng nến) để đo chuẩn Max Drawdown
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

        # 3. Quét mở vị thế mới nếu còn slot trống & không trong thời gian Nghỉ lấy nhịp
        slots_left = cfg.max_concurrent_positions - len(open_positions)
        if slots_left <= 0:
            continue
        if version == "v3" and cfg.enable_streak_guard and now_close_ms < cooldown_until_ms:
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
            sig = evaluate_bar_signal(prep, idx, ltf_ms, cfg, version=version)
            if sig is not None:
                candidates.append(sig)

        if not candidates:
            continue

        candidates.sort(key=lambda x: x["score"], reverse=True)

        for cand in candidates:
            cur_open = len(open_positions)
            if cur_open >= cfg.max_concurrent_positions:
                break

            # [Riêng v3] Cơ chế 2+1 Slot: Slot thứ 3 chỉ mở khi Regime = TRENDING & Score >= third_slot_min_score
            if (
                version == "v3"
                and cur_open >= cfg.base_concurrent_positions
                and not (
                    cand.get("market_regime") == "TRENDING"
                    and float(cand["score"]) >= cfg.third_slot_min_score
                )
            ):
                continue

            sym = cand["symbol"]
            meta = prepared_map[sym].meta
            cur_slots_left = cfg.max_concurrent_positions - len(open_positions)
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

            # Trừ phí + trượt giá chiều vào lệnh
            entry_cost = actual_notional * cost_rate
            wallet_balance -= entry_cost
            used_margin += actual_margin

            tp1_qty = round_step(total_qty * cfg.tp1_close_ratio, step)
            tp2_qty = round_step(total_qty - tp1_qty, step)
            if tp1_qty < min_amount or tp2_qty < min_amount or (tp1_qty * entry_px < min_notional) or (tp2_qty * entry_px < min_notional):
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
            )

    final_equity = equity_curve[-1] if equity_curve else wallet_balance
    wins = [t for t in closed_trades if t.net_pnl_usdt > 0]
    losses = [t for t in closed_trades if t.net_pnl_usdt <= 0]
    gross_profit = sum(t.net_pnl_usdt for t in wins)
    gross_loss = abs(sum(t.net_pnl_usdt for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_profit > 0 else 0.0)
    win_rate = (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0

    # Chuỗi thua lịch sử dài nhất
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
    }


def run_monte_carlo_simulation(
    trades: list[ClosedTradeRecord],
    initial_capital: float,
    num_simulations: int = 10_000,
    horizon_trades: Optional[int] = None,
    seed: int = 2026,
) -> dict:
    """
    Giả lập 10,000 đường cong vốn bằng phương pháp Block Bootstrap (kích thước cụm trung bình 3 lệnh để giữ
    đặc tính thua dồn cục của thị trường thật) + cộng thêm nhiễu trượt giá xấu ngẫu nhiên (-0.08% .. +0.01%).
    """
    if len(trades) < 5:
        return {
            "valid": False,
            "reason": f"Số lượng lệnh lịch sử quá ít ({len(trades)} lệnh) để chạy Monte Carlo đáng tin cậy.",
        }

    rng = np.random.default_rng(seed)
    returns = np.array([t.equity_return_pct for t in trades], dtype=float)
    n_hist = len(returns)
    m_steps = horizon_trades if (horizon_trades and horizon_trades > 0) else n_hist

    # Tạo ma trận (num_simulations, m_steps) theo Block Bootstrap (block=3) để bảo toàn rủi ro chuỗi thua tụ đám
    block_size = 3
    num_blocks = math.ceil(m_steps / block_size)
    starts = rng.integers(0, n_hist, size=(num_simulations, num_blocks))
    offsets = np.arange(block_size)[None, None, :]
    indices = ((starts[:, :, None] + offsets) % n_hist).reshape(num_simulations, num_blocks * block_size)[:, :m_steps]

    sampled_rets = returns[indices]
    # Thêm nhiễu trượt giá bất lợi ngẫu nhiên tỷ lệ theo quy mô từng lệnh (-4% .. +1% biên độ lệnh)
    adverse_jitter = np.abs(sampled_rets) * rng.uniform(-0.04, 0.01, size=sampled_rets.shape)
    stressed_rets = np.clip(sampled_rets + adverse_jitter, -0.95, 5.0)

    # Tính đường cong Equity cho cả 10,000 kịch bản cùng lúc bằng vector hóa NumPy
    growth_factors = 1.0 + stressed_rets
    cum_growth = np.cumprod(growth_factors, axis=1)
    # Ghép cột vốn gốc 1.0 ở đầu để tính đúng Drawdown từ đỉnh ban đầu
    full_curves = np.hstack([np.ones((num_simulations, 1)), cum_growth]) * initial_capital

    running_peaks = np.maximum.accumulate(full_curves, axis=1)
    drawdowns_pct = (running_peaks - full_curves) / np.maximum(running_peaks, 1e-9) * 100.0
    max_dd_per_sim = drawdowns_pct.max(axis=1)

    final_equities = full_curves[:, -1]
    total_returns_pct = (final_equities - initial_capital) / initial_capital * 100.0

    # Tính chuỗi thua dài nhất trong mỗi kịch bản
    is_loss = stressed_rets <= 0
    max_streaks = np.zeros(num_simulations, dtype=int)
    cur_streaks = np.zeros(num_simulations, dtype=int)
    for col in range(m_steps):
        lose_col = is_loss[:, col]
        cur_streaks = np.where(lose_col, cur_streaks + 1, 0)
        max_streaks = np.maximum(max_streaks, cur_streaks)

    dd_95 = float(np.percentile(max_dd_per_sim, 95))
    dd_99 = float(np.percentile(max_dd_per_sim, 99))

    if dd_95 <= 10.0:
        verdict = "ĐẠT CHUẨN VÀNG PATRICK NILL (95% Worst-Case MaxDD <= 10%)"
    elif dd_95 <= 15.0:
        verdict = "ĐẠT CHUẨN AN TOÀN GIỮ VỐN (95% Worst-Case MaxDD <= 15%)"
    elif dd_95 <= 20.0:
        verdict = "CHẤP NHẬN ĐƯỢC NHƯNG CẦN THẬN TRỌNG (15% < MaxDD <= 20%)"
    else:
        verdict = "CẢNH BÁO RỦI RO CAO (> 20% MaxDD -> Nên giảm RISK_PER_TRADE_PCT!)"

    return {
        "valid": True,
        "num_simulations": num_simulations,
        "horizon_trades": m_steps,
        "median_return_pct": round(float(np.median(total_returns_pct)), 2),
        "p05_return_pct": round(float(np.percentile(total_returns_pct, 5)), 2),
        "p95_return_pct": round(float(np.percentile(total_returns_pct, 95)), 2),
        "median_final_equity": round(float(np.median(final_equities)), 2),
        "p05_final_equity": round(float(np.percentile(final_equities, 5)), 2),
        "median_max_dd_pct": round(float(np.median(max_dd_per_sim)), 2),
        "p95_max_dd_pct": round(dd_95, 2),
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
    print("\n" + "=" * 106)
    print(
        f" BÁO CÁO KIỂM ĐỊNH BACKTEST ({days} NGÀY) + MONTE CARLO (10,000 KỊCH BẢN) | VỐN GIẢ ĐỊNH: {capital:.2f} USDT"
    )
    print("=" * 106)
    print(
        f"• Cấu hình v3: Đòn bẩy x{cfg.leverage} | Cơ chế {cfg.base_concurrent_positions}+1 Slots "
        f"(Slot 3 khi TRENDING & Score>={cfg.third_slot_min_score:.0f}) | "
        f"Đánh đều tay {cfg.risk_per_trade_pct*100:.2f}% ví/lệnh + EWMA Vol-Scale + Lọc 1H EMA200/Regime + VP + Nghỉ lấy nhịp"
    )
    print("• Chi phí mô phỏng: Đã trừ phí Taker 2 chiều (0.05%/chiều) + Trượt giá (0.02%/chiều) + Nhiễu Monte Carlo")
    print("-" * 106)

    if bt_v2 and mc_v2:
        print(f"{'CHỈ SỐ ĐÁNH GIÁ':<44} | {'BOT v2 (Cũ - Slot cố định)':>26} | {'BOT v3 (Quant + PBD Mới)':>26}")
        print("-" * 106)
        print(f"{'1. Vốn cuối kỳ (Historical Backtest)':<44} | {bt_v2['final_equity']:>21.2f} USDT | {bt_v3['final_equity']:>21.2f} USDT")
        print(f"{'2. Tỷ suất lợi nhuận ròng sau phí (%)':<44} | {bt_v2['net_return_pct']:>+25.2f}% | {bt_v3['net_return_pct']:>+25.2f}%")
        print(f"{'3. Tổng số lệnh đã vào (Lọc nhiễu)':<44} | {bt_v2['total_trades']:>20} lệnh | {bt_v3['total_trades']:>20} lệnh")
        print(f"{'4. Tỷ lệ thắng (Win Rate %)':<44} | {bt_v2['win_rate_pct']:>25.2f}% | {bt_v3['win_rate_pct']:>25.2f}%")
        print(f"{'5. Hệ số Lãi/Lỗ (Profit Factor > 1.3 là tốt)':<44} | {bt_v2['profit_factor']:>26.2f} | {bt_v3['profit_factor']:>26.2f}")
        print(f"{'6. Thời gian giữ lệnh trung bình':<44} | {bt_v2['avg_hold_hours']:>22.1f} giờ | {bt_v3['avg_hold_hours']:>22.1f} giờ")
        print(f"{'7. Số lần kích hoạt Nghỉ lấy nhịp (Cooldown)':<44} | {'0 lần':>26} | {str(bt_v3['streak_pauses_triggered']) + ' lần':>26}")
        print(f"{'8. Sụt vốn lịch sử (Historical Max Drawdown)':<44} | {bt_v2['max_drawdown_pct']:>25.2f}% | {bt_v3['max_drawdown_pct']:>25.2f}%")
        print("-" * 106)
        print(" KẾT QUẢ THỬ LỬA 10,000 KỊCH BẢN MONTE CARLO (ĐO ĐỘ BỀN GIỮ VỐN TRƯỚC KHI CHẠY TIỀN THẬT):")
        print("-" * 106)
        if mc_v2.get("valid") and mc_v3.get("valid"):
            print(f"{'• Lợi nhuận kỳ vọng trung vị (Median Return)':<44} | {mc_v2['median_return_pct']:>+25.2f}% | {mc_v3['median_return_pct']:>+25.2f}%")
            print(f"{'• Kịch bản xui top 5% (5th Pct Return)':<44} | {mc_v2['p05_return_pct']:>+25.2f}% | {mc_v3['p05_return_pct']:>+25.2f}%")
            print(f"{'• Max Drawdown trung vị (Median MaxDD)':<44} | {mc_v2['median_max_dd_pct']:>25.2f}% | {mc_v3['median_max_dd_pct']:>25.2f}%")
            print(f"{'• Max Drawdown XẤU TOP 5% (95th Pct MaxDD)':<44} | {mc_v2['p95_max_dd_pct']:>25.2f}% | {mc_v3['p95_max_dd_pct']:>25.2f}%")
            print(f"{'• Max Drawdown CỰC ĐOAN 1% (99th Pct MaxDD)':<44} | {mc_v2['p99_max_dd_pct']:>25.2f}% | {mc_v3['p99_max_dd_pct']:>25.2f}%")
            print(f"{'• Chuỗi thua liên tiếp xấu top 5%':<44} | {str(mc_v2['p95_losing_streak']) + ' lệnh':>26} | {str(mc_v3['p95_losing_streak']) + ' lệnh':>26}")
            print(f"{'• Xác suất sụt tài khoản vượt quá 15%':<44} | {mc_v2['prob_dd_gt_15_pct']:>25.2f}% | {mc_v3['prob_dd_gt_15_pct']:>25.2f}%")
            print(f"{'• Xác suất vi phạm trần 20% Patrick Nill':<44} | {mc_v2['prob_dd_gt_20_pct']:>25.2f}% | {mc_v3['prob_dd_gt_20_pct']:>25.2f}%")
            print(f"{'• Nguy cơ cháy/mất 50% tài khoản (Ruin 50%)':<44} | {mc_v2['risk_of_ruin_50pct']:>25.2f}% | {mc_v3['risk_of_ruin_50pct']:>25.2f}%")
        else:
            print(f"  Lưu ý Monte Carlo: v2={mc_v2.get('reason', 'OK')} | v3={mc_v3.get('reason', 'OK')}")
    else:
        print(f"• Vốn cuối kỳ v3 : {bt_v3['final_equity']:.2f} USDT ({bt_v3['net_return_pct']:+.2f}%)")
        print(f"• Tổng số lệnh   : {bt_v3['total_trades']} lệnh | Win Rate: {bt_v3['win_rate_pct']:.2f}% | Profit Factor: {bt_v3['profit_factor']:.2f}")
        print(f"• MaxDD lịch sử  : {bt_v3['max_drawdown_pct']:.2f}% | Nghỉ lấy nhịp kích hoạt: {bt_v3['streak_pauses_triggered']} lần")
        if mc_v3.get("valid"):
            print(
                f"• Monte Carlo 10k: Median Return = {mc_v3['median_return_pct']:+.2f}% | "
                f"95% Worst-Case MaxDD = {mc_v3['p95_max_dd_pct']:.2f}% | 99% Tail MaxDD = {mc_v3['p99_max_dd_pct']:.2f}%"
            )

    print("-" * 106)
    if mc_v3.get("valid"):
        print(f" >>> KẾT LUẬN ĐỘ AN TOÀN CHO VERSION 3: {mc_v3['verdict']}")

    # Thống kê Top tài sản đóng góp trên v3
    if bt_v3["trades"]:
        by_sym: dict[str, list[float]] = {}
        for tr in bt_v3["trades"]:
            by_sym.setdefault(tr.symbol.split("/")[0], []).append(tr.net_pnl_usdt)
        ranked_syms = sorted(by_sym.items(), key=lambda kv: sum(kv[1]), reverse=True)
        summary_parts = [
            f"{sym}: {len(pnls)} lệnh ({sum(pnls):+.2f}$)" for sym, pnls in ranked_syms[:6]
        ]
        print(f"• Phân bổ lệnh theo mã (Top v3): {' | '.join(summary_parts)}")
    print("=" * 106 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Công cụ Backtest Lịch sử + Giả lập 10,000 kịch bản Monte Carlo (So sánh Bot v2 vs v3)"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Số ngày lịch sử kiểm định trên Binance Mainnet (mặc định: 90 ngày)",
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
        help="Ghi đè mức rủi ro tối đa mỗi lệnh của v3 (vd: 0.010 = 1.0%% ví, 0.015 = 1.5%% ví)",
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
        help="Chỉ chạy kiểm định cho v3 (bỏ qua cột đối chiếu v2)",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Tải mới lại toàn bộ nến lịch sử từ Binance thay vì đọc từ cache",
    )
    args = parser.parse_args()

    cfg = MultiBotV3Config.from_env()
    if args.risk_pct is not None:
        cfg.risk_per_trade_pct = float(args.risk_pct)

    t_start = time.time()
    mgr = HistoricalDataManager()
    data_bundle, markets_meta = mgr.load_or_fetch_dataset(
        watchlist=cfg.watchlist,
        ltf=cfg.timeframe,
        htf=cfg.htf_timeframe,
        days=args.days,
        warmup_days=12,
        refresh=args.refresh_data,
    )

    print("• Đang tiền xử lý mảng chỉ báo định lượng (EMA, RSI, ATR, ADX, CHOP, EWMA Vol, Volume Profile)...")
    prepared_map = {
        sym: PreparedSymbolArrays(sym, bundle["ltf"], bundle["htf"], markets_meta[sym], cfg)
        for sym, bundle in data_bundle.items()
    }

    bt_v2 = None
    mc_v2 = None
    if not args.v3_only:
        print("• Đang chạy Backtest + Monte Carlo cho cấu hình BOT v2 (Cũ)...")
        bt_v2 = run_portfolio_backtest(
            prepared_map, cfg, version="v2", initial_capital=args.capital, eval_days=args.days
        )
        mc_v2 = run_monte_carlo_simulation(
            bt_v2["trades"], initial_capital=args.capital, num_simulations=args.sims
        )

    print("• Đang chạy Backtest + Monte Carlo cho cấu hình BOT v3 (Quant + PBD Mới)...")
    bt_v3 = run_portfolio_backtest(
        prepared_map, cfg, version="v3", initial_capital=args.capital, eval_days=args.days
    )
    mc_v3 = run_monte_carlo_simulation(
        bt_v3["trades"], initial_capital=args.capital, num_simulations=args.sims
    )

    print_comparison_report(args.days, args.capital, cfg, bt_v2, mc_v2, bt_v3, mc_v3)
    print(f"(Hoàn tất toàn bộ quy trình kiểm định trong {time.time() - t_start:.1f} giây)")


if __name__ == "__main__":
    main()
