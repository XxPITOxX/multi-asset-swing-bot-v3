"""
Luật vào lệnh DUY NHẤT của chiến lược Swing (v3). Phân công mã cho chiến lược nằm ở `strategies/`.

`decide_signal()` được dùng chung bởi cả bot chạy thật (`evaluate_asset_strategy`) lẫn backtest
(`backtest_montecarlo.evaluate_bar_signal`). Muốn đổi luật vào lệnh thì chỉ sửa ở đây: live và backtest
không bao giờ được chấm điểm khác nhau.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config import MultiBotV3Config, classify_asset_category
from indicators import compute_volume_profile_arrays, enrich_indicators


# Số nến tối thiểu trước khi được phép ra tín hiệu (áp dụng như nhau cho live và backtest)
MIN_LTF_BARS = 55
MIN_HTF_BARS = 25


@dataclass
class AssetSignalPlan:
    symbol: str
    asset_group: str
    action: str          # "LONG", "SHORT", or "HOLD"
    score: float         # 0.0 - 100.0
    reason: str
    htf_bias: str        # "BULLISH", "BEARISH", or "NEUTRAL"
    market_regime: str   # "TRENDING", "TRANSITION", "SIDEWAYS", "HIGH_VOL_SHOCK", "PAUSED"
    vol_scale_factor: float  # 0.35 - 1.00 (Hệ số tự co khối lượng theo EWMA/GARCH Vol)
    vp_zone: str         # "ABOVE_VAH", "UPPER_VA", "LOWER_VA", "BELOW_VAL", "UNKNOWN"
    entry_price: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    sl_pct_actual: float
    tp1_pct_actual: float
    tp2_pct_actual: float
    metrics: dict
    strategy: str = "swing"
    exit_mode: str = "tp"    # "tp" = TP1/TP2 cố định, "trail" = không TP, SL bám giá
    signal_bar_ts: int = 0


def _timeframe_to_minutes(tf: str) -> float:
    s = tf.strip().lower()
    if s.endswith("m"):
        return float(s[:-1])
    if s.endswith("h"):
        return float(s[:-1]) * 60.0
    if s.endswith("d"):
        return float(s[:-1]) * 1440.0
    return 60.0


def calculate_sl_tp_levels(
    side: str, entry_price: float, atr_value: float, cfg: MultiBotV3Config
) -> tuple[float, float, float, float, float, float]:
    if cfg.use_atr_dynamic_sl_tp and atr_value > 0 and entry_price > 0:
        atr_pct = atr_value / entry_price
        sl_pct = min(max(cfg.sl_atr_mult * atr_pct, cfg.sl_min_pct), cfg.sl_max_pct)
        tp1_pct = min(max(cfg.tp1_atr_mult * atr_pct, cfg.tp1_min_pct), cfg.tp1_max_pct)
        tp2_pct = min(max(cfg.tp2_atr_mult * atr_pct, cfg.tp2_min_pct), cfg.tp2_max_pct)
    else:
        sl_pct = cfg.sl_pct
        tp1_pct = cfg.tp1_pct
        tp2_pct = cfg.tp2_pct

    if side.upper() == "LONG":
        sl_price = entry_price * (1.0 - sl_pct)
        tp1_price = entry_price * (1.0 + tp1_pct)
        tp2_price = entry_price * (1.0 + tp2_pct)
    else:
        sl_price = entry_price * (1.0 + sl_pct)
        tp1_price = entry_price * (1.0 - tp1_pct)
        tp2_price = entry_price * (1.0 - tp2_pct)

    return sl_price, tp1_price, tp2_price, sl_pct, tp1_pct, tp2_pct


def compute_vol_scale_factor(
    ewma_vol_ratio: float,
    atr_spike_ratio: float,
    htf_ewma_vol_ratio: float,
    cfg: MultiBotV3Config,
) -> tuple[float, float]:
    """
    [Nâng cấp 1 - GARCH/EWMA Volatility Scaling]:
    Đo "nhiệt độ biến động" tổng hợp từ EWMA conditional volatility và ATR spike.
    Khi vol_heat vượt ngưỡng êm (mặc định 1.25x), tự động bóp nhỏ khối lượng lệnh theo hàm mũ mượt
    về tối thiểu `vol_scale_min_factor` (mặc định 0.35 = 35% size) trước khi Chốt 5 ngắt mạch hoàn toàn.
    """
    vol_heat = max(
        float(ewma_vol_ratio or 1.0),
        float(atr_spike_ratio or 1.0),
        float(htf_ewma_vol_ratio or 1.0) * 0.85,
    )
    if not cfg.enable_vol_scaling or vol_heat <= cfg.vol_scale_start_ratio:
        return 1.0, round(vol_heat, 2)

    raw_scale = (cfg.vol_scale_start_ratio / max(vol_heat, 1e-6)) ** 1.15
    clamped = min(1.0, max(cfg.vol_scale_min_factor, raw_scale))
    return round(clamped, 3), round(vol_heat, 2)


def compute_dynamic_structure_bonus(
    ltf_ker: float, htf_ker: float, ltf_body_cleanliness: float
) -> float:
    """
    Chấm điểm độ mượt cấu trúc sóng ĐỘNG (2.0 - 10.0 điểm) hoàn toàn khách quan từ dữ liệu nến hiện tại:
    - Kết hợp 60% Kaufman Efficiency Ratio khung lớn (4H) + 40% khung vào lệnh (1H).
    - Cộng thưởng độ đặc thân nến (ít râu quét SL hai đầu).
    -> Không thiên vị bất kỳ tên mã nào (BTC, XAU hay cổ phiếu mới thêm đều bình đẳng 100%).
    """
    blended_ker = 0.60 * float(htf_ker) + 0.40 * float(ltf_ker)
    ker_pts = min(5.5, max(0.0, blended_ker * 13.5))
    clean_pts = min(2.5, max(0.0, (float(ltf_body_cleanliness) - 0.25) * 6.0))
    return round(min(10.0, max(2.0, 2.0 + ker_pts + clean_pts)), 2)


def classify_market_regime(
    htf_bias: str, htf_adx: float, htf_chop: float, ltf_chop: float, cb_tripped: bool, cfg: MultiBotV3Config
) -> str:
    """
    [Nâng cấp 2 - Market Regime Filter]:
    - HIGH_VOL_SHOCK : Biến động cực đoan -> đứng ngoài.
    - SIDEWAYS       : Đi ngang nhiễu (CHOP cao hoặc ADX yếu) -> đứng ngoài.
    - TRANSITION     : Chuyển pha -> CẤM EMA Crossover, chỉ cho phép Pullback.
    - TRENDING       : Xu hướng rõ -> được dùng Slot thứ 3 khi đủ điểm.
    """
    if cb_tripped:
        return "HIGH_VOL_SHOCK"
    if not cfg.enable_regime_filter:
        return "TRENDING" if htf_bias != "NEUTRAL" else "SIDEWAYS"
    if htf_bias == "NEUTRAL":
        return "SIDEWAYS"
    if htf_chop > cfg.regime_max_chop_sideways or ltf_chop > cfg.regime_max_chop_ltf:
        return "SIDEWAYS"
    if htf_adx < cfg.regime_min_adx_transition:
        return "SIDEWAYS"
    if htf_adx >= cfg.regime_min_adx_trend and htf_chop <= cfg.regime_max_chop_trend:
        return "TRENDING"
    return "TRANSITION"


class SymbolArrays:
    """Mảng NumPy nhân quả của 1 mã. CHỈ được nạp nến ĐÃ ĐÓNG."""

    def __init__(self, ltf_closed: pd.DataFrame, htf_closed: pd.DataFrame, ewma_lambda: float):
        ltf = enrich_indicators(ltf_closed, ewma_lambda=ewma_lambda)
        htf = enrich_indicators(htf_closed, ewma_lambda=ewma_lambda)

        def col(df: pd.DataFrame, name: str, nan: Optional[float] = None) -> np.ndarray:
            arr = df[name].to_numpy(dtype=float)
            return arr if nan is None else np.nan_to_num(arr, nan=nan)

        self.ltf_ts = ltf["timestamp"].to_numpy(dtype=np.int64)
        for name in ("open", "high", "low", "close", "volume", "ema20", "ema50", "rsi", "atr", "macd_hist"):
            setattr(self, name, col(ltf, name))
        self.ltf_chop = col(ltf, "chop", 50.0)
        self.ltf_ker = col(ltf, "ker", 0.25)
        self.ltf_clean = col(ltf, "body_cleanliness", 0.45)
        self.vol_ratio = col(ltf, "vol_ratio", 1.0)
        self.ewma_vol_ratio = col(ltf, "ewma_vol_ratio", 1.0)
        self.atr_spike_ratio = col(ltf, "atr_spike_ratio", 1.0)
        self.atr_pct = col(ltf, "atr_pct", 0.0)
        self.candle_range_pct = col(ltf, "candle_range_pct", 0.0)

        self.htf_ts = htf["timestamp"].to_numpy(dtype=np.int64)
        for name in ("close", "ema20", "ema50", "ema200", "rsi"):
            setattr(self, f"h_{name}", col(htf, name))
        self.h_adx = col(htf, "adx", 20.0)
        self.h_plus_di = col(htf, "plus_di", 20.0)
        self.h_minus_di = col(htf, "minus_di", 20.0)
        self.h_chop = col(htf, "chop", 50.0)
        self.h_ker = col(htf, "ker", 0.25)
        self.h_ewma_vol_ratio = col(htf, "ewma_vol_ratio", 1.0)


@dataclass
class SignalDecision:
    action: str = "HOLD"
    score: float = 0.0
    reason: str = ""
    htf_bias: str = "NEUTRAL"
    market_regime: str = "SIDEWAYS"
    vol_scale_factor: float = 1.0
    vol_heat: float = 1.0
    structure_bonus: float = 2.0
    sl_price: float = 0.0
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    sl_pct: float = 0.0
    tp1_pct: float = 0.0
    tp2_pct: float = 0.0
    has_pbd: bool = False
    cb_reasons: list = field(default_factory=list)


def _htf_bias(a: SymbolArrays, h: int, cfg: MultiBotV3Config) -> str:
    close, e20, e50 = a.h_close[h], a.h_ema20[h], a.h_ema50[h]
    bull = close > e50 and e20 >= e50 * 0.998
    bear = close < e50 and e20 <= e50 * 1.002
    if cfg.require_htf_macro_alignment:
        slope_ref = a.h_ema50[max(0, h - 2)]
        bull = bull and close > a.h_ema200[h] and a.h_plus_di[h] > a.h_minus_di[h] and e50 >= slope_ref
        bear = bear and close < a.h_ema200[h] and a.h_minus_di[h] > a.h_plus_di[h] and e50 <= slope_ref
    if bull and not bear:
        return "BULLISH"
    if bear and not bull:
        return "BEARISH"
    return "NEUTRAL"


def _circuit_breaker_reasons(a: SymbolArrays, i: int, price: float, cfg: MultiBotV3Config) -> list[str]:
    if not cfg.enable_circuit_breaker:
        return []
    w = slice(max(0, i - 3), i + 1)
    max_range = float(a.candle_range_pct[w].max())
    w_high = max(float(a.high[w].max()), price)
    w_low = min(float(a.low[w].min()), price)
    swing = (w_high - w_low) / max(w_low, 1e-10)
    reasons = []
    if a.atr_spike_ratio[i] > cfg.cb_max_atr_spike_ratio:
        reasons.append(f"ATR vọt {a.atr_spike_ratio[i]:.2f}x")
    if max_range > cfg.cb_max_candle_range_pct:
        reasons.append(f"Nến {cfg.timeframe} giật {max_range*100:.2f}%")
    if swing > cfg.cb_max_1h_swing_pct:
        reasons.append(f"Biên độ 4 nến {swing*100:.2f}%")
    if a.atr_pct[i] > cfg.cb_max_atr_pct:
        reasons.append(f"ATR/Giá {a.atr_pct[i]*100:.2f}%")
    return reasons


def _impulse_reject_reason(a: SymbolArrays, i: int, sign: int, price: float, cfg: MultiBotV3Config) -> str:
    """
    Luật Anti-Impulse: không đuổi theo cú giật đầu tiên. Xét CẢ giá đóng nến lẫn giá sắp vào lệnh,
    nên nếu giá chạy xa trong lúc chờ quét thì kèo cũng bị loại.
    """
    atr = max(a.atr[i], 1e-10)
    ref = sign * max(sign * a.close[i], sign * price)
    ext = sign * (ref - a.ema20[i]) / atr
    if ext > cfg.max_impulse_ext_atr:
        return f"Giá rướn quá xa EMA20 ({ext:.2f} ATR > {cfg.max_impulse_ext_atr} ATR) -> Tránh mua/bán đuổi"
    move3 = sign * (ref - a.close[max(0, i - 3)]) / atr
    if move3 > cfg.max_3bar_impulse_atr:
        return f"Vừa có cú giật 3 nến ({move3:.2f} ATR) -> Chờ tích lũy mới vào"
    return ""


def _has_push_then_base(a: SymbolArrays, i: int, sign: int) -> bool:
    """Nhịp đẩy ĐÚNG HƯỚNG lệnh rồi nghỉ trong biên hẹp trên nền EMA50."""
    if i < 17:
        return False
    atr = max(a.atr[i], 1e-10)
    imp_h, imp_l = a.high[i - 15 : i - 4], a.low[i - 15 : i - 4]
    con_h, con_l = float(a.high[i - 5 : i].max()), float(a.low[i - 5 : i].min())
    push = (float(imp_h.max()) - float(imp_l.min())) / atr
    directional = sign * (int(imp_h.argmax()) - int(imp_l.argmin())) > 0
    held = con_l >= a.ema50[i] * 0.996 if sign > 0 else con_h <= a.ema50[i] * 1.004
    return bool(push >= 2.2 and directional and (con_h - con_l) / atr <= 2.6 and held)


def _volume_profile_check(
    a: SymbolArrays, i: int, sign: int, price: float, sl_price: float, vp: dict, cfg: MultiBotV3Config
) -> tuple[str, float]:
    """Trả về `(lý_do_loại, điểm_thưởng)`. Chặn LONG sát dưới VAH / SHORT sát trên VAL khi chưa phá vỡ."""
    if not cfg.enable_volume_profile or not vp.get("valid", False):
        return "", 7.5
    atr = max(a.atr[i], 1e-10)
    sl_dist = max(abs(price - sl_price), 1e-10)
    poc, vah, val = float(vp["poc"]), float(vp["vah"]), float(vp["val"])
    ahead, behind = (vah, val) if sign > 0 else (val, vah)
    ahead_name = "kháng cự VAH" if sign > 0 else "hỗ trợ VAL"
    probe = a.low[i] if sign > 0 else a.high[i]
    near_poc = abs(probe - poc) <= 0.45 * atr

    room_r = sign * (ahead - price) / sl_dist
    if room_r > 0 and room_r < cfg.vp_min_room_to_boundary_r and not (near_poc and sign * (a.close[i] - poc) > 0):
        return (
            f"Sát {ahead_name} tuần ({ahead:.2f}), dư địa chỉ {room_r:.2f}R (< {cfg.vp_min_room_to_boundary_r}R)",
            0.0,
        )
    retest_edge = room_r <= 0 and sign * (probe - ahead) <= 0.55 * atr
    if retest_edge or near_poc or abs(probe - behind) <= 0.60 * atr:
        return "", 13.0
    if sign * (price - behind) >= 0 and sign * (poc - price) >= 0:
        return "", 10.5
    return "", 7.5


def _opportunity_score(
    a: SymbolArrays,
    i: int,
    h: int,
    sign: int,
    regime: str,
    is_crossover: bool,
    has_pbd: bool,
    vp_bonus: float,
    structure_bonus: float,
    vol_heat: float,
) -> float:
    """
    Thang điểm 0 - 100, không thiên vị tên mã:
    1. Xu hướng HTF & Regime: 0-28 | 2. Điểm vào & thân nến: 0-24 | 3. Volume Profile: 0-13
    4. MACD & Volume: 0-15         | 5. RSI & độ êm biến động: 0-10 | 6. Độ mượt KER: 2-10
    """
    score = 17.0 if regime == "TRENDING" else 12.0
    if sign * (a.h_ema20[h] - a.h_ema20[h - 1]) > 0:
        score += 5.0
    ema_gap = max(0.0, sign * (a.h_ema20[h] - a.h_ema50[h]) / max(a.h_ema50[h], 1e-10))
    score += min(6.0, ema_gap * 250.0 + min(3.0, max(0.0, (a.h_adx[h] - 18.0) * 0.2)))

    score += 13.5 if is_crossover else 16.0
    body_ratio = abs(a.close[i] - a.open[i]) / max(a.high[i] - a.low[i], 1e-10)
    score += min(5.0, body_ratio * 6.8)
    if has_pbd:
        score += 3.0

    score += min(13.0, max(0.0, vp_bonus))

    macd, macd_prev = sign * a.macd_hist[i], sign * a.macd_hist[i - 1]
    if macd > macd_prev:
        score += 8.0 if macd > 0 else 5.0
    score += min(7.0, max(1.5, a.vol_ratio[i] * 4.8))

    score += max(1.0, 6.5 - abs(a.rsi[i] - (50.0 + 3.0 * sign)) * 0.35)
    score += 3.5 if 0.65 <= vol_heat <= 1.25 else (2.0 if vol_heat <= 1.65 else 0.5)

    score += min(10.0, max(2.0, structure_bonus))
    return round(float(min(100.0, max(0.0, score))), 1)


def _readiness_score(a: SymbolArrays, i: int, bias: str, regime: str, structure_bonus: float) -> float:
    """Điểm theo dõi (0 - 49đ) cho các mã đang HOLD."""
    if regime in ("HIGH_VOL_SHOCK", "PAUSED"):
        return 0.0
    if regime == "SIDEWAYS":
        return round(min(22.0, structure_bonus * 1.6), 1)
    readiness = structure_bonus * 1.5 + (15.0 if regime == "TRENDING" else 10.0)
    if bias == "BULLISH" and a.ema20[i] > a.ema50[i] and 42 <= a.rsi[i] <= 68:
        readiness += 12.0
    elif bias == "BEARISH" and a.ema20[i] < a.ema50[i] and 32 <= a.rsi[i] <= 58:
        readiness += 12.0
    return round(min(49.0, readiness), 1)


def decide_signal(
    a: SymbolArrays,
    i: int,
    h: int,
    price: float,
    cfg: MultiBotV3Config,
    vp: Optional[dict] = None,
) -> SignalDecision:
    """
    Ra quyết định tại nến LTF đã đóng `i` và nến HTF đã đóng `h`, với giá vào lệnh dự kiến `price`.
    Đây là nơi duy nhất chứa luật vào lệnh của v3.
    """
    d = SignalDecision()
    d.htf_bias = _htf_bias(a, h, cfg)
    d.structure_bonus = compute_dynamic_structure_bonus(a.ltf_ker[i], a.h_ker[h], a.ltf_clean[i])
    d.vol_scale_factor, d.vol_heat = compute_vol_scale_factor(
        a.ewma_vol_ratio[i], a.atr_spike_ratio[i], a.h_ewma_vol_ratio[h], cfg
    )
    d.cb_reasons = _circuit_breaker_reasons(a, i, price, cfg)
    d.market_regime = classify_market_regime(
        d.htf_bias, a.h_adx[h], a.h_chop[h], a.ltf_chop[i], bool(d.cb_reasons), cfg
    )

    sign = -1 if d.htf_bias == "BEARISH" else 1
    side = "LONG" if sign > 0 else "SHORT"
    d.sl_price, d.tp1_price, d.tp2_price, d.sl_pct, d.tp1_pct, d.tp2_pct = calculate_sl_tp_levels(
        side, price, a.atr[i], cfg
    )
    d.score = _readiness_score(a, i, d.htf_bias, d.market_regime, d.structure_bonus)

    if d.cb_reasons:
        d.vol_scale_factor = 0.0
        d.reason = f"[CHỐT 5 NGẮT MẠCH] {', '.join(d.cb_reasons)}"
        return d
    if d.market_regime == "SIDEWAYS":
        d.reason = (
            f"[LỌC REGIME: SIDEWAYS] Đứng ngoài tránh nhiễu "
            f"({cfg.htf_timeframe.upper()} ADX={a.h_adx[h]:.1f}, CHOP={a.h_chop[h]:.1f})"
        )
        return d

    # Viết 1 lần cho cả LONG (sign=+1) và SHORT (sign=-1)
    gap, gap_prev = sign * (a.ema20[i] - a.ema50[i]), sign * (a.ema20[i - 1] - a.ema50[i - 1])
    is_cross = d.market_regime == "TRENDING" and gap_prev <= 0 < gap
    probe = a.low[i] if sign > 0 else a.high[i]
    is_pullback = (
        gap > 0
        and sign * (probe - a.ema20[i]) <= 0.35 * a.atr[i]
        and sign * (a.close[i] - a.ema20[i]) > 0
        and sign * (a.close[i] - a.open[i]) > 0
    )
    macd, macd_prev = sign * a.macd_hist[i], sign * a.macd_hist[i - 1]
    rsi_ok = 44.0 <= a.rsi[i] <= 66.0 if sign > 0 else 34.0 <= a.rsi[i] <= 56.0
    if not (rsi_ok and (macd > 0 or macd > macd_prev) and (is_cross or is_pullback)):
        d.reason = f"Chờ setup ({d.market_regime} | {cfg.htf_timeframe.upper()}={d.htf_bias}, ADX={a.h_adx[h]:.1f})"
        return d

    reject = _impulse_reject_reason(a, i, sign, price, cfg)
    vp_bonus = 0.0
    if not reject:
        if vp is None:
            vp = compute_volume_profile_arrays(
                a.low, a.high, a.volume, i, price, cfg.vp_lookback_bars, cfg.vp_num_bins, cfg.vp_value_area_pct
            )
        reject, vp_bonus = _volume_profile_check(a, i, sign, price, d.sl_price, vp, cfg)
    if reject:
        d.reason = f"[LỌC CẤU TRÚC PBD/VP] {reject}"
        return d

    d.has_pbd = _has_push_then_base(a, i, sign)
    d.score = _opportunity_score(
        a, i, h, sign, d.market_regime, is_cross, d.has_pbd, vp_bonus, d.structure_bonus, d.vol_heat
    )
    if d.score < cfg.min_signal_score:
        d.reason = f"Có form {side} ({d.market_regime}) nhưng Score ({d.score}) < ngưỡng {cfg.min_signal_score}"
        return d

    d.action = side
    setup = "EMA20 cắt EMA50" if is_cross else f"Pullback EMA20{' [PBD]' if d.has_pbd else ''}"
    d.reason = (
        f"{cfg.htf_timeframe.upper()} {'BULL' if sign > 0 else 'BEAR'} ({d.market_regime}) + {cfg.timeframe} {setup} | "
        f"VP={vp.get('price_zone', 'UNKNOWN')} (POC={vp['poc']:.2f}) | VolScale={d.vol_scale_factor*100:.0f}%"
    )
    return d


def keep_closed_bars(df: pd.DataFrame, timeframe: str, now_ms: int) -> pd.DataFrame:
    """Chỉ giữ nến đã đóng thật (không giả định nến cuối cùng luôn là nến đang chạy)."""
    tf_ms = int(_timeframe_to_minutes(timeframe) * 60_000)
    return df[df["timestamp"] + tf_ms <= now_ms].reset_index(drop=True)


def evaluate_asset_strategy(
    symbol: str,
    df_ltf_raw: pd.DataFrame,
    df_htf_raw: pd.DataFrame,
    live_price: float,
    cfg: MultiBotV3Config,
    underlying_type: str = "",
    now_ms: Optional[int] = None,
) -> AssetSignalPlan:
    """Lớp vỏ cho bot chạy thật: chuẩn bị dữ liệu, gọi `decide_signal()`, rồi thêm các chốt chỉ có ở live."""
    now_ms = int(now_ms if now_ms is not None else pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    ltf = keep_closed_bars(df_ltf_raw, cfg.timeframe, now_ms)
    htf = keep_closed_bars(df_htf_raw, cfg.htf_timeframe, now_ms)
    if len(ltf) < MIN_LTF_BARS + 1 or len(htf) < MIN_HTF_BARS + 1:
        raise ValueError(f"Chưa đủ lịch sử nến ({len(ltf)} {cfg.timeframe}, {len(htf)} {cfg.htf_timeframe})")

    a = SymbolArrays(ltf, htf, cfg.ewma_lambda)
    i, h = len(ltf) - 1, len(htf) - 1
    price = live_price if live_price > 0 else float(a.close[i])
    vp = compute_volume_profile_arrays(
        a.low, a.high, a.volume, i, price, cfg.vp_lookback_bars, cfg.vp_num_bins, cfg.vp_value_area_pct
    )
    d = decide_signal(a, i, h, price, cfg, vp=vp)

    ltf_minutes = _timeframe_to_minutes(cfg.timeframe)
    signal_age_min = (now_ms - int(a.ltf_ts[i])) / 60_000.0 - ltf_minutes
    paused = float(a.volume[i - 2 : i + 1].sum()) <= 0 or signal_age_min > ltf_minutes * 3.0
    if paused:
        d.action, d.score, d.market_regime = "HOLD", 0.0, "PAUSED"
        d.reason = "Phiên tạm nghỉ hoặc không có thanh khoản mới"
    elif d.action != "HOLD" and signal_age_min > cfg.max_signal_age_minutes:
        d.action = "HOLD"
        d.reason = (
            f"[TÍN HIỆU CŨ] Nến đóng đã {signal_age_min:.0f} phút (> {cfg.max_signal_age_minutes:.0f}) "
            f"-> Không vào trễ, chờ nến mới"
        )

    px_digits = 4 if price < 10 else 2
    metrics = {
        "live_price": round(price, px_digits),
        "ltf_close": round(float(a.close[i]), px_digits),
        "ltf_ema20": round(float(a.ema20[i]), px_digits),
        "ltf_ema50": round(float(a.ema50[i]), px_digits),
        "ltf_rsi": round(float(a.rsi[i]), 1),
        "ltf_atr": float(a.atr[i]),
        "ltf_macd_hist": round(float(a.macd_hist[i]), 4),
        "htf_adx": round(float(a.h_adx[h]), 1),
        "htf_chop": round(float(a.h_chop[h]), 1),
        "structure_ker_score": d.structure_bonus,
        "vol_heat": d.vol_heat,
        "vp_poc": round(float(vp["poc"]), px_digits),
        "vp_vah": round(float(vp["vah"]), px_digits),
        "vp_val": round(float(vp["val"]), px_digits),
        "signal_age_min": round(signal_age_min, 1),
        "cb_reasons": d.cb_reasons,
    }
    return AssetSignalPlan(
        symbol=symbol,
        asset_group=classify_asset_category(symbol, underlying_type),
        action=d.action,
        score=d.score,
        reason=d.reason,
        htf_bias=d.htf_bias,
        market_regime=d.market_regime,
        vol_scale_factor=d.vol_scale_factor,
        vp_zone=str(vp.get("price_zone") or "UNKNOWN"),
        entry_price=price,
        sl_price=d.sl_price,
        tp1_price=d.tp1_price,
        tp2_price=d.tp2_price,
        sl_pct_actual=d.sl_pct,
        tp1_pct_actual=d.tp1_pct,
        tp2_pct_actual=d.tp2_pct,
        metrics=metrics,
        signal_bar_ts=int(a.ltf_ts[i]),
    )
