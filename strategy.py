from dataclasses import dataclass
import pandas as pd
from config import MultiBotV3Config, classify_asset_category
from indicators import compute_volume_profile, enrich_indicators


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


def classify_market_regime(
    htf_bias: str,
    h: pd.Series,
    ltf_chop: float,
    cb_tripped: bool,
    cfg: MultiBotV3Config,
) -> str:
    """
    [Nâng cấp 2 - Market Regime Filter]:
    Phân loại thị trường thành 4 trạng thái rõ ràng để tránh bị "tát hai đầu" (whipsaw) khi đi ngang:
    - HIGH_VOL_SHOCK : Biến động cực đoan / Bão tin tức -> Ngắt mạch đứng ngoài 100%.
    - SIDEWAYS       : Đi ngang nhiễu (CHOP 1H/15m cao hoặc ADX yếu & EMA phẳng) -> Đứng ngoài 100%.
    - TRANSITION     : Chuyển pha / Tích lũy P/B -> CẤM đánh EMA Crossover, chỉ cho phép Pullback chuẩn.
    - TRENDING       : Xu hướng rõ (ADX >= 22 & CHOP thấp) -> Mở khóa khả năng dùng Slot thứ 3 khi Score >= 84.
    """
    if cb_tripped:
        return "HIGH_VOL_SHOCK"

    if not cfg.enable_regime_filter:
        return "TRENDING" if htf_bias != "NEUTRAL" else "SIDEWAYS"

    if htf_bias == "NEUTRAL":
        return "SIDEWAYS"

    htf_adx = float(h["adx"]) if pd.notna(h["adx"]) else 20.0
    htf_chop = float(h["chop"]) if pd.notna(h["chop"]) else 50.0
    ema_gap_pct = abs(float(h["ema20"] - h["ema50"])) / max(float(h["ema50"]), 1e-10)

    if htf_chop > cfg.regime_max_chop_sideways or ltf_chop > cfg.regime_max_chop_ltf:
        return "SIDEWAYS"
    if htf_adx < cfg.regime_min_adx_transition:
        return "SIDEWAYS"
    if htf_adx >= cfg.regime_min_adx_trend and htf_chop <= cfg.regime_max_chop_trend:
        return "TRENDING"
    return "TRANSITION"


def evaluate_patrick_nill_structure(
    side: str,
    df_ltf: pd.DataFrame,
    c: pd.Series,
    entry_ref: float,
    sl_price: float,
    atr_val: float,
    vp: dict,
    cfg: MultiBotV3Config,
) -> tuple[bool, str, float, bool]:
    """
    [Nâng cấp 3 - Patrick Nill PBD & Rolling Volume Profile]:
    Trả về `(allowed, reject_reason, vp_and_pbd_bonus, has_pbd_consolidation)`:
    1. Chặn mua/bán đuổi ngay sau cây nến giật mạnh (Anti-Impulse Chasing).
    2. Nhận diện cấu trúc P/B: Đã có nhịp đẩy trước đó và vừa nghỉ tích lũy biên hẹp trên nền EMA.
    3. Kiểm tra Volume Profile (VAH / POC / VAL):
       - Chặn LONG nếu ngay sát trên đầu (< 0.85R) là trần kháng cự VAH dày mà chưa breakout.
       - Chặn SHORT nếu ngay sát dưới chân (< 0.85R) là sàn hỗ trợ VAL dày mà chưa breakdown.
       - Cộng điểm thưởng cao nếu điểm vào tựa lưng vào VAL/POC hoặc Breakout-Retest mép VAH/VAL.
    """
    safe_atr = max(atr_val, 1e-10)
    sl_dist = max(abs(entry_ref - sl_price), 1e-10)

    # 1. Luật Anti-Impulse: Không bao giờ nhảy vào đuổi theo cú giật đầu tiên
    if side == "LONG":
        ema20_ext_atr = (float(c["close"]) - float(c["ema20"])) / safe_atr
        ref_bar_idx = -5 if len(df_ltf) >= 5 else 0
        bar3_move_atr = (float(c["close"]) - float(df_ltf.iloc[ref_bar_idx]["close"])) / safe_atr
    else:
        ema20_ext_atr = (float(c["ema20"]) - float(c["close"])) / safe_atr
        ref_bar_idx = -5 if len(df_ltf) >= 5 else 0
        bar3_move_atr = (float(df_ltf.iloc[ref_bar_idx]["close"]) - float(c["close"])) / safe_atr

    if ema20_ext_atr > cfg.max_impulse_ext_atr:
        return (
            False,
            f"Giá đang rướn quá xa EMA20 ({ema20_ext_atr:.2f} ATR > {cfg.max_impulse_ext_atr} ATR) -> Tránh mua/bán đuổi Impulse",
            0.0,
            False,
        )
    if bar3_move_atr > cfg.max_3bar_impulse_atr:
        return (
            False,
            f"Vừa có cú giật Impulse 3 nến ({bar3_move_atr:.2f} ATR) -> Chờ tạo hộp tích lũy P/B mới vào",
            0.0,
            False,
        )

    # 2. Nhận diện nhịp tích lũy sau sóng đẩy (P-structure / B-structure)
    has_pbd_consolidation = False
    if len(df_ltf) >= 18:
        impulse_slice = df_ltf.iloc[-17:-6]
        consol_slice = df_ltf.iloc[-7:-2]
        consol_span_atr = (float(consol_slice["high"].max()) - float(consol_slice["low"].min())) / safe_atr
        if side == "LONG":
            prior_push_atr = (float(impulse_slice["high"].max()) - float(impulse_slice["low"].min())) / safe_atr
            held_structure = float(consol_slice["low"].min()) >= float(c["ema50"]) * 0.996
            has_pbd_consolidation = (prior_push_atr >= 2.2) and (consol_span_atr <= 2.6) and held_structure
        else:
            prior_push_atr = (float(impulse_slice["high"].max()) - float(impulse_slice["low"].min())) / safe_atr
            held_structure = float(consol_slice["high"].max()) <= float(c["ema50"]) * 1.004
            has_pbd_consolidation = (prior_push_atr >= 2.2) and (consol_span_atr <= 2.6) and held_structure

    # 3. Kiểm tra vị trí cấu trúc theo Rolling Volume Profile (POC / VAH / VAL)
    if not cfg.enable_volume_profile or not vp.get("valid", False):
        return True, "", 8.0, has_pbd_consolidation

    poc = float(vp["poc"])
    vah = float(vp["vah"])
    val = float(vp["val"])
    vp_bonus = 7.5

    if side == "LONG":
        # Chặn mua ngay sát dưới trần kháng cự VAH khi không còn đủ dư địa >= 0.85R
        if entry_ref < vah:
            room_to_vah_r = (vah - entry_ref) / sl_dist
            bouncing_from_poc = abs(float(c["low"]) - poc) <= 0.45 * safe_atr and float(c["close"]) > poc
            if room_to_vah_r < cfg.vp_min_room_to_boundary_r and not bouncing_from_poc:
                return (
                    False,
                    f"Sát kháng cự tuần VAH ({vah:.2f}), dư địa lên VAH chỉ {room_to_vah_r:.2f}R (< {cfg.vp_min_room_to_boundary_r}R)",
                    0.0,
                    has_pbd_consolidation,
                )

        # Thưởng điểm hội tụ cấu trúc Volume Profile (Playbook Patrick Nill)
        retest_above_vah = (entry_ref >= vah) and (float(c["low"]) <= vah + 0.55 * safe_atr)
        bounce_near_val_or_poc = (
            abs(float(c["low"]) - val) <= 0.60 * safe_atr
            or abs(float(c["low"]) - poc) <= 0.45 * safe_atr
        )
        if retest_above_vah or bounce_near_val_or_poc:
            vp_bonus = 13.0
        elif val <= entry_ref <= poc:
            vp_bonus = 10.5
    else:
        # Chặn bán khống ngay sát trên sàn hỗ trợ VAL khi không còn đủ dư địa >= 0.85R
        if entry_ref > val:
            room_to_val_r = (entry_ref - val) / sl_dist
            rejecting_from_poc = abs(float(c["high"]) - poc) <= 0.45 * safe_atr and float(c["close"]) < poc
            if room_to_val_r < cfg.vp_min_room_to_boundary_r and not rejecting_from_poc:
                return (
                    False,
                    f"Sát hỗ trợ tuần VAL ({val:.2f}), dư địa xuống VAL chỉ {room_to_val_r:.2f}R (< {cfg.vp_min_room_to_boundary_r}R)",
                    0.0,
                    has_pbd_consolidation,
                )

        retest_below_val = (entry_ref <= val) and (float(c["high"]) >= val - 0.55 * safe_atr)
        reject_near_vah_or_poc = (
            abs(float(c["high"]) - vah) <= 0.60 * safe_atr
            or abs(float(c["high"]) - poc) <= 0.45 * safe_atr
        )
        if retest_below_val or reject_near_vah_or_poc:
            vp_bonus = 13.0
        elif poc <= entry_ref <= vah:
            vp_bonus = 10.5

    return True, "", vp_bonus, has_pbd_consolidation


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


def _compute_opportunity_score_v3(
    side: str,
    market_regime: str,
    is_crossover: bool,
    has_pbd_consolidation: bool,
    vp_bonus: float,
    c: pd.Series,
    prev: pd.Series,
    h: pd.Series,
    h_prev: pd.Series,
    structure_bonus: float,
    vol_heat: float,
) -> float:
    """
    Thang điểm chất lượng tín hiệu v3 (0 - 100 điểm - 100% khách quan, không thiên vị tên mã):
    1. Xu hướng HTF & Chế độ Thị trường (Regime + ADX) : 0 - 28đ
    2. Điểm vào LTF, Thân nến & Cấu trúc tích lũy PBD  : 0 - 24đ
    3. Vị trí hội tụ Volume Profile (VAH / POC / VAL)  : 0 - 13đ
    4. Xung lực MACD & Dòng tiền Volume                : 0 - 15đ
    5. Vị trí RSI & Độ êm biến động EWMA/ATR           : 0 - 10đ
    6. Độ mượt đường đi giá động (Kaufman KER + Thân)  : 2 - 10đ
    """
    score = 0.0

    # 1. Xu hướng 1H & Chế độ Thị trường (tối đa 28đ)
    score += 17.0 if market_regime == "TRENDING" else 12.0
    if side == "LONG":
        if h["ema20"] > h_prev["ema20"]:
            score += 5.0
        ema_gap_pct = max(0.0, (h["ema20"] - h["ema50"]) / max(h["ema50"], 1e-10))
    else:
        if h["ema20"] < h_prev["ema20"]:
            score += 5.0
        ema_gap_pct = max(0.0, (h["ema50"] - h["ema20"]) / max(h["ema50"], 1e-10))

    htf_adx = float(h["adx"]) if pd.notna(h["adx"]) else 20.0
    adx_bonus = min(3.0, max(0.0, (htf_adx - 18.0) * 0.2))
    score += min(6.0, ema_gap_pct * 250.0 + adx_bonus)

    # 2. Điểm vào 15m, Thân nến & Mô hình PBD (tối đa 24đ)
    score += 16.0 if not is_crossover else 13.5
    candle_span = max(float(c["high"] - c["low"]), 1e-10)
    body_ratio = abs(float(c["close"] - c["open"])) / candle_span
    score += min(5.0, body_ratio * 6.8)
    if has_pbd_consolidation:
        score += 3.0

    # 3. Hội tụ Volume Profile (tối đa 13đ)
    score += min(13.0, max(0.0, vp_bonus))

    # 4. Xung lực MACD & Volume (tối đa 15đ)
    if side == "LONG":
        if c["macd_hist"] > 0 and c["macd_hist"] > prev["macd_hist"]:
            score += 8.0
        elif c["macd_hist"] > prev["macd_hist"]:
            score += 5.0
    else:
        if c["macd_hist"] < 0 and c["macd_hist"] < prev["macd_hist"]:
            score += 8.0
        elif c["macd_hist"] < prev["macd_hist"]:
            score += 5.0

    vol_ratio = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0
    score += min(7.0, max(1.5, vol_ratio * 4.8))

    # 5. Vị trí ngọt RSI & Độ êm EWMA/ATR (tối đa 10đ)
    rsi_val = float(c["rsi"])
    ideal_rsi = 53.0 if side == "LONG" else 47.0
    rsi_dist = abs(rsi_val - ideal_rsi)
    score += max(1.0, 6.5 - (rsi_dist * 0.35))

    if 0.65 <= vol_heat <= 1.25:
        score += 3.5
    elif vol_heat <= 1.65:
        score += 2.0
    else:
        score += 0.5

    # 6. Độ mượt cấu trúc sóng động (Kaufman Efficiency Ratio + Thân nến, tối đa 10đ)
    score += min(10.0, max(2.0, structure_bonus))

    return round(min(100.0, max(0.0, score)), 1)


def _compute_readiness_score(
    htf_bias: str,
    market_regime: str,
    c: pd.Series,
    priority_bonus: float,
    cb_tripped: bool,
) -> float:
    """Điểm theo dõi (0 - 49đ) cho các mã đang HOLD."""
    if cb_tripped or market_regime in ("HIGH_VOL_SHOCK", "PAUSED"):
        return 0.0
    if market_regime == "SIDEWAYS":
        return round(min(22.0, priority_bonus * 1.6), 1)

    readiness = priority_bonus * 1.5
    if htf_bias != "NEUTRAL":
        readiness += 15.0 if market_regime == "TRENDING" else 10.0
        if htf_bias == "BULLISH" and c["ema20"] > c["ema50"] and 42 <= c["rsi"] <= 68:
            readiness += 12.0
        elif htf_bias == "BEARISH" and c["ema20"] < c["ema50"] and 32 <= c["rsi"] <= 58:
            readiness += 12.0
    return round(min(49.0, readiness), 1)


def evaluate_asset_strategy(
    symbol: str,
    df_ltf_raw: pd.DataFrame,
    df_htf_raw: pd.DataFrame,
    live_price: float,
    cfg: MultiBotV3Config,
    underlying_type: str = "",
) -> AssetSignalPlan:
    asset_group = classify_asset_category(symbol, underlying_type)
    df_ltf = enrich_indicators(df_ltf_raw, ewma_lambda=cfg.ewma_lambda)
    df_htf = enrich_indicators(df_htf_raw, ewma_lambda=cfg.ewma_lambda)

    c = df_ltf.iloc[-2]
    prev = df_ltf.iloc[-3]
    h = df_htf.iloc[-2]
    h_prev = df_htf.iloc[-3]

    ltf_ker = float(c["ker"]) if pd.notna(c["ker"]) else 0.25
    htf_ker = float(h["ker"]) if pd.notna(h["ker"]) else 0.25
    ltf_clean = float(c["body_cleanliness"]) if pd.notna(c["body_cleanliness"]) else 0.45
    priority_bonus = compute_dynamic_structure_bonus(ltf_ker, htf_ker, ltf_clean)

    entry_ref = live_price if live_price > 0 else float(c["close"])
    atr_val = float(c["atr"])
    px_digits = 4 if entry_ref < 10 else 2

    # Rolling Volume Profile (POC, VAH, VAL)
    vp = compute_volume_profile(
        df_ltf,
        ref_price=entry_ref,
        lookback_bars=cfg.vp_lookback_bars,
        num_bins=cfg.vp_num_bins,
        value_area_pct=cfg.vp_value_area_pct,
    )
    vp_zone = str(vp.get("price_zone") or "UNKNOWN")

    # Chốt 0: Kiểm tra thanh khoản phiên (tự động co giãn ngưỡng tuổi nến theo timeframe 15m/1H/4H)
    recent_3_vol = float(df_ltf.iloc[-4:-1]["volume"].sum())
    now_utc = pd.Timestamp.now(tz="UTC")
    last_closed_dt = df_ltf.iloc[-2]["datetime"]
    candle_age_minutes = (now_utc - last_closed_dt).total_seconds() / 60.0
    max_stale_minutes = max(60.0, _timeframe_to_minutes(cfg.timeframe) * 4.0)
    market_paused = (recent_3_vol <= 0) or (candle_age_minutes > max_stale_minutes)

    # Chốt 1: Xu hướng khung lớn HTF (4H EMA200 + hướng DI + độ dốc EMA50)
    h_slope_ref = df_htf.iloc[-4] if len(df_htf) >= 5 else h_prev
    htf_bull = (h["close"] > h["ema50"]) and (h["ema20"] >= h["ema50"] * 0.998)
    htf_bear = (h["close"] < h["ema50"]) and (h["ema20"] <= h["ema50"] * 1.002)
    if cfg.require_htf_macro_alignment:
        htf_bull = (
            htf_bull
            and (h["close"] > h["ema200"])
            and (h["plus_di"] > h["minus_di"])
            and (h["ema50"] >= h_slope_ref["ema50"])
        )
        htf_bear = (
            htf_bear
            and (h["close"] < h["ema200"])
            and (h["minus_di"] > h["plus_di"])
            and (h["ema50"] <= h_slope_ref["ema50"])
        )
    if htf_bull and not htf_bear:
        htf_bias = "BULLISH"
    elif htf_bear and not htf_bull:
        htf_bias = "BEARISH"
    else:
        htf_bias = "NEUTRAL"

    # Chốt 5: Cầu chì bảo vệ vốn (Volatility & News-Shock Circuit Breaker)
    recent_window = df_ltf.iloc[-5:]
    max_recent_candle_range = float(recent_window["candle_range_pct"].max())
    window_high = max(float(recent_window["high"].max()), entry_ref)
    window_low = min(float(recent_window["low"].min()), entry_ref)
    window_1h_swing_pct = (window_high - window_low) / max(window_low, 1e-10)
    atr_spike_ratio = float(c["atr_spike_ratio"]) if pd.notna(c["atr_spike_ratio"]) else 1.0
    ewma_vol_ratio = float(c["ewma_vol_ratio"]) if pd.notna(c["ewma_vol_ratio"]) else 1.0
    htf_ewma_vol_ratio = float(h["ewma_vol_ratio"]) if pd.notna(h["ewma_vol_ratio"]) else 1.0
    atr_pct = float(c["atr_pct"])

    vol_scale_factor, vol_heat = compute_vol_scale_factor(
        ewma_vol_ratio, atr_spike_ratio, htf_ewma_vol_ratio, cfg
    )

    cb_reasons = []
    if cfg.enable_circuit_breaker:
        if atr_spike_ratio > cfg.cb_max_atr_spike_ratio:
            cb_reasons.append(f"ATR vọt {atr_spike_ratio:.2f}x")
        if max_recent_candle_range > cfg.cb_max_candle_range_pct:
            cb_reasons.append(f"Nến {cfg.timeframe} giật {max_recent_candle_range*100:.2f}%")
        if window_1h_swing_pct > cfg.cb_max_1h_swing_pct:
            cb_reasons.append(f"Biên độ 4 nến {window_1h_swing_pct*100:.2f}%")
        if atr_pct > cfg.cb_max_atr_pct:
            cb_reasons.append(f"ATR/Giá {atr_pct*100:.2f}%")

    cb_tripped = len(cb_reasons) > 0
    ltf_chop_val = round(float(c["chop"]), 1) if pd.notna(c["chop"]) else 50.0
    market_regime = (
        "PAUSED"
        if market_paused
        else classify_market_regime(htf_bias, h, ltf_chop_val, cb_tripped, cfg)
    )

    htf_adx_val = round(float(h["adx"]), 1) if pd.notna(h["adx"]) else 0.0
    htf_chop_val = round(float(h["chop"]), 1) if pd.notna(h["chop"]) else 50.0

    metrics = {
        "live_price": round(entry_ref, px_digits),
        "ltf_close": round(float(c["close"]), px_digits),
        "ltf_ema20": round(float(c["ema20"]), px_digits),
        "ltf_ema50": round(float(c["ema50"]), px_digits),
        "ltf_rsi": round(float(c["rsi"]), 1),
        "ltf_atr": round(atr_val, px_digits),
        "ltf_macd_hist": round(float(c["macd_hist"]), 4),
        "htf_close": round(float(h["close"]), px_digits),
        "htf_ema20": round(float(h["ema20"]), px_digits),
        "htf_ema50": round(float(h["ema50"]), px_digits),
        "htf_rsi": round(float(h["rsi"]), 1),
        "htf_adx": htf_adx_val,
        "htf_chop": htf_chop_val,
        "structure_ker_score": priority_bonus,
        "ewma_vol_ratio": round(ewma_vol_ratio, 2),
        "vol_heat": vol_heat,
        "vol_scale_factor": vol_scale_factor,
        "vp_poc": round(float(vp["poc"]), px_digits),
        "vp_vah": round(float(vp["vah"]), px_digits),
        "vp_val": round(float(vp["val"]), px_digits),
        "vp_zone": vp_zone,
        "market_paused": market_paused,
        "market_regime": market_regime,
        "cb_tripped": cb_tripped,
        "cb_reasons": cb_reasons,
        "cb_atr_spike_ratio": round(atr_spike_ratio, 2),
        "cb_max_15m_range_pct": round(max_recent_candle_range * 100, 2),
        "cb_1h_swing_pct": round(window_1h_swing_pct * 100, 2),
    }

    ref_side = "SHORT" if htf_bias == "BEARISH" else "LONG"
    ref_sl, ref_tp1, ref_tp2, ref_sl_p, ref_tp1_p, ref_tp2_p = calculate_sl_tp_levels(
        ref_side, entry_ref, atr_val, cfg
    )

    if market_paused:
        return AssetSignalPlan(
            symbol=symbol,
            asset_group=asset_group,
            action="HOLD",
            score=0.0,
            reason="Phiên tạm nghỉ hoặc không có thanh khoản mới",
            htf_bias=htf_bias,
            market_regime="PAUSED",
            vol_scale_factor=vol_scale_factor,
            vp_zone=vp_zone,
            entry_price=entry_ref,
            sl_price=ref_sl,
            tp1_price=ref_tp1,
            tp2_price=ref_tp2,
            sl_pct_actual=ref_sl_p,
            tp1_pct_actual=ref_tp1_p,
            tp2_pct_actual=ref_tp2_p,
            metrics=metrics,
        )

    if cb_tripped:
        return AssetSignalPlan(
            symbol=symbol,
            asset_group=asset_group,
            action="HOLD",
            score=0.0,
            reason=f"[CHỐT 5 NGẮT MẠCH] {', '.join(cb_reasons)}",
            htf_bias=htf_bias,
            market_regime="HIGH_VOL_SHOCK",
            vol_scale_factor=0.0,
            vp_zone=vp_zone,
            entry_price=entry_ref,
            sl_price=ref_sl,
            tp1_price=ref_tp1,
            tp2_price=ref_tp2,
            sl_pct_actual=ref_sl_p,
            tp1_pct_actual=ref_tp1_p,
            tp2_pct_actual=ref_tp2_p,
            metrics=metrics,
        )

    # Bộ lọc Chế độ Thị trường (Regime Filter - đứng ngoài khi thị trường đi ngang nhiễu)
    if market_regime == "SIDEWAYS":
        readiness = _compute_readiness_score(htf_bias, market_regime, c, priority_bonus, cb_tripped)
        return AssetSignalPlan(
            symbol=symbol,
            asset_group=asset_group,
            action="HOLD",
            score=readiness,
            reason=f"[LỌC REGIME: SIDEWAYS] Đứng ngoài tránh nhiễu ({cfg.htf_timeframe.upper()} ADX={htf_adx_val}, CHOP={htf_chop_val})",
            htf_bias=htf_bias,
            market_regime=market_regime,
            vol_scale_factor=vol_scale_factor,
            vp_zone=vp_zone,
            entry_price=entry_ref,
            sl_price=ref_sl,
            tp1_price=ref_tp1,
            tp2_price=ref_tp2,
            sl_pct_actual=ref_sl_p,
            tp1_pct_actual=ref_tp1_p,
            tp2_pct_actual=ref_tp2_p,
            metrics=metrics,
        )

    # Khi ở pha TRANSITION (sóng nhẹ/chuyển pha), cấm tín hiệu Crossover, chỉ nhận Pullback
    allow_crossover = market_regime == "TRENDING"

    # Xét tín hiệu LONG
    ltf_uptrend = c["ema20"] > c["ema50"]
    ema_bull_cross = allow_crossover and (prev["ema20"] <= prev["ema50"]) and (c["ema20"] > c["ema50"])
    ema_bull_pullback = (
        ltf_uptrend
        and (c["low"] <= c["ema20"] + 0.35 * atr_val)
        and (c["close"] > c["ema20"])
        and (c["close"] > c["open"])
    )
    macd_bull_ok = (c["macd_hist"] > 0) or (c["macd_hist"] > prev["macd_hist"])
    rsi_bull_ok = 44.0 <= c["rsi"] <= 66.0

    if htf_bias == "BULLISH" and rsi_bull_ok and macd_bull_ok and (ema_bull_cross or ema_bull_pullback):
        sl, tp1, tp2, sl_p, tp1_p, tp2_p = calculate_sl_tp_levels("LONG", entry_ref, atr_val, cfg)
        pn_ok, pn_reject, vp_bonus, has_pbd = evaluate_patrick_nill_structure(
            "LONG", df_ltf, c, entry_ref, sl, atr_val, vp, cfg
        )
        if not pn_ok:
            readiness = _compute_readiness_score(htf_bias, market_regime, c, priority_bonus, cb_tripped)
            return AssetSignalPlan(
                symbol=symbol,
                asset_group=asset_group,
                action="HOLD",
                score=readiness,
                reason=f"[LỌC CẤU TRÚC PBD/VP] {pn_reject}",
                htf_bias=htf_bias,
                market_regime=market_regime,
                vol_scale_factor=vol_scale_factor,
                vp_zone=vp_zone,
                entry_price=entry_ref,
                sl_price=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                sl_pct_actual=sl_p,
                tp1_pct_actual=tp1_p,
                tp2_pct_actual=tp2_p,
                metrics=metrics,
            )

        score = _compute_opportunity_score_v3(
            "LONG",
            market_regime,
            ema_bull_cross,
            has_pbd,
            vp_bonus,
            c,
            prev,
            h,
            h_prev,
            priority_bonus,
            vol_heat,
        )
        pbd_tag = " [PBD]" if has_pbd else ""
        setup_name = "EMA20 cắt lên EMA50" if ema_bull_cross else f"Pullback EMA20{pbd_tag}"
        if score >= cfg.min_signal_score:
            return AssetSignalPlan(
                symbol=symbol,
                asset_group=asset_group,
                action="LONG",
                score=score,
                reason=(
                    f"{cfg.htf_timeframe.upper()} BULL ({market_regime}) + {cfg.timeframe} {setup_name} | VP={vp_zone} "
                    f"(POC={metrics['vp_poc']}) | VolScale={vol_scale_factor*100:.0f}%"
                ),
                htf_bias=htf_bias,
                market_regime=market_regime,
                vol_scale_factor=vol_scale_factor,
                vp_zone=vp_zone,
                entry_price=entry_ref,
                sl_price=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                sl_pct_actual=sl_p,
                tp1_pct_actual=tp1_p,
                tp2_pct_actual=tp2_p,
                metrics=metrics,
            )
        return AssetSignalPlan(
            symbol=symbol,
            asset_group=asset_group,
            action="HOLD",
            score=score,
            reason=f"Có form LONG ({market_regime}) nhưng Score ({score}) < ngưỡng {cfg.min_signal_score}",
            htf_bias=htf_bias,
            market_regime=market_regime,
            vol_scale_factor=vol_scale_factor,
            vp_zone=vp_zone,
            entry_price=entry_ref,
            sl_price=sl,
            tp1_price=tp1,
            tp2_price=tp2,
            sl_pct_actual=sl_p,
            tp1_pct_actual=tp1_p,
            tp2_pct_actual=tp2_p,
            metrics=metrics,
        )

    # Xét tín hiệu SHORT
    ltf_downtrend = c["ema20"] < c["ema50"]
    ema_bear_cross = allow_crossover and (prev["ema20"] >= prev["ema50"]) and (c["ema20"] < c["ema50"])
    ema_bear_pullback = (
        ltf_downtrend
        and (c["high"] >= c["ema20"] - 0.35 * atr_val)
        and (c["close"] < c["ema20"])
        and (c["close"] < c["open"])
    )
    macd_bear_ok = (c["macd_hist"] < 0) or (c["macd_hist"] < prev["macd_hist"])
    rsi_bear_ok = 34.0 <= c["rsi"] <= 56.0

    if htf_bias == "BEARISH" and rsi_bear_ok and macd_bear_ok and (ema_bear_cross or ema_bear_pullback):
        sl, tp1, tp2, sl_p, tp1_p, tp2_p = calculate_sl_tp_levels("SHORT", entry_ref, atr_val, cfg)
        pn_ok, pn_reject, vp_bonus, has_pbd = evaluate_patrick_nill_structure(
            "SHORT", df_ltf, c, entry_ref, sl, atr_val, vp, cfg
        )
        if not pn_ok:
            readiness = _compute_readiness_score(htf_bias, market_regime, c, priority_bonus, cb_tripped)
            return AssetSignalPlan(
                symbol=symbol,
                asset_group=asset_group,
                action="HOLD",
                score=readiness,
                reason=f"[LỌC CẤU TRÚC PBD/VP] {pn_reject}",
                htf_bias=htf_bias,
                market_regime=market_regime,
                vol_scale_factor=vol_scale_factor,
                vp_zone=vp_zone,
                entry_price=entry_ref,
                sl_price=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                sl_pct_actual=sl_p,
                tp1_pct_actual=tp1_p,
                tp2_pct_actual=tp2_p,
                metrics=metrics,
            )

        score = _compute_opportunity_score_v3(
            "SHORT",
            market_regime,
            ema_bear_cross,
            has_pbd,
            vp_bonus,
            c,
            prev,
            h,
            h_prev,
            priority_bonus,
            vol_heat,
        )
        pbd_tag = " [PBD]" if has_pbd else ""
        setup_name = "EMA20 cắt xuống EMA50" if ema_bear_cross else f"Pullback EMA20{pbd_tag}"
        if score >= cfg.min_signal_score:
            return AssetSignalPlan(
                symbol=symbol,
                asset_group=asset_group,
                action="SHORT",
                score=score,
                reason=(
                    f"{cfg.htf_timeframe.upper()} BEAR ({market_regime}) + {cfg.timeframe} {setup_name} | VP={vp_zone} "
                    f"(POC={metrics['vp_poc']}) | VolScale={vol_scale_factor*100:.0f}%"
                ),
                htf_bias=htf_bias,
                market_regime=market_regime,
                vol_scale_factor=vol_scale_factor,
                vp_zone=vp_zone,
                entry_price=entry_ref,
                sl_price=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                sl_pct_actual=sl_p,
                tp1_pct_actual=tp1_p,
                tp2_pct_actual=tp2_p,
                metrics=metrics,
            )
        return AssetSignalPlan(
            symbol=symbol,
            asset_group=asset_group,
            action="HOLD",
            score=score,
            reason=f"Có form SHORT ({market_regime}) nhưng Score ({score}) < ngưỡng {cfg.min_signal_score}",
            htf_bias=htf_bias,
            market_regime=market_regime,
            vol_scale_factor=vol_scale_factor,
            vp_zone=vp_zone,
            entry_price=entry_ref,
            sl_price=sl,
            tp1_price=tp1,
            tp2_price=tp2,
            sl_pct_actual=sl_p,
            tp1_pct_actual=tp1_p,
            tp2_pct_actual=tp2_p,
            metrics=metrics,
        )

    readiness = _compute_readiness_score(htf_bias, market_regime, c, priority_bonus, cb_tripped)
    return AssetSignalPlan(
        symbol=symbol,
        asset_group=asset_group,
        action="HOLD",
        score=readiness,
        reason=f"Chờ setup ({market_regime} | {cfg.htf_timeframe.upper()}={htf_bias}, ADX={htf_adx_val}, VP={vp_zone})",
        htf_bias=htf_bias,
        market_regime=market_regime,
        vol_scale_factor=vol_scale_factor,
        vp_zone=vp_zone,
        entry_price=entry_ref,
        sl_price=ref_sl,
        tp1_price=ref_tp1,
        tp2_price=ref_tp2,
        sl_pct_actual=ref_sl_p,
        tp1_pct_actual=ref_tp1_p,
        tp2_pct_actual=ref_tp2_p,
        metrics=metrics,
    )
