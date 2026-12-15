import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_true_range(df: pd.DataFrame) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average True Range (ATR)."""
    true_range = compute_true_range(df)
    return true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def compute_macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_adx(
    df: pd.DataFrame, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Wilder's ADX(14), +DI, -DI dùng cho Bộ lọc Chế độ Thị trường (Market Regime Filter).
    """
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    atr = compute_atr(df, period).replace(0, 1e-10)
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr

    di_sum = (plus_di + minus_di).replace(0, 1e-10)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Choppiness Index CHOP(14) thang 0 - 100:
    - > 60.5 : Thị trường đi ngang nhiễu (Sideways / Choppy Range) -> dễ bị whipsaw nếu đánh EMA cross.
    - < 38.2 : Thị trường chạy xu hướng mạnh một chiều.
    """
    tr = compute_true_range(df)
    tr_sum = tr.rolling(period, min_periods=period).sum()
    hh = df["high"].rolling(period, min_periods=period).max()
    ll = df["low"].rolling(period, min_periods=period).min()
    span = (hh - ll).replace(0, 1e-10)
    ratio = (tr_sum / span).clip(lower=1.0)
    return 100.0 * np.log10(ratio) / np.log10(float(period))


def compute_ewma_volatility(
    close: pd.Series, ewma_lambda: float = 0.94, baseline_window: int = 80
) -> tuple[pd.Series, pd.Series]:
    """
    Mô hình biến động có điều kiện EWMA (RiskMetrics / GARCH(1,1) rút gọn):
        sigma_t^2 = lambda * sigma_{t-1}^2 + (1 - lambda) * r_t^2
    Phản ánh hiện tượng "biến động tụ đám" (volatility clustering) để tự động thu nhỏ
    khối lượng lệnh khi thị trường còn dư chấn biến động mạnh.
    """
    lam = min(0.99, max(0.75, ewma_lambda))
    ret = close.pct_change().fillna(0.0)
    ewma_var = (ret ** 2).ewm(alpha=(1.0 - lam), adjust=False).mean()
    ewma_vol = np.sqrt(ewma_var)
    baseline = ewma_vol.rolling(baseline_window, min_periods=20).median()
    baseline = baseline.fillna(ewma_vol).replace(0, 1e-10)
    ewma_vol_ratio = ewma_vol / baseline
    return ewma_vol, ewma_vol_ratio


def compute_kaufman_efficiency_ratio(close: pd.Series, period: int = 24) -> pd.Series:
    """
    Kaufman Efficiency Ratio (KER) trong đoạn [0.0, 1.0]:
        KER_t = |Close_t - Close_{t-N}| / Sum_{k=1..N} |Close_{t-k+1} - Close_{t-k}|
    Đo độ mượt thực tế của đường đi giá:
    - Càng gần 1.0: Sóng đi thẳng, dứt khoát, rất ít nhiễu quét hai đầu.
    - Càng gần 0.0: Giá giật lên giật xuống tại chỗ (săn SL / râu nến nhiễu).
    Dùng để chấm điểm chất lượng tài sản ĐỘNG theo thời gian thực thay cho điểm ưu tiên tĩnh.
    """
    net_change = (close - close.shift(period)).abs()
    path_length = close.diff().abs().rolling(period, min_periods=max(5, period // 2)).sum()
    ker = net_change / path_length.replace(0, 1e-10)
    return ker.clip(lower=0.0, upper=1.0).fillna(0.25)


def compute_candle_cleanliness(df: pd.DataFrame, period: int = 24) -> pd.Series:
    """
    Tỷ lệ Thân nến / Toàn bộ biên độ nến trung bình (0.0 - 1.0):
    Phạt các tài sản đang trong giai đoạn rút râu quét thanh khoản liên tục, thưởng cho tài sản nến đặc mượt.
    """
    span = (df["high"] - df["low"]).replace(0, 1e-10)
    body_ratio = (df["close"] - df["open"]).abs() / span
    return body_ratio.rolling(period, min_periods=5).mean().clip(lower=0.0, upper=1.0).fillna(0.45)


def compute_volume_profile(
    df: pd.DataFrame,
    ref_price: float,
    lookback_bars: int = 480,
    num_bins: int = 48,
    value_area_pct: float = 0.70,
) -> dict:
    """
    Tính Rolling Volume Profile (POC, VAH, VAL) theo chuẩn Market Profile / Patrick Nill:
    - Mặc định quét 480 nến 15m đã đóng (~5 ngày giao dịch = 1 tuần cấu trúc).
    - Phân bổ volume của từng nến đều qua các mức giá nằm trong biên [low, high] của nến đó.
    - Mở rộng từ POC ra hai phía trên/dưới theo phía có thanh khoản dày hơn cho đến khi đủ 70% tổng Volume.
    """
    closed_df = df.iloc[:-1] if len(df) > 2 else df
    window = closed_df.iloc[-lookback_bars:] if len(closed_df) > lookback_bars else closed_df

    if window.empty:
        return {
            "valid": False,
            "poc": ref_price,
            "vah": ref_price,
            "val": ref_price,
            "va_width_pct": 0.0,
            "price_zone": "UNKNOWN",
        }

    min_low = float(window["low"].min())
    max_high = float(window["high"].max())
    total_vol = float(window["volume"].sum())

    if max_high <= min_low or total_vol <= 0:
        return {
            "valid": False,
            "poc": ref_price,
            "vah": max_high,
            "val": min_low,
            "va_width_pct": 0.0,
            "price_zone": "UNKNOWN",
        }

    edges = np.linspace(min_low, max_high, num_bins + 1)
    bin_lows = edges[:-1]
    bin_highs = edges[1:]
    bin_centers = 0.5 * (bin_lows + bin_highs)

    lows = window["low"].to_numpy(dtype=float)[:, None]
    highs = window["high"].to_numpy(dtype=float)[:, None]
    vols = window["volume"].to_numpy(dtype=float)

    # Mỗi nến đóng góp volume vào các bin giao cắt với [low, high] của nến đó
    overlap = (highs >= bin_lows[None, :]) & (lows <= bin_highs[None, :])
    counts = overlap.sum(axis=1)
    # Trường hợp nến Doji biên độ cực hẹp lọt đúng điểm biên
    zero_mask = counts == 0
    if np.any(zero_mask):
        nearest_idx = np.clip(
            np.searchsorted(edges, lows[zero_mask, 0], side="right") - 1,
            0,
            num_bins - 1,
        )
        overlap[zero_mask, nearest_idx] = True
        counts = overlap.sum(axis=1)

    weights = overlap / counts[:, None]
    bin_vols = (weights * vols[:, None]).sum(axis=0)

    poc_idx = int(np.argmax(bin_vols))
    poc_price = float(bin_centers[poc_idx])

    target_vol = float(bin_vols.sum()) * value_area_pct
    acc_vol = float(bin_vols[poc_idx])
    low_idx = poc_idx
    high_idx = poc_idx

    while acc_vol < target_vol and (low_idx > 0 or high_idx < num_bins - 1):
        up_vol = float(bin_vols[high_idx + 1]) if high_idx < num_bins - 1 else -1.0
        dn_vol = float(bin_vols[low_idx - 1]) if low_idx > 0 else -1.0

        if up_vol >= dn_vol and high_idx < num_bins - 1:
            high_idx += 1
            acc_vol += up_vol
        elif low_idx > 0:
            low_idx -= 1
            acc_vol += dn_vol
        else:
            break

    val_price = float(bin_lows[low_idx])
    vah_price = float(bin_highs[high_idx])
    va_width_pct = (vah_price - val_price) / max(poc_price, 1e-10)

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
        "profile_low": min_low,
        "profile_high": max_high,
        "va_width_pct": va_width_pct,
        "price_zone": zone,
    }


def enrich_indicators(df: pd.DataFrame, ewma_lambda: float = 0.94) -> pd.DataFrame:
    """Tính đầy đủ bộ chỉ báo Swing + EWMA/GARCH Vol + ADX/CHOP Regime + Chốt 5 bảo vệ vốn."""
    out = df.copy()
    out["ema20"] = compute_ema(out["close"], 20)
    out["ema50"] = compute_ema(out["close"], 50)
    out["ema200"] = compute_ema(out["close"], 200)
    out["rsi"] = compute_rsi(out["close"], 14)
    out["atr"] = compute_atr(out, 14)

    macd_line, signal_line, hist = compute_macd(out["close"])
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    adx, plus_di, minus_di = compute_adx(out, 14)
    out["adx"] = adx
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di
    out["chop"] = compute_choppiness_index(out, 14)

    ewma_vol, ewma_vol_ratio = compute_ewma_volatility(out["close"], ewma_lambda=ewma_lambda)
    out["ewma_vol"] = ewma_vol
    out["ewma_vol_ratio"] = ewma_vol_ratio
    out["ker"] = compute_kaufman_efficiency_ratio(out["close"], 24)
    out["body_cleanliness"] = compute_candle_cleanliness(out, 24)

    out["vol_sma20"] = out["volume"].rolling(20, min_periods=5).mean()
    out["vol_ratio"] = out["volume"] / out["vol_sma20"].replace(0, 1e-10)

    # Chỉ số phục vụ Chốt 5 (Volatility Circuit Breaker - Cầu chì bảo vệ vốn)
    out["atr_sma50"] = out["atr"].rolling(50, min_periods=20).mean()
    out["atr_spike_ratio"] = out["atr"] / out["atr_sma50"].replace(0, 1e-10)
    out["atr_pct"] = out["atr"] / out["close"].replace(0, 1e-10)
    out["candle_range_pct"] = (out["high"] - out["low"]) / out["low"].replace(0, 1e-10)
    return out
