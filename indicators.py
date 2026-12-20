import numpy as np
import pandas as pd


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


def compute_volume_profile_arrays(
    lows_arr: np.ndarray,
    highs_arr: np.ndarray,
    vols_arr: np.ndarray,
    end_inclusive_idx: int,
    ref_price: float,
    lookback_bars: int = 168,
    num_bins: int = 48,
    value_area_pct: float = 0.70,
) -> dict:
    """
    Rolling Volume Profile (POC, VAH, VAL) trên các nến ĐÃ ĐÓNG kết thúc tại `end_inclusive_idx`:
    - Volume mỗi nến chia đều qua các mức giá trong biên [low, high].
    - Mở rộng từ POC về phía dày hơn cho tới khi đủ `value_area_pct` tổng volume.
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
