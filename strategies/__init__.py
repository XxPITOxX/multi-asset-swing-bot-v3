"""
Phân công chiến lược: MỖI MÃ CHỈ THUỘC MỘT CHIẾN LƯỢC.

Sàn chỉ giữ một vị thế cho mỗi mã và bot lưu SL/TP theo mã, nên hai chiến lược cùng một mã sẽ xóa lệnh của nhau.
Module chiến lược chỉ TRẢ VỀ tín hiệu; mọi lệnh đều do `exchange_client.py` gửi.
Mã không được phân công thì bot không mở lệnh mới (vị thế đang có vẫn được giữ SL/TP).
"""
CRYPTO_TREND = "crypto_trend"
SWING = "swing"
DIP_BUY = "dip_buy"


def strategy_for(symbol: str, cfg) -> str:
    if symbol in cfg.crypto_trend_symbols:
        return CRYPTO_TREND
    if symbol in cfg.dip_buy_symbols:
        return DIP_BUY
    if symbol in cfg.swing_symbols:
        return SWING
    return ""


def position_strategy(sym_state: dict | None) -> str:
    """Vị thế mở từ bản cũ không ghi chiến lược -> là lệnh swing."""
    return (sym_state or {}).get("strategy") or SWING


def slot_block_reason(strategy: str, active_symbols, positions_state: dict, cfg) -> str:
    """Trần tổng dùng chung, cộng phần slot giữ riêng cho CryptoTrend."""
    total = len(active_symbols)
    if total >= cfg.max_concurrent_positions:
        return f"Danh mục đã đầy ({total}/{cfg.max_concurrent_positions})"
    trend = sum(position_strategy(positions_state.get(s)) == CRYPTO_TREND for s in active_symbols)
    if strategy == CRYPTO_TREND:
        if trend >= cfg.crypto_trend_max_positions:
            return f"CryptoTrend đã đủ {trend}/{cfg.crypto_trend_max_positions} lệnh"
        return ""
    reserved = min(cfg.crypto_trend_max_positions, len(cfg.crypto_trend_symbols))
    if total - trend >= cfg.max_concurrent_positions - reserved:
        return f"Giữ {reserved} slot cho CryptoTrend"
    return ""
