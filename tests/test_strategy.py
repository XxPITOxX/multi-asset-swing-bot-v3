import numpy as np
import pandas as pd
import pytest

import backtest_montecarlo as bt
import strategy
from strategy import evaluate_asset_strategy, keep_closed_bars

H = 3_600_000
META = {"underlying_type": "COIN", "min_notional": 5, "min_amount": 0.001, "amount_step": 0.001, "max_notional_5x": 1e6}


def make_1h(n=3000, seed=0):
    """Chuỗi giá giả lập có các đoạn xu hướng để sinh đủ tín hiệu LONG lẫn SHORT."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.0012, 0.0, 0.0012], size=n // 150 + 1), 150)[:n]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, n)))
    open_ = np.r_[100.0, close[:-1]]
    wick = np.abs(rng.normal(0, 0.0015, (2, n)))
    ts = 1_700_006_400_000 + np.arange(n) * H
    return pd.DataFrame({
        "timestamp": ts, "open": open_, "high": np.maximum(open_, close) * (1 + wick[0]),
        "low": np.minimum(open_, close) * (1 - wick[1]), "close": close, "volume": rng.uniform(50, 150, n),
        "datetime": pd.to_datetime(ts, unit="ms", utc=True),
    })


@pytest.fixture(scope="module")
def market():
    df = make_1h()
    return df, bt.resample_ohlcv_df(df, 4 * H)


def test_live_and_backtest_agree_bar_by_bar(market, cfg):
    """Live chỉ thấy 220 nến 1H / 400 nến 4H cộng 1 nến đang chạy, backtest thấy toàn bộ lịch sử."""
    h1, h4 = market
    prep = bt.PreparedSymbolArrays("BTC/USDT:USDT", h1, h4, "4h", META, cfg.ewma_lambda)
    signals = disagreements = 0
    for i in range(2000, 2990):
        now = int(h1["timestamp"].iloc[i]) + H + 30_000
        back = bt.evaluate_bar_signal(prep, i, H, cfg, "v3")
        live = evaluate_asset_strategy(
            "BTC/USDT:USDT", h1.iloc[i + 2 - 220 : i + 2], h4[h4["timestamp"] <= now].iloc[-400:],
            float(h1["close"].iloc[i]), cfg, "COIN", now_ms=now,
        )
        signals += back is not None
        disagreements += (back["side"] if back else "HOLD") != live.action
    assert signals >= 15
    # Cho phép lệch cực nhỏ ở sát ngưỡng vì EMA của live khởi tạo từ ít nến hơn
    assert disagreements <= max(1, signals * 0.03)


def test_future_bars_do_not_change_past_signals(market, cfg):
    h1, h4 = market
    full = bt.PreparedSymbolArrays("X/USDT:USDT", h1, h4, "4h", META, cfg.ewma_lambda)
    cut_ts = int(h1["timestamp"].iloc[2400])
    part = bt.PreparedSymbolArrays(
        "X/USDT:USDT", h1.iloc[:2400], h4[h4["timestamp"] + 4 * H <= cut_ts], "4h", META, cfg.ewma_lambda)
    for i in range(2000, 2400):
        assert bt.evaluate_bar_signal(full, i, H, cfg, "v3") == bt.evaluate_bar_signal(part, i, H, cfg, "v3")


def find_signal(market, cfg):
    h1, h4 = market
    prep = bt.PreparedSymbolArrays("X/USDT:USDT", h1, h4, "4h", META, cfg.ewma_lambda)
    for i in range(2000, 2990):
        sig = bt.evaluate_bar_signal(prep, i, H, cfg, "v3")
        if sig and sig["score"] > 78:
            return i, sig
    raise AssertionError("không có tín hiệu")


def live_at(market, cfg, i, price, minutes):
    h1, h4 = market
    now = int(h1["timestamp"].iloc[i]) + H + int(minutes * 60_000)
    return evaluate_asset_strategy(
        "X/USDT:USDT", h1.iloc[: i + 2], h4[h4["timestamp"] <= now], price, cfg, "COIN", now_ms=now)


def test_stale_signal_is_not_entered(market, cfg):
    i, sig = find_signal(market, cfg)
    assert live_at(market, cfg, i, sig["entry_price"], 1).action == sig["side"]
    late = live_at(market, cfg, i, sig["entry_price"], 25)
    assert late.action == "HOLD" and "TÍN HIỆU CŨ" in late.reason


def test_price_that_ran_away_is_not_chased(market, cfg):
    i, sig = find_signal(market, cfg)
    atr = live_at(market, cfg, i, sig["entry_price"], 1).metrics["ltf_atr"]
    sign = 1 if sig["side"] == "LONG" else -1
    assert live_at(market, cfg, i, sig["entry_price"] + sign * 3 * atr, 1).action == "HOLD"


def test_only_closed_bars_are_used():
    df = make_1h(10)
    last = int(df["timestamp"].iloc[-1])
    assert len(keep_closed_bars(df, "1h", last + H - 1)) == 9
    assert len(keep_closed_bars(df, "1h", last + H)) == 10


def test_push_must_match_trade_direction():
    class A:
        pass

    a = A()
    a.high = np.r_[np.linspace(110, 101, 13), np.full(8, 101.0)]  # giá RƠI rồi đi ngang
    a.low = a.high - 1
    a.atr, a.ema50 = np.full(21, 1.0), np.full(21, 100.0)
    assert strategy._has_push_then_base(a, 19, 1) is False


def trade(ret):
    return bt.ClosedTradeRecord("X", "LONG", 0, 0, 1.0, "SL", 1.0, ret, ret, 1.0)


def test_losing_system_never_passes_monte_carlo():
    slow_bleed = [trade(-0.0002 if k % 2 else 0.0001) for k in range(200)]
    res = bt.run_monte_carlo_simulation(slow_bleed, 500.0, num_simulations=500)
    assert res["p95_max_dd_pct"] < 10 and res["verdict"].startswith("KHÔNG ĐẠT")


def test_lucky_looking_system_is_flagged_as_unproven():
    assert bt.build_verdict(5.0, 22.0, 8.0, 12.0).startswith("CHƯA CHỨNG MINH")
    assert bt.build_verdict(30.0, 1.0, 8.0, 12.0).startswith("ĐẠT CHUẨN VÀNG")
