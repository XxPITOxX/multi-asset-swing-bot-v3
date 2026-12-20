"""CryptoTrend, phân công chiến lược, SL bám và cầu dao lỗ ngày."""
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import backtest_montecarlo as bt
import bot
from config import MultiBotV3Config
from risk_guard import is_blocked, update_daily_guard
from strategies import CRYPTO_TREND, DIP_BUY, crypto_trend as ct, position_strategy, slot_block_reason, strategy_for
from strategies.base import keep_closed_bars
from test_orders import SYM, client, manage  # noqa: F401

ETH = "ETH/USDT:USDT"
META = {"min_notional": 5.0, "min_amount": 0.001, "amount_step": 0.001, "underlying_type": "COIN", "max_notional_5x": 1e7}


def bars(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.004, n // 50 + 1), 50)[:n]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, 0.004, (2, n)))
    return pd.DataFrame({
        "timestamp": 1_700_006_400_000 // ct.TF_MS * ct.TF_MS + np.arange(n) * ct.TF_MS,
        "open": open_, "high": np.maximum(open_, close) * (1 + wick[0]), "low": np.minimum(open_, close) * (1 - wick[1]),
        "close": close, "volume": rng.lognormal(0, 0.5, n) * 1000,
    })


@pytest.fixture(scope="module")
def df():
    return bars()


# ---------------------------------------------------------------- tín hiệu
def test_live_matches_full_history_bar_by_bar(df, cfg):
    """Bot thật chỉ tải 400 nến; tín hiệu phải y hệt backtest tính trên toàn bộ lịch sử."""
    a = ct.TrendArrays(df)
    seen = set()
    for i in range(400, len(df)):
        live = ct.evaluate_live(
            SYM, df.iloc[i - 398 : i + 2], float(df.close[i]), cfg, now_ms=int(df.timestamp[i]) + ct.TF_MS + 60_000
        )
        assert live.action == ct.decide(a, i).action, i
        if live.action != "HOLD":
            assert live.sl_price == pytest.approx(ct.initial_stop(live.action, a.close[i], a.atr[i]), rel=1e-6)
            assert live.signal_bar_ts == a.ts[i] and live.exit_mode == "trail" and live.strategy == CRYPTO_TREND
        seen.add(live.action)
    assert seen == {"HOLD", "LONG", "SHORT"}


def test_future_bars_do_not_change_signals(df):
    full, cut = ct.TrendArrays(df), ct.TrendArrays(df.iloc[:900])
    assert all(ct.decide(full, i) == ct.decide(cut, i) for i in range(900))


def test_stale_signal_is_not_entered(df, cfg):
    a = ct.TrendArrays(df)
    i = next(i for i in range(400, len(df)) if ct.decide(a, i).action != "HOLD")
    close_ms = int(df.timestamp[i]) + ct.TF_MS
    window = df.iloc[: i + 1]
    assert ct.evaluate_live(SYM, window, 0, cfg, now_ms=close_ms + 9 * 60_000).action != "HOLD"
    assert ct.evaluate_live(SYM, window, 0, cfg, now_ms=close_ms + 11 * 60_000).action == "HOLD"


def test_stop_must_stay_away_from_liquidation():
    assert ct.stop_is_safe(100, 90, 5) and not ct.stop_is_safe(100, 83, 5)
    assert not ct.stop_is_safe(100, 83, 10)


def test_trailing_never_loosens_and_survives_downtime(df):
    a = ct.TrendArrays(df)
    sig = 700
    step_by_step = stop = 0.0
    for end in range(sig + 2, sig + 40):
        new = ct.trailing_stop(ct.TrendArrays(df.iloc[:end]), "LONG", step_by_step, int(a.ts[sig]))
        assert new >= step_by_step
        step_by_step = new
    stop = ct.trailing_stop(ct.TrendArrays(df.iloc[: sig + 39]), "LONG", 0.0, int(a.ts[sig]))  # bot tắt suốt thời gian đó
    assert stop == step_by_step == np.nanmax(a.exit_low[sig + 1 : sig + 39])


def test_no_trailing_before_first_bar_after_entry(df):
    a = ct.TrendArrays(df.iloc[:701])
    assert ct.trailing_stop(a, "LONG", 1.0, int(a.ts[-1])) == 1.0


def test_only_closed_bars_are_used(df):
    last = int(df.timestamp.iloc[9])
    assert len(keep_closed_bars(df.iloc[:10], ct.TIMEFRAME, last + ct.TF_MS - 1)) == 9
    assert len(keep_closed_bars(df.iloc[:10], ct.TIMEFRAME, last + ct.TF_MS)) == 10


# ---------------------------------------------------------------- phân công & slot
def test_default_assignment(cfg):
    assert strategy_for(SYM, cfg) == strategy_for(ETH, cfg) == CRYPTO_TREND
    assert all(strategy_for(f"{s}/USDT:USDT", cfg) == DIP_BUY for s in ("SPY", "QQQ", "NVDA", "MU"))
    for paused in ("XAU", "TSLA", "SNDK", "SPCX", "SOL"):
        assert strategy_for(f"{paused}/USDT:USDT", cfg) == ""


def test_symbol_cannot_have_two_strategies(cfg, monkeypatch):
    monkeypatch.setenv("DIP_BUY_SYMBOLS", "SPY, btc")
    with pytest.raises(ValueError, match="BTC"):
        MultiBotV3Config.from_env(require_credentials=False)


def test_slots(cfg):
    trend, unknown = {"strategy": CRYPTO_TREND}, {"side": "LONG"}
    assert position_strategy(unknown) == ""  # vị thế mở tay
    assert not slot_block_reason(CRYPTO_TREND, ["a", "b"], {"a": unknown, "b": unknown}, cfg)
    assert cfg.max_concurrent_positions == 4
    assert slot_block_reason(CRYPTO_TREND, ["a", "b", "c", "d"], {}, cfg)
    assert slot_block_reason(CRYPTO_TREND, ["a", "b"], {"a": trend, "b": trend}, cfg)
    dip = {"strategy": DIP_BUY}
    assert not slot_block_reason(DIP_BUY, ["a"], {"a": dip}, cfg)
    assert slot_block_reason(DIP_BUY, ["a", "b"], {"a": dip, "b": dip}, cfg)  # chừa 2 slot cho BTC/ETH
    assert not slot_block_reason(CRYPTO_TREND, ["a", "b", "c"], {"a": dip, "b": dip, "c": trend}, cfg)
    assert not slot_block_reason(DIP_BUY, ["a", "b", "c"], {"a": trend, "b": trend, "c": dip}, cfg)


# ---------------------------------------------------------------- lệnh trên sàn giả lập
def open_trend(client, side="LONG"):
    stop = 97.0 if side == "LONG" else 103.0
    return client.open_position_with_sl_tp(
        SYM, side, 100.0, 0.18, stop, 0.0, 0.0, strategy=CRYPTO_TREND, exit_mode="trail", signal_bar_ts=1
    )


def pos_of(client):
    return client.get_all_open_positions()[SYM]


def test_trend_position_has_stop_but_no_take_profit(client):
    open_trend(client)
    ex = client.exchange
    assert ex.of("TP") == [] and ex.of("SL") == [(0.009, 97.0)]
    for price in (99.0, 103.0, 150.0):
        assert manage(client, price) is None
    assert ex.of("TP") == [] and ex.qty == 0.009


@pytest.mark.parametrize("side,price,better,worse", [("LONG", 110.0, 104.0, 101.0), ("SHORT", 90.0, 96.0, 99.0)])
def test_stop_trails_one_way_and_new_is_placed_first(client, side, price, better, worse):
    open_trend(client, side)
    ex = client.exchange
    ex.log.clear()
    assert "Dời SL" in client.update_trailing_stop(pos_of(client), price, better)
    assert [x[:2] for x in ex.log] == [("place", "SL"), ("cancel", "SL")]
    assert ex.of("SL") == [(0.009, better)]
    assert client.update_trailing_stop(pos_of(client), price, worse) is None
    assert ex.of("SL") == [(0.009, better)]


def test_rejected_new_stop_keeps_old_one(client):
    open_trend(client)
    client.exchange.fail["SL"] = RuntimeError("từ chối")
    with pytest.raises(RuntimeError):
        client.update_trailing_stop(pos_of(client), 110.0, 104.0)
    assert client.exchange.of("SL") == [(0.009, 97.0)]
    client.exchange.fail.clear()
    assert client.update_trailing_stop(pos_of(client), 110.0, 104.0)
    assert client.exchange.of("SL") == [(0.009, 104.0)]


def test_price_already_past_new_stop_closes(client):
    open_trend(client)
    assert "Đã đóng" in client.update_trailing_stop(pos_of(client), 103.0, 104.0)
    assert client.exchange.qty == 0


def test_missing_stop_is_restored_at_trailed_level(client):
    open_trend(client)
    client.update_trailing_stop(pos_of(client), 110.0, 104.0)
    client.exchange.orders.clear()
    manage(client, 110.0)
    assert client.exchange.of("SL") == [(0.009, 104.0)] and client.exchange.of("TP") == []


def test_partial_fill_and_lost_reply_never_create_take_profit(client):
    ex = client.exchange
    ex.fail["ENTRY"] = __import__("ccxt").RequestTimeout("mất phản hồi")
    ex.entry_fills_despite_error, ex.fill_ratio = True, 0.5
    with pytest.raises(Exception):
        open_trend(client)
    manage(client)
    assert ex.of("SL") == [(round(ex.qty, 3), 97.0)] and ex.of("TP") == []


def test_only_trend_positions_are_trailed(client):
    client.open_position_with_sl_tp(SYM, "LONG", 100.0, 0.18, 97.0, 103.0, 106.0)
    assert client.update_trailing_stop(pos_of(client), 110.0, 104.0) is None


# ---------------------------------------------------------------- cầu dao lỗ ngày
DAY = 1_766_102_400.0  # 00:00 UTC


def test_daily_guard_trips_stays_and_resets():
    g = update_daily_guard({}, 1000, DAY, 0.03)
    g = update_daily_guard(g, 971, DAY + 60, 0.03)
    assert not is_blocked(g, 0.03)
    g = update_daily_guard(g, 970, DAY + 120, 0.03)
    assert is_blocked(g, 0.03)
    g = update_daily_guard(g, 1100, DAY + 180, 0.03)
    assert is_blocked(g, 0.03)  # hồi lại trong ngày vẫn dừng
    g = update_daily_guard(g, 970, DAY + 86_400, 0.03)
    assert not is_blocked(g, 0.03) and g["start_equity"] == 970
    assert not is_blocked(update_daily_guard(g, 1, DAY + 86_460, 0), 0)


def test_daily_guard_survives_restart_and_other_state_writes(client):
    client.check_daily_loss_guard(1000, DAY)
    assert client.check_daily_loss_guard(960, DAY + 60)["just_tripped"]
    open_trend(client)
    again = client.check_daily_loss_guard(1000, DAY + 120)
    assert again["blocked"] and not again["just_tripped"]


# ---------------------------------------------------------------- vòng lặp bot từ đầu tới cuối
class Stop(BaseException):
    pass


def run_loop(client, cfg, monkeypatch, df, i, equity=1000.0, minutes=1, rounds=1):
    """Chạy `run_portfolio_loop` thật tại thời điểm `minutes` phút sau khi nến `i` đóng."""
    now = (int(df.timestamp[i]) + ct.TF_MS) / 1000.0 + minutes * 60
    left = [rounds]

    def sleep(_):
        left[0] -= 1
        if left[0] <= 0:
            raise Stop

    monkeypatch.setattr(bot, "time", SimpleNamespace(time=lambda: now, sleep=sleep))
    monkeypatch.setattr(client, "initialize", lambda: {"skipped_symbols": []})
    monkeypatch.setattr(client, "fetch_futures_usdt_wallet", lambda: {"wallet_total": equity, "free": equity, "used": 0.0})
    monkeypatch.setattr(client, "fetch_live_prices", lambda syms: {s: client.exchange.price for s in syms})
    monkeypatch.setattr(client, "fetch_ohlcv_df", lambda s, tf, limit=0: df.iloc[: i + 2].tail(limit).reset_index(drop=True))
    with pytest.raises(Stop):
        bot.run_portfolio_loop(client, cfg, logging.getLogger("test"))


@pytest.fixture
def signal_bar(df):
    a = ct.TrendArrays(df)
    return next(i for i in range(500, len(df)) if ct.decide(a, i).action == "LONG")


def test_loop_opens_once_then_trails(client, cfg, monkeypatch, df, signal_bar):
    ex, i = client.exchange, signal_bar
    ex.price = float(df.close[i])
    run_loop(client, cfg, monkeypatch, df, i, rounds=3)
    assert [x[0] for x in ex.log].count("entry") == 1 and len(ex.of("SL")) == 1 and not ex.of("TP")
    first = ex.of("SL")[0][1]

    a = ct.TrendArrays(df)
    j = next(j for j in range(i + 1, i + 60) if a.exit_low[j] > first + 0.01)
    assert df.low[i + 1 : j].min() > first  # chưa dính SL trong lúc chờ
    ex.price = float(df.close[j])
    run_loop(client, cfg, monkeypatch, df, j, minutes=20)
    assert ex.of("SL") == [(ex.qty, pytest.approx(a.exit_low[i + 1 : j + 1].max(), abs=0.01))]


def test_loop_does_not_reenter_same_bar_after_stop(client, cfg, monkeypatch, df, signal_bar):
    ex = client.exchange
    ex.price = float(df.close[signal_bar])
    def stopped_out(*a, **k):
        ex.qty = 0.0  # dính SL ngay sau khi vào
        return None

    monkeypatch.setattr(client, "manage_position_protection", stopped_out)
    run_loop(client, cfg, monkeypatch, df, signal_bar, rounds=5)
    assert [x[0] for x in ex.log].count("entry") == 1


@pytest.mark.parametrize("equity,entries", [(960.0, 0), (980.0, 1)])
def test_loop_respects_daily_stop(client, cfg, monkeypatch, df, signal_bar, equity, entries):
    ex = client.exchange
    ex.price = float(df.close[signal_bar])
    now = (int(df.timestamp[signal_bar]) + ct.TF_MS) / 1000.0 + 60
    client.check_daily_loss_guard(1000.0, now - 30)
    monkeypatch.setattr("exchange_client.time", SimpleNamespace(time=lambda: now, sleep=lambda s: None))
    run_loop(client, cfg, monkeypatch, df, signal_bar, equity=equity)
    assert [x[0] for x in ex.log].count("entry") == entries


def test_paused_symbols_never_trade(client, cfg, monkeypatch, df, signal_bar):
    cfg.crypto_trend_symbols = []
    client.exchange.price = float(df.close[signal_bar])
    run_loop(client, cfg, monkeypatch, df, signal_bar)
    assert client.exchange.log == []


# ---------------------------------------------------------------- backtest
def test_backtest_trades_match_simple_replay(df, cfg):
    """Đối chiếu bộ máy danh mục với vòng lặp tối giản viết độc lập."""
    cfg.max_daily_loss_pct = 0
    res = bt.build_trend_backtest({SYM: df}, {SYM: META}, cfg, 1e6, 400)
    a, o, h, l, start = ct.TrendArrays(df), df.open, df.high, df.low, df.timestamp.iloc[-1] - 400 * 86_400_000
    expect, i = [], int((df.timestamp >= start).argmax())
    while i < len(df) - 1:
        side = ct.decide(a, i).action
        if side == "HOLD":
            i += 1
            continue
        s, stop, j = (1 if side == "LONG" else -1), ct.initial_stop(side, a.close[i], a.atr[i]), i + 1
        while j < len(df) and not (l[j] <= stop if s > 0 else h[j] >= stop):
            stop = max(stop, a.exit_low[j]) if s > 0 else min(stop, a.exit_high[j])
            j += 1
        if j == len(df):
            break
        px = min(stop, o[j]) if s > 0 else max(stop, o[j])
        expect.append((int(a.ts[i]) + ct.TF_MS, side, s * (px - a.close[i]) > 0))
        i = j
    got = [(t.entry_ts, t.side) for t in res["trades"]]
    assert len(got) > 20 and got == [e[:2] for e in expect]
    assert all(t.net_pnl_usdt < 0 for t, e in zip(res["trades"], expect) if not e[2])


def test_backtest_funding_sign(df, cfg):
    rates = pd.Series(0.001, index=df.timestamp[::2])
    res = bt.build_trend_backtest({SYM: df}, {SYM: META}, cfg, 1e6, 200, {SYM: rates})
    base = bt.build_trend_backtest({SYM: df}, {SYM: META}, cfg, 1e6, 200)
    key = lambda r: {t.entry_ts: t for t in r["trades"]}  # noqa: E731
    both = [(t, key(base)[k]) for k, t in key(res).items() if k in key(base) and t.hold_hours > 16]
    assert {t.side for t, _ in both} == {"LONG", "SHORT"}
    assert all((t.r_multiple < b.r_multiple) == (t.side == "LONG") for t, b in both)


def trade(ret):
    return bt.ClosedTradeRecord("X", "LONG", 0, 0, 1.0, "SL", 1.0, ret, ret, 1.0)


def test_losing_system_never_passes_monte_carlo():
    slow_bleed = [trade(-0.0002 if k % 2 else 0.0001) for k in range(200)]
    res = bt.run_monte_carlo_simulation(slow_bleed, 500.0, num_simulations=500)
    assert res["p95_max_dd_pct"] < 10 and res["verdict"].startswith("KHÔNG ĐẠT")


def test_lucky_looking_system_is_flagged_as_unproven():
    assert bt.build_verdict(5.0, 22.0, 8.0, 12.0).startswith("CHƯA CHỨNG MINH")
    assert bt.build_verdict(30.0, 1.0, 8.0, 12.0).startswith("ĐẠT CHUẨN VÀNG")
