"""DipBuy: tín hiệu, nguồn nến ngày và luồng vào/ra trên sàn giả lập."""
import logging
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import bot
import daily_bars
from config import MultiBotV3Config
from daily_bars import DailyBars, WaitingForRetry, parse_chart
from market_calendar import NEW_YORK, previous_session, us_market_holidays
from strategies import DIP_BUY, dip_buy as db
from test_orders import SYM, client, manage  # noqa: F401
from test_v4 import Stop

SIGNAL_DAY = date(2026, 11, 17)  # thứ Ba


def sessions(end, n):
    days = [end]
    while len(days) < n:
        days.append(previous_session(days[-1]))
    return days[::-1]


def ny_ms(day, hhmm):
    h, m = map(int, hhmm.split(":"))
    return int(datetime(day.year, day.month, day.day, h, m, tzinfo=NEW_YORK).timestamp() * 1000)


def next_session(day):
    day += timedelta(days=1)
    while day.weekday() >= 5 or day in us_market_holidays(day.year):
        day += timedelta(days=1)
    return day


def dip_bars(n=300, end=SIGNAL_DAY):
    """Tăng đều rồi giảm 3 phiên, phiên cuối đóng cửa sát đáy -> tín hiệu mua."""
    close = 60 + np.arange(n) * 0.14
    close[-3:] = close[-4] - np.array([0.8, 1.6, 2.4])
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"date": sessions(end, n), "open": open_, "high": np.maximum(open_, close) + 0.5,
                         "low": np.minimum(open_, close) - 0.1, "close": close})  # fmt: skip


def add_bar(df, close, high=None, low=None):
    prev = df.iloc[-1]
    row = {"date": next_session(prev.date), "open": prev.close, "high": high or max(prev.close, close) + 0.1,
           "low": low or min(prev.close, close) - 0.1, "close": close}  # fmt: skip
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def live(df, cfg, hhmm="10:05", price=None):
    return db.evaluate_live(SYM, df, price or float(df.close.iloc[-1]), cfg, ny_ms(next_session(df.date.iloc[-1]), hhmm))


# ---------------------------------------------------------------- tín hiệu
def test_signal_and_stop_distance(cfg):
    df = dip_bars()
    p = live(df, cfg)
    assert p.action == "LONG" and p.exit_mode == "signal" and p.strategy == DIP_BUY
    assert p.entry_price - p.sl_price == pytest.approx(2 * db.add_indicators(df)["atr"].iloc[-1])


@pytest.mark.parametrize("hhmm,ok", [("09:31", False), ("09:59", False), ("10:00", True), ("10:29", True), ("10:30", False), ("15:00", False)])
def test_entry_only_early_in_session(cfg, hhmm, ok):
    assert (live(dip_bars(), cfg, hhmm).action == "LONG") == ok


def test_wide_stop_and_downtrend_are_rejected(cfg):
    wild = dip_bars()
    wild["high"] += 4.0
    wild["low"] -= 4.0
    wild.loc[wild.index[-1], ["high", "low"]] = [wild.close.iloc[-1] + 8, wild.close.iloc[-1] - 0.1]
    assert "SL quá xa" in live(wild, cfg).reason
    down = dip_bars()
    down["close"] = down["close"].iloc[::-1].to_numpy()
    assert live(down, cfg).action == "HOLD"


def test_future_bars_do_not_change_signals():
    df = add_bar(add_bar(dip_bars(), 99.0), 105.0)
    full, part = db.add_indicators(df), db.add_indicators(df.iloc[:-2])
    pd.testing.assert_frame_equal(full.iloc[:-2], part)


def test_exit_rules():
    df = dip_bars()
    entry = next_session(SIGNAL_DAY)
    assert db.exit_reason(df, entry) == ""  # phiên vào lệnh chưa xong
    last = float(df.close.iloc[-1])
    assert "hồi phục" in db.exit_reason(add_bar(df, last + 5), entry)
    flat = df
    for k in range(1, 8):
        flat = add_bar(flat, last, high=last + 0.5, low=last - 0.5)
        assert bool(db.exit_reason(flat, entry)) == (k == 7)
    # bot tắt đúng lúc có tín hiệu ra rồi bật lại vẫn phải đóng
    late = add_bar(add_bar(df, last + 5), last, high=last + 5, low=last - 5)
    assert "hồi phục" in db.exit_reason(late, entry)


def test_symbol_overlap_is_rejected(monkeypatch):
    monkeypatch.setenv("DIP_BUY_SYMBOLS", "SPY,BTC")
    with pytest.raises(ValueError, match="BTC"):
        MultiBotV3Config.from_env(require_credentials=False)


# ---------------------------------------------------------------- nguồn nến ngày
def payload(df, today_row=None, price=100.0):
    rows = df if today_row is None else pd.concat([df, today_row], ignore_index=True)
    ts = [ny_ms(d, "09:30") // 1000 for d in rows.date]
    quote = {k: [None if pd.isna(v) else float(v) for v in rows[k]] for k in ("open", "high", "low", "close")}
    return {"chart": {"result": [{"timestamp": ts, "meta": {"regularMarketPrice": price}, "indicators": {"quote": [quote]}}]}}


class FakeHttp:
    def __init__(self, data):
        self.data, self.calls = data, 0

    def get(self, *a, **k):
        self.calls += 1
        if isinstance(self.data, Exception):
            raise self.data
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.data)


def test_running_session_is_never_used_and_result_is_cached():
    df = dip_bars()
    today = next_session(SIGNAL_DAY)
    running = pd.DataFrame([{"date": today, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}])
    http = FakeHttp(payload(df, running))
    src = DailyBars(http)
    for hhmm in ("09:35", "10:05", "18:00"):
        assert src.closed_bars("SPY", ny_ms(today, hhmm))["date"].iloc[-1] == SIGNAL_DAY
    assert http.calls == 1


def test_stale_data_is_refused_and_retry_is_delayed(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(daily_bars, "time", SimpleNamespace(time=lambda: clock[0]))
    http = FakeHttp(payload(dip_bars().iloc[:-1]))
    src, now = DailyBars(http), ny_ms(next_session(SIGNAL_DAY), "10:05")
    with pytest.raises(LookupError, match="chưa có phiên"):
        src.closed_bars("SPY", now)
    with pytest.raises(WaitingForRetry):
        src.closed_bars("SPY", now)
    assert http.calls == 1
    clock[0] += 301
    http.data = payload(dip_bars())
    assert len(src.closed_bars("SPY", now)) == 300


def test_empty_rows_are_dropped():
    df = dip_bars()
    df.loc[5, "close"] = np.nan
    assert len(parse_chart(payload(df))[0]) == 299


def test_previous_session_skips_weekend_and_holiday():
    assert previous_session(date(2026, 11, 30)) == date(2026, 11, 27)
    assert previous_session(date(2026, 11, 27)) == date(2026, 11, 25)  # bỏ lễ Tạ ơn


# ---------------------------------------------------------------- vòng lặp bot
@pytest.fixture
def dip_client(client, cfg, monkeypatch):
    cfg.crypto_trend_symbols, cfg.dip_buy_symbols, cfg.enable_earnings_filter = [], [SYM], False
    client.markets[SYM]["info"] = {"underlyingType": "EQUITY"}
    monkeypatch.setattr(client, "initialize", lambda: {"skipped_symbols": []})
    monkeypatch.setattr(client, "fetch_futures_usdt_wallet", lambda: {"wallet_total": 1000.0, "free": 1000.0, "used": 0.0})
    monkeypatch.setattr(client, "fetch_live_prices", lambda syms: {s: client.exchange.price for s in syms})
    monkeypatch.setattr(client, "fetch_ohlcv_df", lambda *a, **k: pd.DataFrame({"timestamp": [1, 2, 3]}))
    monkeypatch.setattr(client, "_detect_closed_trade_outcome", lambda *a, **k: ("WIN", 1.0))
    return client


def run(client, cfg, monkeypatch, df, when, rounds=1, spot=None):
    left, now = [rounds], when / 1000.0

    def sleep(_):
        left[0] -= 1
        if left[0] <= 0:
            raise Stop

    clock = SimpleNamespace(time=lambda: now, sleep=sleep)
    monkeypatch.setattr(bot, "time", clock)
    monkeypatch.setattr("exchange_client.time", clock)
    http = df if isinstance(df, Exception) else payload(df, price=spot or client.exchange.price)
    monkeypatch.setattr(bot, "DailyBars", lambda: DailyBars(FakeHttp(http)))
    with pytest.raises(Stop):
        bot.run_portfolio_loop(client, cfg, logging.getLogger("test"))


def count(client, kind):
    return [x[0] for x in client.exchange.log].count(kind)


def test_loop_full_trade(dip_client, cfg, monkeypatch):
    ex, df = dip_client.exchange, dip_bars()
    ex.price = float(df.close.iloc[-1])
    day = next_session(SIGNAL_DAY)
    run(dip_client, cfg, monkeypatch, df, ny_ms(day, "10:05"), rounds=3)
    assert count(dip_client, "entry") == 1 and len(ex.of("SL")) == 1 and ex.of("TP") == []
    risk = ex.of("SL")[0][0] * (ex.price - ex.of("SL")[0][1])
    assert risk <= 1000 * cfg.risk_per_trade_pct

    df = add_bar(df, ex.price + 5)
    ex.price += 5
    nxt = next_session(day)
    run(dip_client, cfg, monkeypatch, df, ny_ms(nxt, "08:00"))
    assert count(dip_client, "close") == 0  # chưa mở phiên thì chưa đóng
    run(dip_client, cfg, monkeypatch, df, ny_ms(nxt, "09:31"), rounds=2)
    assert count(dip_client, "close") == 1 and ex.qty == 0 and ex.of("SL") == []
    assert dip_client.load_full_state()["positions"] == {}


def test_no_rebuy_on_same_day_after_stop(dip_client, cfg, monkeypatch):
    ex, df = dip_client.exchange, dip_bars()
    ex.price = float(df.close.iloc[-1])
    real, seen = dip_client.manage_position_protection, []

    def stopped_out(*a):
        seen.append(1)
        ex.qty = 0.0

    monkeypatch.setattr(dip_client, "manage_position_protection", stopped_out)
    run(dip_client, cfg, monkeypatch, df, ny_ms(next_session(SIGNAL_DAY), "10:05"), rounds=5)
    assert seen and real and count(dip_client, "entry") == 1


def test_source_failure_keeps_position_and_stop(dip_client, cfg, monkeypatch):
    ex, df = dip_client.exchange, dip_bars()
    ex.price = float(df.close.iloc[-1])
    day = next_session(SIGNAL_DAY)
    run(dip_client, cfg, monkeypatch, df, ny_ms(day, "10:05"))
    run(dip_client, cfg, monkeypatch, ConnectionError("mất mạng"), ny_ms(next_session(day), "10:05"), rounds=3)
    assert ex.qty > 0 and len(ex.of("SL")) == 1 and count(dip_client, "close") == 0


def test_no_entry_when_binance_price_is_off(dip_client, cfg, monkeypatch):
    df = dip_bars()
    dip_client.exchange.price = float(df.close.iloc[-1])
    run(dip_client, cfg, monkeypatch, df, ny_ms(next_session(SIGNAL_DAY), "10:05"), spot=dip_client.exchange.price * 1.03)
    assert dip_client.exchange.log == []
