"""DipBuy: tín hiệu, nguồn nến ngày và luồng vào/ra trên sàn giả lập."""
import logging
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import bot
import daily_bars
from config import MultiBotV3Config
from daily_bars import DailyBars, WaitingForRetry, session_bar_opens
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
class FakeHttp:
    """Binance giả: đổi nến ngày thành nến 30 phút trong phiên, kèm nến NGOÀI giờ có giá điên để bắt lỗi lọc."""

    def __init__(self, df, price=100.0):
        self.df, self.price, self.calls = df, price, 0

    def get(self, url, params, **k):
        self.calls += 1
        if isinstance(self.df, Exception):
            raise self.df
        data = {"indexPrice": str(self.price)} if url.endswith("premiumIndex") else self.klines(params)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    def klines(self, p):
        out = []
        for r in self.df.itertuples():
            opens = session_bar_opens(r.date)
            step = opens[1] - opens[0]
            for t in (opens[0] - step, opens[-1] + step):
                out.append([t, "1", "99999", "0.01", "1", "0"])
            for i, t in enumerate(opens):
                o, c = r.open if i == 0 else r.close, r.close
                hi, lo = (r.high, r.low) if i == 1 else (max(o, c), min(o, c))
                out.append([t, str(o), str(hi), str(lo), str(c), "0"])
        out = sorted(x for x in out if p["startTime"] <= x[0] <= p["endTime"])
        return out[: p["limit"]]


def source(df, price=100.0, live=20):
    """Các phiên cuối lấy từ Binance giả, phần trước đó là lịch sử cố định."""
    if isinstance(df, Exception):
        return DailyBars(FakeHttp(df), seed={})
    seed = df.iloc[:-live].reset_index(drop=True)
    return DailyBars(FakeHttp(df.iloc[-live:], price), seed={"SPY": seed, SYM.split("/")[0]: seed})


def test_sessions_are_rebuilt_from_market_hours_only_and_cached():
    df = dip_bars()
    today = next_session(SIGNAL_DAY)
    src = source(add_bar(df, 1.0), live=21)  # phiên hôm nay đang chạy, không được dùng
    for hhmm in ("09:35", "10:05", "18:00"):
        got = src.closed_bars("SPY", ny_ms(today, hhmm))
    pd.testing.assert_frame_equal(got, df)
    assert src.http.calls == 1


def test_new_session_is_appended_and_pages_are_joined(monkeypatch):
    monkeypatch.setattr(daily_bars, "PAGE", 50)
    df = dip_bars()
    src = source(df)
    src.closed_bars("SPY", ny_ms(next_session(SIGNAL_DAY), "10:05"))
    longer = add_bar(df, 99.0)
    calls, src.http.df = src.http.calls, longer.iloc[-21:]
    src._retry_at.clear()  # thực tế hai phiên cách nhau hàng giờ
    assert calls > 1
    got = src.closed_bars("SPY", ny_ms(next_session(longer.date.iloc[-1]), "10:05"))
    pd.testing.assert_frame_equal(got, longer)
    assert src.http.calls == calls + 1


def test_session_hours_follow_dst_and_early_close():
    utc = lambda d: [datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%H:%M") for t in session_bar_opens(d)]  # noqa: E731
    summer, winter, early = utc(date(2026, 7, 8)), utc(date(2026, 12, 8)), utc(date(2026, 11, 27))
    assert (summer[0], summer[-1], len(summer)) == ("13:30", "19:30", 13)
    assert (winter[0], winter[-1], len(winter)) == ("14:30", "20:30", 13)
    assert (early[0], early[-1], len(early)) == ("14:30", "17:30", 7)


def test_stale_data_is_refused_and_retry_is_delayed(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(daily_bars, "time", SimpleNamespace(time=lambda: clock[0]))
    df = dip_bars()
    src, now = source(df), ny_ms(next_session(SIGNAL_DAY), "10:05")
    good, src.http.df = src.http.df, src.http.df.iloc[:-1]
    with pytest.raises(LookupError, match="chưa có phiên"):
        src.closed_bars("SPY", now)
    with pytest.raises(WaitingForRetry):
        src.closed_bars("SPY", now)
    assert src.http.calls == 1
    clock[0] += 301
    src.http.df = good
    assert len(src.closed_bars("SPY", now)) == 300


def test_split_like_jump_is_refused():
    df = dip_bars()
    df.loc[df.index[-5:], ["open", "high", "low", "close"]] /= 10
    with pytest.raises(LookupError, match="chia tách"):
        source(df).closed_bars("SPY", ny_ms(next_session(SIGNAL_DAY), "10:05"))


def test_symbol_without_seed_starts_at_first_full_session():
    df = dip_bars()
    src = DailyBars(FakeHttp(df.iloc[-30:]), seed={})
    assert list(src.closed_bars("AMD", ny_ms(next_session(SIGNAL_DAY), "10:05"))["date"]) == list(df["date"].iloc[-30:])


def test_seed_file_is_contiguous_and_covers_live_symbols():
    seed = daily_bars.load_seed()
    assert {"SPY", "QQQ", "NVDA", "MU"} <= set(seed)
    for df in seed.values():
        days = list(df["date"])
        assert len(days) == 300 and all(previous_session(b) == a for a, b in zip(days, days[1:]))
        assert (df["high"] >= df[["open", "close", "low"]].max(axis=1) - 1e-3).all()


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
    monkeypatch.setattr(bot, "DailyBars", lambda: source(df, price=spot or client.exchange.price))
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
