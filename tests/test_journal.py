"""Nhật ký và shadow trên nến dựng sẵn (không gọi mạng)."""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pytest

from hybrid import journal
from hybrid.journal import Market, build_report, shadow_trades, simulate, trade_sl
from hybrid.levels import BAR_MS
from hybrid.risk import breakeven_price, loss_per_unit
from test_hybrid import FakeTg, app, client, hcfg  # noqa: F401

T0 = 1_797_000_000_000 // BAR_MS * BAR_MS
MIN = 60_000


def bars(prices, start=T0, step=MIN):
    """Mỗi phần tử: (high, low) hoặc một giá. Cột như fetch_range."""
    rows = []
    for i, p in enumerate(prices):
        hi, lo = p if isinstance(p, tuple) else (p, p)
        mid = (hi + lo) / 2
        rows.append([start + i * step, mid, hi, lo, mid, 1.0, mid])
    return np.array(rows, dtype=float)


@pytest.fixture
def h(hcfg):
    return hcfg


def test_stop_hit_is_exactly_minus_one_r_even_when_target_is_in_the_same_bar(h):
    sim = simulate("LONG", 100.0, 98.0, bars([(105, 97)]), bars([100] * 20, T0 - 20 * BAR_MS, BAR_MS), h)
    assert sim.r == pytest.approx(-1.0) and sim.why == "SL"


@pytest.mark.parametrize("side,s", [("LONG", 1), ("SHORT", -1)])
def test_targets_then_trailing_stop_like_the_bot(h, side, s):
    m1 = bars([100 + s * 1, 100 + s * 2, 100 + s * 3.2, 100 + s * 4, 100 + s * 4.5, (103.5, 102.5) if s > 0 else (97.5, 96.5)])
    m15 = bars([100 + s * 3] * 20, T0 - 20 * BAR_MS, BAR_MS)  # đáy/đỉnh 10 nến 15m gần nhất: 103 (97)
    sim = simulate(side, 100.0, 100 - s * 2, m1, m15, h)
    f = h.fee_rate
    gross = (2 + 4 + 3) / 3 - f * (100 + (102 + 104 + 103) / 3) if s > 0 else (2 + 4 + 3) / 3 - f * (100 + (98 + 96 + 97) / 3)
    assert sim.why == "SL đuổi" and sim.best == pytest.approx(2.25)
    assert sim.r == pytest.approx(gross / loss_per_unit(100, 100 - s * 2, f))


def test_after_first_target_stop_keeps_half_the_risk_then_breakeven(h):
    f = h.fee_rate
    half = simulate("LONG", 100.0, 98.0, bars([102, 100, (99.5, 98.5)]), bars([100] * 20, T0 - 20 * BAR_MS, BAR_MS), h)
    assert half.why == "SL sau 1R"
    assert half.r == pytest.approx((2 / 3 - f * 102 / 3 - 2 / 3 * (1 + f * 99) - f * 100) / loss_per_unit(100, 98, f))
    be = breakeven_price(100, "LONG", f)
    even = simulate("LONG", 100.0, 98.0, bars([102, 103, (be + 0.5, be - 0.5)]), bars([100] * 20, T0 - 20 * BAR_MS, BAR_MS), h)
    assert even.why == "hòa vốn" and even.r == pytest.approx((2 / 3 - f * 102 / 3 + 2 / 3 * (be - 100 - f * be) - f * 100) / loss_per_unit(100, 98, f))


def test_stop_on_the_wrong_side_is_not_simulated(h):
    assert simulate("LONG", 100.0, 101.0, bars([100]), bars([100]), h) is None


def test_old_rows_get_their_stop_back_from_the_risk(h):
    f = h.fee_rate
    for side, sl in (("LONG", 98.0), ("SHORT", 102.0)):
        row = {"side": side, "entry": 100.0, "qty": 5.0, "risk_usdt": 5 * loss_per_unit(100, sl, f)}
        assert trade_sl(row, f) == pytest.approx(sl)
    assert trade_sl({"sl": 97.5}, f) == 97.5


def test_balance_enters_on_the_close_outside_the_box(h):
    alert = {"kind": "balance", "ts": T0, "lo": 99.0, "hi": 101.0, "dir": 1, "stops": [["long", 98.5], ["short", 101.5]]}
    m15 = bars([100, 100, (102, 101.5)], T0, BAR_MS)
    m1 = bars([101] * 3 * 15 + [101.8] + [(110, 101.8)] * 5, T0)  # vào ở giá mở ngay sau khi nến phá hộp đóng
    [x] = shadow_trades(alert, m1, m15, h)
    assert (x.group, x.side, x.sl) == ("balance", "LONG", 98.5) and x.entry == pytest.approx(101.8) and x.sim.r > 0
    [none] = shadow_trades(alert, m1, bars([100] * 9, T0, BAR_MS), h)
    assert none.sim is None  # hộp không bị phá


def test_touch_is_played_both_ways_and_old_alerts_are_skipped(h):
    alert = {"kind": "touch", "ts": T0, "lo": 110.0, "hi": 110.0, "price": 110.0, "dir": 1, "atr": 2.0,
             "stops": [["long", None], ["short", None]]}  # fmt: skip
    before = bars([108] * 20, T0 - 20 * BAR_MS, BAR_MS)
    m1 = bars([109, (110.2, 109.5)] + [107] * 5, T0)
    fade, follow = shadow_trades(alert, m1, before, h)
    assert (fade.group, fade.side, follow.group, follow.side) == ("fade", "SHORT", "follow", "LONG")
    assert fade.sl > 110 > follow.sl and fade.sim.r > 0 > follow.sim.r
    assert shadow_trades({"kind": "touch", "ts": T0, "text": "cũ"}, m1, before, h) == []


def test_report_flags_late_alert_and_flip_and_compares_with_shadow(h, tmp_path):
    f = h.fee_rate
    opened = T0 / 1000 + 3600
    trades = [
        {"symbol": "BTC", "side": "SHORT", "entry": 100.0, "qty": 1.0, "sl": 102.0, "risk_usdt": loss_per_unit(100, 102, f),
         "opened_ts": opened, "closed_ts": opened + 600, "net_usdt": 1.0, "r": 0.5, "fees": -0.1, "funding": 0.0},
        {"symbol": "BTC", "side": "LONG", "entry": 100.0, "qty": 1.0, "risk_usdt": loss_per_unit(100, 98, f),
         "opened_ts": opened + 1200, "closed_at": datetime.fromtimestamp(opened + 1800, timezone.utc).isoformat(),
         "net_usdt": -2.1, "r": -1.0},
    ]  # fmt: skip
    alerts = [
        {"ts": int(opened * 1000) - 40 * MIN, "symbol": "BTC", "kind": "sweep", "price": 100.0, "lo": 101.0, "hi": 101.0,
         "dir": 1, "atr": 1.0, "stops": [["short", 102.0]]},
        {"ts": int(opened * 1000) - 50 * MIN, "symbol": "BTC", "kind": "touch", "text": "định dạng cũ"},
    ]  # fmt: skip
    (tmp_path / journal.TRADES_FILE).write_text("".join(json.dumps(r) + "\n" for r in trades) + "{hỏng\n", encoding="utf-8")
    (tmp_path / journal.ALERTS_FILE).write_text("".join(json.dumps(a) + "\n" for a in alerts), encoding="utf-8")

    def fetch(base, interval, start, end):
        step = MIN if interval == "1m" else BAR_MS
        n = int((end - start) // step)
        return bars([(100.4, 99.6)] * n, start, step)

    now = datetime.fromtimestamp(opened + 7200, timezone.utc)
    text = "\n".join(build_report(tmp_path, h, 7, now, fetch))
    assert "2 lệnh, thắng 1" in text and "1 lệnh cũ chưa ghi phí" in text
    assert "⏰ cảnh báo đã 40'" in text and "🔁 đảo chiều" in text
    assert "Liquidity Sweep, đánh đảo chiều: 1 lệnh" in text and "Điểm vào của bạn, cùng luật thoát: 2 lệnh" in text
    assert "1 cảnh báo ghi trước khi có dữ liệu giá" in text and "Mới có 2 lệnh thật" in text


def test_report_survives_a_symbol_without_data(h, tmp_path):
    alert = {"ts": T0, "symbol": "XAU", "kind": "sweep", "price": 1.0, "lo": 1.0, "hi": 1.0, "dir": 1, "atr": 1.0, "stops": [["short", 2.0]]}
    (tmp_path / journal.ALERTS_FILE).write_text(json.dumps(alert) + "\n", encoding="utf-8")

    def broken(*a):
        raise ConnectionError("down")

    text = "\n".join(build_report(tmp_path, h, 7, datetime.fromtimestamp(T0 / 1000 + 60, timezone.utc), broken))
    assert "Chưa có lệnh nào đóng" in text and "Chưa tải được nến: XAU" in text


def test_market_downloads_each_symbol_once():
    calls = []
    m = Market(T0, T0 + BAR_MS, lambda base, interval, start, end: calls.append((base, interval)) or bars([1]))
    m.get("BTC"), m.get("BTC")
    assert calls == [("BTC", "15m"), ("BTC", "1m")]


def test_journal_command_runs_in_background_and_sends_parts(app, monkeypatch):
    seen = {}

    def fake(log_dir, h, days, now):
        seen["days"] = days
        return ["phần 1", "phần 2"]

    monkeypatch.setattr(journal, "build_report", fake)
    app.on_text("/journal 90")
    app._journal_thread.join(5)
    assert seen["days"] == 30 and [t for t, _ in app.tg.sent][-2:] == ["phần 1", "phần 2"]
    app.on_text("📒 Nhật ký")
    app._journal_thread.join(5)
    assert seen["days"] == 7
    assert any("📒 Nhật ký" in row for row in app.keyboard())


def test_one_target_mode_exits_everything_at_two_r(h):
    from dataclasses import replace

    one, f = replace(h, split_tp=False), h.fee_rate
    flat = bars([100] * 20, T0 - 20 * BAR_MS, BAR_MS)
    win = simulate("LONG", 100.0, 98.0, bars([102, 103, 104, 110]), flat, one)
    assert win.why == "TP" and win.r == pytest.approx((4 - f * 104 - f * 100) / loss_per_unit(100, 98, f))
    cut = simulate("LONG", 100.0, 98.0, bars([102, (99.5, 98.5)]), flat, one)
    assert cut.why == "SL sau 1R" and cut.r == pytest.approx((-1 - f * 99 - f * 100) / loss_per_unit(100, 98, f))
