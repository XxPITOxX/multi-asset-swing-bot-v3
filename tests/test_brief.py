"""Bản tin đầu phiên: mốc giá, giờ gửi, nội dung (không gọi mạng)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hybrid import brief
from hybrid.app import App
from hybrid.levels import BAR_MS, COMMODITY, CRYPTO, TRADFI, Levels, compute_levels, fetch_bars
from hybrid.telegram import Incoming
from test_hybrid import FakeTg, client, hcfg  # noqa: F401

UTC = timezone.utc


def ms(*a):
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def make_bars(end_ms, n=1000, spikes=()):
    """Giá phẳng 100 ± 1, volume 10. `spikes`: (giờ mở nến, high, low)."""
    t = np.arange(end_ms - n * BAR_MS, end_ms, BAR_MS)
    bars = np.column_stack([t, *[np.full(n, x, float) for x in (100, 101, 99, 100, 10, 1000)]])
    for when, hi, lo in spikes:
        i = int(np.flatnonzero(t == when)[0])
        bars[i, 2], bars[i, 3] = hi, lo
    return bars


# Thứ Hai 14/12/2026, 13:30 UTC = 20h30 VN, mùa đông: Mỹ mở 14:30 UTC
MONDAY = ms(2026, 12, 14, 13, 30)


def test_sessions_do_not_leak_into_each_other():
    bars = make_bars(MONDAY, spikes=[
        (ms(2026, 12, 14, 7, 45), 110, 90),  # nến cuối phiên Á
        (ms(2026, 12, 14, 8, 0), 112, 88),  # nến đầu phiên Âu
        (ms(2026, 12, 13, 23, 45), 115, 85),  # cuối Chủ nhật UTC
    ])  # fmt: skip
    m = compute_levels(CRYPTO, bars).marks
    assert (m["AH"], m["AL"], m["LH"], m["LL"], m["PDH"], m["PDL"]) == (110, 90, 112, 88, 115, 85)
    assert m["VWAP"] == pytest.approx(100)


def test_previous_day_depends_on_the_market():
    spikes = [
        (ms(2026, 12, 11, 14, 15), 120, 80),  # thứ Sáu, trước giờ Mỹ mở
        (ms(2026, 12, 11, 14, 30), 111, 89),  # nến đầu phiên Mỹ
        (ms(2026, 12, 11, 20, 45), 112, 88),  # nến cuối phiên Mỹ
        (ms(2026, 12, 11, 21, 0), 130, 70),  # sau giờ đóng cửa
        (ms(2026, 12, 13, 12, 0), 140, 60),  # Chủ nhật
    ]
    bars = make_bars(MONDAY, spikes=spikes)
    got = {k: (compute_levels(k, bars).marks["PDH"], compute_levels(k, bars).marks["PDL"]) for k in (CRYPTO, COMMODITY, TRADFI)}
    assert got == {CRYPTO: (140, 60), COMMODITY: (130, 70), TRADFI: (112, 88)}


def test_early_close_and_summer_time():
    # Thứ Hai 30/11/2026: phiên trước là 27/11, đóng cửa sớm 18:00 UTC
    m = compute_levels(TRADFI, make_bars(ms(2026, 11, 30, 13, 30), spikes=[(ms(2026, 11, 27, 18, 0), 130, 70)])).marks
    assert m["PDH"] == 101
    # Mùa hè: Âu mở 07:00 UTC, Mỹ mở 13:30 UTC nên nến 13:30 không thuộc phiên Âu
    m = compute_levels(CRYPTO, make_bars(ms(2026, 7, 8, 14, 0), spikes=[(ms(2026, 7, 8, 7, 0), 110, 90), (ms(2026, 7, 8, 13, 30), 120, 80)])).marks
    assert (m["AH"], m["LH"], m["LL"]) == (101, 110, 90)


def test_missing_sessions_are_left_out():
    m = compute_levels(CRYPTO, make_bars(ms(2026, 12, 14, 5, 0))).marks
    assert "AH" in m and "LH" not in m


def test_stock_profile_ignores_weekend_volume():
    bars = make_bars(MONDAY)
    weekend = (bars[:, 0] >= ms(2026, 12, 12)) & (bars[:, 0] < ms(2026, 12, 13, 23))  # vàng mở lại 23:00 UTC Chủ nhật
    bars[weekend, 1:5] += 50
    bars[weekend, 5] = 1e6
    for kind in (TRADFI, COMMODITY):
        m = compute_levels(kind, bars).marks
        assert 98.9 < m["VAL"] < m["POC"] < m["VAH"] < 101.1
    assert compute_levels(CRYPTO, bars).marks["POC"] > 140


def test_zone_nearest_and_us_range():
    marks = {"VAH": 110.0, "VAL": 100.0, "POC": 106.0}
    assert [Levels(p, marks, 1, 2).zone for p in (111, 105, 99)] == ["above", "inside", "below"]
    assert Levels(107, marks, 1, 2).nearest() == ("VAH", 1.5)  # bỏ qua POC
    bars = make_bars(MONDAY)
    wide = bars[:, 0] == ms(2026, 12, 11, 14, 30)
    bars[wide, 2], bars[wide, 3] = 106, 94
    assert compute_levels(CRYPTO, bars).atr_us == pytest.approx((49 * 2 + 12) / 50)  # 5 phiên x 10 nến


def test_fetch_rejects_stale_and_drops_open_bar(monkeypatch):
    now = MONDAY + 60_000
    monkeypatch.setattr("hybrid.levels.time.time", lambda: now / 1000)

    class Http:
        rows = [[int(b[0]), *map(str, b[1:6]), 0, str(b[6])] for b in make_bars(MONDAY + BAR_MS)]

        def get(self, url, params, timeout):
            assert "demo" not in url
            return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: self.rows})()

    http = Http()
    assert fetch_bars("BTC", http)[-1, 0] == MONDAY - BAR_MS
    http.rows = http.rows[:-5]
    with pytest.raises(LookupError):
        fetch_bars("BTC", http)


# ---------------------------------------------------------------- giờ gửi
@pytest.mark.parametrize("when,due", [
    ((2026, 12, 14, 13, 29), False), ((2026, 12, 14, 13, 30), True),  # mùa đông 20h30 VN
    ((2026, 7, 8, 12, 59), False), ((2026, 7, 8, 13, 0), True),  # mùa hè 20h00 VN
    ((2026, 12, 14, 16, 59), True), ((2026, 12, 14, 17, 0), False),  # sau nửa đêm VN
    ((2026, 12, 12, 14, 0), False), ((2026, 12, 25, 14, 0), True),  # thứ Bảy; Giáng sinh vẫn gửi, có ghi chú nghỉ
])  # fmt: skip
def test_due_time(when, due):
    now = datetime(*when, tzinfo=UTC)
    assert bool(brief.due_day(now, "")) == due
    assert not brief.due_day(now, (now + timedelta(hours=7)).date().isoformat())


def test_brief_content_and_partial_failure():
    def fetch(base):
        if base == "ETH":
            raise ConnectionError
        return make_bars(MONDAY)

    now = datetime(2026, 12, 14, 13, 30, tzinfo=UTC)
    parts, top = brief.build_brief({"BTC": CRYPTO, "ETH": CRYPTO}, lambda b, x: f"{x:.1f}", 0.0005, now, fetch)
    assert len(parts) == 1 and top == ["BTC"]
    for text in ("21:30, còn 60 phút", "<b>BTC 100.0</b>", "trong Value Area (prioritize Mean Reversion)", "High <b>", "Low <b>", "POC ", "VWAP 100.0", "| Asian Session 99.0 - 101.0", "Không lấy được dữ liệu: ETH", "Gần mốc nhất: <b>BTC"):
        assert text in parts[0]
    many, _ = brief.build_brief({f"A{i}": CRYPTO for i in range(30)}, lambda b, x: f"{x:.1f}", 0.0005, now, lambda b: make_bars(MONDAY))
    assert len(many) > 1 and all(len(p) < 4000 for p in many) and sum(p.count("<b>A") for p in many) >= 30
    with pytest.raises(ConnectionError):
        brief.build_brief({"ETH": CRYPTO}, lambda b, x: "", 0.0005, now, fetch)


def test_box_lists_every_level_once():
    marks = {"PDH": 110, "VAH": 110.6, "LH": 120, "PDL": 90, "LL": 80, "VAL": 99, "POC": 100, "VWAP": 101, "AH": 103, "AL": 97}
    text = brief.symbol_block("BTC", Levels(100.0, marks, 2.0, 2.0), str, 0.0005)
    assert "High <b>110 - 110.6 (Previous Day High + VAH)</b>, cách 5.0 ATR" in text and "Low <b>99 (VAL)</b>, cách 0.5 ATR" in text
    assert "Trên nữa: 120 (European Session High)" in text and "Dưới nữa: 90 (Previous Day Low), 80 (European Session Low)" in text
    top = brief.symbol_block("BTC", Levels(130.0, marks, 2.0, 2.0), str, 0.0005)
    assert "High: không có" in top


def test_low_range_symbol_is_context_only():
    quiet = Levels(100.0, {"PDH": 100.1, "PDL": 99.0}, 0.1, 0.1)
    assert "chỉ nên xem bối cảnh" in brief.symbol_block("SPY", quiet, str, 0.0005)
    assert "Không có mã nào" in brief.ranking(brief.suggest({"SPY": quiet}, 0.0005))


def test_app_sends_once_per_day_and_retries_after_failure(client, hcfg, monkeypatch):  # noqa: F811
    app, calls = App(hcfg, client, FakeTg()), []

    def build(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError
        return ["BAN TIN"], ["ETH"]

    monkeypatch.setattr(brief, "build_brief", build)
    monkeypatch.setattr(brief, "due_day", lambda now, last: "" if last == "D" else "D")

    def step():
        app.check_brief()
        app._brief_thread.join()

    step()
    step()  # chưa tới giờ thử lại
    assert len(calls) == 1 and client.brief_day == ""
    app._brief_retry_at = 0
    step()
    app.check_brief()
    app._brief_retry_at = 0
    app.check_brief()
    assert len(calls) == 2 and client.brief_day == "D" and [t for t, _ in app.tg.sent][0] == "BAN TIN"
    assert app.monitor.focus == ("ETH",) and "✅ ETH" in str(app.tg.sent[-1][1])
    app.handle(Incoming("📰 Bản tin"))
    app._brief_thread.join()
    assert len(calls) == 3 and app.tg.sent[-1][0] == "BAN TIN"


def test_late_brief_uses_the_levels_frozen_at_the_open():
    """Bản tin gửi sau giờ mở cửa phải dùng đúng mốc cảnh báo đang dùng, không tính phiên đang chạy vào Value Area."""
    rng = np.random.default_rng(3)
    end = ms(2026, 12, 14, 16, 0)  # 23h VN, Mỹ đã mở 1,5 giờ
    bars = make_bars(end)
    bars[:, 4] = 100 + np.cumsum(rng.normal(0, 0.3, len(bars)))
    bars[:, 1], bars[:, 2], bars[:, 3] = bars[:, 4], bars[:, 4] + 0.5, bars[:, 4] - 0.5
    bars[bars[:, 0] >= ms(2026, 12, 14, 14, 30), 5] = 500  # phiên đang chạy volume lớn: tính lại thì Value Area nhảy
    now = datetime.fromtimestamp(end / 1000, UTC)
    cut = ms(2026, 12, 14, 14, 30)
    frozen = compute_levels(TRADFI, bars[bars[:, 0] < cut])
    live = compute_levels(TRADFI, bars)
    lv = brief.brief_levels(TRADFI, bars, now)
    assert live.marks["VAL"] != frozen.marks["VAL"]
    assert {k: v for k, v in lv.marks.items() if k != "VWAP"} == {k: v for k, v in frozen.marks.items() if k != "VWAP"}
    assert lv.price == live.price and lv.marks["VWAP"] == live.marks["VWAP"]
    early = datetime.fromtimestamp(ms(2026, 12, 14, 13, 30) / 1000, UTC)  # trước giờ mở: tính bình thường
    before = bars[bars[:, 0] < ms(2026, 12, 14, 13, 30)]
    assert brief.brief_levels(TRADFI, before, early) == compute_levels(TRADFI, before)


def test_zone_label_names_the_trend_direction():
    assert "Uptrend" in brief.ZONES["above"] and "Downtrend" in brief.ZONES["below"]
    assert "Mean Reversion" in brief.ZONES["inside"]
