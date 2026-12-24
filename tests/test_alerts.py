"""Cảnh báo thời gian thực trên nến dựng sẵn (không gọi mạng)."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hybrid import alerts
from hybrid.alerts import Detector, Monitor, order_buttons, session_start, zones
from hybrid.app import App
from hybrid.levels import BAR_MS, CRYPTO, Levels
from hybrid.telegram import Incoming
from test_brief import MONDAY, make_bars
from test_hybrid import FakeTg, client, hcfg  # noqa: F401

# Mốc cố định: đỉnh hôm qua 110, đáy 90, đỉnh/đáy Âu 120/80, ATR = 2. Giá nền 100 nằm xa mọi mốc.
LEVELS = Levels(100.0, {"PDH": 110.0, "PDL": 90.0, "LH": 120.0, "LL": 80.0, "VAH": 110.6, "VAL": 70.0, "POC": 100.0, "VWAP": 100.0}, 2.0, 2.0)


@pytest.fixture
def play(monkeypatch):
    monkeypatch.setattr(alerts, "compute_levels", lambda kind, bars: LEVELS)

    def run(*candles, step=False, forming=False):
        """candles: (open, high, low, close, volume) từ 20h30 thứ Hai. Trả về danh sách cảnh báo."""
        bars = make_bars(MONDAY + len(candles) * BAR_MS)
        bars[:, 2], bars[:, 3] = 100.2, 99.8
        for i, c in enumerate(candles):
            bars[len(bars) - len(candles) + i, 1:6] = c
        det = Detector("BTC", CRYPTO, MONDAY, lambda x: f"{x:,.1f}")
        if not step:
            return det.update(bars, len(bars) - forming)
        out, first = [], len(bars) - len(candles)
        for n in range(first, len(bars)):
            out += det.update(bars[: n + 1], n)  # nến đang chạy
            out += det.update(bars[: n + 1], n + 1)  # nến vừa đóng
        return out

    return run


def kinds(found):
    return [a.kind for a in found]


def test_zones_merge_close_levels():
    assert [z[2] for z in zones(LEVELS)] == [["VAL"], ["LL"], ["PDL"], ["PDH", "VAH"], ["LH"]]


def test_touch_is_reported_once_while_candle_is_open(play):
    assert play((108, 109.9, 107.9, 109.8, 10)) == []  # sát nhưng chưa chạm
    near = (108, 110.1, 107.9, 109.5, 10)
    found = play(near, forming=True)
    assert kinds(found) == ["touch"] and found[0].loud and "chạm High 110.0 - 110.6" in found[0].text and "Previous Day High + VAH" in found[0].text
    assert kinds(play(near, near, near)).count("touch") == 1
    assert play((100, 101, 99, 100, 10)) == []
    assert "chạm Low 90.0" in play((92, 92.5, 89.9, 91, 10), forming=True)[0].text
    # cho nhật ký: cạnh vùng gặp trước, vùng, hướng giá đi tới, ATR
    assert (found[0].price, found[0].zone, found[0].dir, found[0].atr) == (110.0, (110.0, 110.6), 1, 2.0)
    low = play((92, 92.5, 89.9, 91, 10), forming=True)[0]
    assert (low.price, low.dir) == (90.0, -1)


def test_level_that_moved_before_us_open_is_reported_again(monkeypatch):
    bars = make_bars(MONDAY + 6 * BAR_MS)  # nến thứ 5 là lúc Mỹ mở
    bars[:, 2], bars[:, 3] = 100.2, 99.8
    bars[-6, 1:6], bars[-1, 1:6] = (109, 110.2, 108, 109, 10), (109, 115.1, 108, 109, 10)
    for lh, count in ((115.0, 2), (110.3, 1)):
        def levels(kind, seen, lh=lh):
            return Levels(100.0, {"LH": lh if seen[-1, 0] >= MONDAY + 3 * BAR_MS else 110.0, "LL": 80.0}, 2.0, 2.0)

        monkeypatch.setattr(alerts, "compute_levels", levels)
        assert kinds(Detector("BTC", CRYPTO, MONDAY, str).update(bars, len(bars))).count("touch") == count


@pytest.mark.parametrize("candles", [
    [(109, 112, 108.5, 109, 10)],  # một nến: râu vượt rồi đóng lại
    [(109, 111.5, 108.9, 111, 10), (111, 112, 108.5, 109, 10)],  # hai nến: đóng ngoài rồi quay lại
])  # fmt: skip
def test_sweep(play, candles):
    found = [a for a in play(*candles) if a.kind == "sweep"]
    assert len(found) == 1 and found[0].loud and "Liquidity Sweep Previous Day High" in found[0].text
    assert found[0].stops == (("short", "112.5"),)


def test_low_sweep_suggests_long(play):
    found = [a for a in play((91, 91.5, 88, 91, 10)) if a.kind == "sweep"]
    assert found[0].stops == (("long", "87.5"),)
    assert (found[0].price, found[0].zone, found[0].dir) == (91.0, (88.0, 88.0), -1)


def test_falling_back_after_hours_above_is_not_a_sweep(play):
    above = (113, 113.5, 112.5, 113, 10)
    assert "sweep" not in kinds(play(above, above, above, (113, 113.2, 108, 108.5, 10)))


def test_sweep_of_same_level_only_once(play):
    wick = (109, 112, 108.5, 109, 10)
    assert kinds(play(wick, wick, wick)).count("sweep") == 1


def test_push_needs_range_and_volume_near_a_zone(play):
    assert "push" in kinds(play((105, 109.8, 104.9, 109.5, 50)))
    assert "push" not in kinds(play((105, 109.8, 104.9, 109.5, 15)))  # thiếu volume
    assert "push" not in kinds(play((108, 109.8, 107.9, 109.5, 50)))  # thiếu biên độ
    assert "push" not in kinds(play((97, 103, 96.9, 102, 50)))  # xa mọi mốc


PUSH = (105, 109.8, 104.9, 109.5, 50)
SMALL = [(109.5, 109.9, 108.3, 108.5, 10), (108.5, 109.6, 108.2, 109.2, 10), (109.2, 109.7, 108.6, 109.0, 10)]


def test_balance_after_push(play):
    found = [a for a in play(PUSH, *SMALL) if a.kind == "balance"]
    assert len(found) == 1 and found[0].loud and "108.2 - 109.9" in found[0].text
    assert found[0].stops == (("long", "107.7"), ("short", "110.4"))
    assert found[0].zone == (108.2, 109.9) and found[0].dir == 1
    assert "trade:short:BTC:110.4" in str(order_buttons("BTC", found[0].stops))
    data = order_buttons("BTC", found[0].stops, found[0].ts)[0][1][1]
    assert data == f"trade:short:BTC:110.4:{found[0].ts // 1000}" and len(data.encode()) <= 64  # Telegram giới hạn 64 byte
    assert kinds(play(PUSH, *SMALL, (109, 109.3, 108.9, 109.05, 10))).count("balance") == 1


def test_no_balance_without_push_or_when_too_late_or_not_shrinking(play):
    quiet = (108.5, 108.9, 108.1, 108.5, 10)
    assert "balance" not in kinds(play(*SMALL))
    assert "balance" not in kinds(play(PUSH, *[quiet] * 8, *SMALL))
    assert "balance" not in kinds(play(PUSH, *SMALL[::-1]))


def test_live_stream_and_restart_give_the_same_alerts(play):
    story = [(100, 100.3, 99.8, 100, 10), PUSH, *SMALL, (109, 112, 108.5, 109, 10)]
    strip = lambda found: sorted((a.kind, a.ts) for a in found)  # noqa: E731
    assert strip(play(*story)) == strip(play(*story, step=True))
    assert sorted(kinds(play(*story))) == ["balance", "push", "sweep", "touch"]


def test_session_window():
    at = lambda *a: session_start(datetime(*a, tzinfo=timezone.utc))  # noqa: E731
    assert at(2026, 12, 14, 13, 29) is None and at(2026, 12, 14, 13, 30) is not None
    assert at(2026, 12, 14, 16, 59) is not None and at(2026, 12, 14, 17, 1) is None
    assert at(2026, 12, 12, 14, 0) is None and at(2026, 12, 25, 14, 0) is None


# ---------------------------------------------------------------- luồng canh
def test_monitor_skips_old_news_and_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(alerts, "compute_levels", lambda kind, bars: LEVELS)
    bars = make_bars(MONDAY + 4 * BAR_MS)
    bars[:, 2], bars[:, 3] = 100.2, 99.8
    bars[-4, 1:6] = (109, 112, 108.5, 109, 10)  # quét từ 45 phút trước
    bars[-1, 1:6] = (91, 91.5, 88, 91, 10)  # vừa đóng
    asked = []
    monkeypatch.setattr(alerts, "fetch_rows", lambda base, limit: asked.append(limit) or bars[-limit:])
    sent = []
    m = Monitor({"BTC": CRYPTO}, lambda b, x: f"{x:.1f}", lambda text, silent=False, **k: sent.append((text, silent)), tmp_path / "a.jsonl")
    now = datetime.fromtimestamp(MONDAY / 1000, timezone.utc) + timedelta(hours=1, seconds=5)
    m.step(now)
    assert sent == []  # chưa chọn mã nào
    m.focus = ("BTC", "LẠ")
    m.step(now)
    m.step(now)
    assert asked == [1000, 50]
    assert [("Sweep Previous Day Low" in t, silent) for t, silent in sent if "Sweep" in t] == [(True, False)]
    assert [silent for t, silent in sent if "chạm" in t] == [False]
    assert len((tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()) == len(sent)
    rows = [json.loads(x) for x in (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["symbol"] == "BTC"
    sweep = next(r for r in rows if r["kind"] == "sweep")
    assert sweep["stops"] == [["long", 87.5]] and (sweep["lo"], sweep["dir"], sweep["atr"]) == (88.0, -1, 2.0)


def test_touch_in_last_seconds_of_a_candle_is_not_lost(monkeypatch, tmp_path):
    monkeypatch.setattr(alerts, "compute_levels", lambda kind, bars: LEVELS)
    bars = make_bars(MONDAY + 4 * BAR_MS)
    bars[:, 2], bars[:, 3] = 100.2, 99.8
    monkeypatch.setattr(alerts, "fetch_rows", lambda base, limit: bars[-limit:].copy())
    sent = []
    m = Monitor({"BTC": CRYPTO}, lambda b, x: f"{x:.1f}", lambda text, **k: sent.append((text, k)), tmp_path / "a.jsonl")
    m.focus = ("BTC",)
    end = datetime.fromtimestamp(MONDAY / 1000, timezone.utc) + timedelta(hours=1)
    m.step(end - timedelta(seconds=8))
    assert sent == []
    bars[-1, 2] = 110.2  # chạm sau lần xem cuối, nến đóng trước lần xem kế tiếp
    m.step(end + timedelta(seconds=7))
    sent = [x for x in sent if "chạm" in x[0]]
    assert len(sent) == 1 and "chạm High" in sent[0][0] and "trade:long:BTC:" in str(sent[0][1]["buttons"])


def test_monitor_refetches_after_a_gap_and_reports_outage_once(monkeypatch, tmp_path):
    full = make_bars(MONDAY + 80 * BAR_MS)
    state = {"end": 900}
    monkeypatch.setattr(alerts, "fetch_rows", lambda base, limit: full[: state["end"]][-limit:])
    sent = []
    m = Monitor({"BTC": CRYPTO}, lambda b, x: str(x), lambda text, silent=False, **k: sent.append(text), tmp_path / "a.jsonl")
    m._load("BTC")
    state["end"] = 1000
    assert np.all(np.diff(m._load("BTC")[:, 0]) == BAR_MS)

    m.focus = ("BTC",)
    monkeypatch.setattr(alerts, "fetch_rows", lambda base, limit: 1 / 0)
    clock = [0.0]
    monkeypatch.setattr(alerts.time, "time", lambda: clock[0])
    now = datetime.fromtimestamp(MONDAY / 1000, timezone.utc) + timedelta(hours=1)
    for clock[0] in (1, 100, 200, 300, 400):
        m.step(now)
    assert len(sent) == 1 and "chưa lấy được giá" in sent[0]


def test_choose_symbols_with_buttons(client, hcfg):  # noqa: F811
    app = App(hcfg, client, FakeTg())
    app.handle(Incoming("🔔 Cảnh báo"))
    assert app.monitor.focus == ()
    app.handle(Incoming("watch:ETH", True, 5))
    app.handle(Incoming("watch:BTC", True, 5))
    assert app.monitor.focus == ("BTC", "ETH") and "✅ BTC" in str(app.tg.cleared[-1][1])
    app.handle(Incoming("watch:ETH", True, 5))
    app.handle(Incoming("watch:DOGE", True, 5))
    assert app.monitor.focus == ("BTC",) and "không có" in app.tg.sent[-1][0]
    assert client.focus("1999-01-01") is None  # lựa chọn chỉ có hiệu lực trong ngày
