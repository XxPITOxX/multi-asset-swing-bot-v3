import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot import get_underlying_type
from earnings_calendar import EarningsCalendar, entry_block_reason, estimate_next_dates, extract_earnings_dates
from market_calendar import session_block_reason, us_early_closes, us_market_holidays

FIXTURE = Path(__file__).parent / "fixtures" / "binance_trading_schedule.json"


def ms(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


@pytest.mark.parametrize("kind", ["EQUITY", "COMMODITY"])
def test_matches_official_binance_schedule(kind):
    """Lịch thật tải từ Binance, gồm cả tuần Giáng sinh 2026."""
    for s in json.loads(FIXTURE.read_text())[kind]["sessions"]:
        for ts in range(s["startTime"], s["endTime"], 15 * 60_000):
            is_open = session_block_reason(kind, "", ts, 0, 0) == ""
            assert is_open == (s["type"] == "REGULAR"), (kind, ts, s["type"])


def test_known_holidays():
    assert us_market_holidays(2026) == {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
        date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    }
    assert us_early_closes(2026) == {date(2026, 11, 27), date(2026, 12, 24)}


@pytest.mark.parametrize(
    "when, allowed",
    [
        ("2026-12-16T14:45", False),  # 9:45 New York: 30 phút đầu phiên
        ("2026-12-16T15:00", True),
        ("2026-12-16T20:29", True),
        ("2026-12-16T20:30", False),
        ("2026-07-15T14:00", True),  # giờ mùa hè: 10:00 New York
        ("2026-12-19T16:00", False),  # thứ Bảy
        ("2026-11-26T16:00", False),  # Lễ Tạ ơn
    ],
)
def test_us_session_window(when, allowed):
    assert (session_block_reason("EQUITY", "TRADFI", ms(when)) == "") == allowed


def test_crypto_is_never_filtered():
    assert session_block_reason("COIN", "CRYPTO", ms("2026-12-19T03:00")) == ""


def test_extract_earnings_uses_new_york_date_and_only_results_filings():
    sub = {"filings": {"recent": {
        "acceptanceDateTime": ["2026-12-17T21:02:00.000Z", "2026-11-01T21:00:00.000Z", "2026-09-30T01:30:00.000Z"],
        "form": ["8-K", "8-K", "8-K"],
        "items": ["2.02,9.01", "5.02", "2.02"],
    }}}
    assert extract_earnings_dates(sub) == [date(2026, 9, 29), date(2026, 12, 17)]


def make_calendar(tmp_path, dates, manual=""):
    cache, man = tmp_path / "c.json", tmp_path / "m.txt"
    cache.write_text(json.dumps({"fetched_at": 9e12, "dates": {"MU": [d.isoformat() for d in dates]}}))
    man.write_text(manual, encoding="utf-8")
    return EarningsCalendar(cache, man)


def test_blocks_around_actual_report(tmp_path):
    c = make_calendar(tmp_path, [date(2026, 12, 17)])
    assert [bool(c.block_reason("MU", ms(f"2026-12-{d}T16:00"))) for d in (15, 16, 17, 18, 19)] == [
        False, True, True, True, False]
    assert c.block_reason("SPY", ms("2026-12-17T16:00")) == ""


def test_manual_date_replaces_wide_estimate(tmp_path):
    past = [date(2026, 3, 18) + timedelta(days=91 * k) for k in range(4)]
    assert make_calendar(tmp_path, past).block_reason("MU", ms("2027-03-12T16:00"))
    c = make_calendar(tmp_path, past, "MU 2027-03-18  # đã xác nhận\nMU not-a-date\n")
    assert not c.block_reason("MU", ms("2027-03-12T16:00"))
    assert c.block_reason("MU", ms("2027-03-18T16:00"))


def test_new_listing_is_estimated_by_quarter():
    est = estimate_next_dates([date(2026, 8, 4), date(2026, 10, 20)], date(2026, 12, 18))
    assert (date(2027, 1, 19), 10) in est


def test_sec_failure_does_not_crash(tmp_path, monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests.Session, "get", boom)
    c = EarningsCalendar(tmp_path / "none.json", tmp_path / "none.txt")
    c.refresh_if_needed(["MU"])
    assert c.block_reason("MU", ms("2026-12-17T16:00")) == ""


def test_filters_can_be_disabled(cfg, tmp_path):
    c = make_calendar(tmp_path, [date(2026, 12, 17)])
    ts = ms("2026-12-17T16:00")
    assert "báo cáo" in entry_block_reason(cfg, c, "MU", "EQUITY", "TRADFI", ts)
    cfg.enable_earnings_filter = False
    assert entry_block_reason(cfg, c, "MU", "EQUITY", "TRADFI", ts) == ""


def test_demo_premarket_label_is_treated_as_us_equity():
    info = {"underlyingType": "PREMARKET", "contractType": "TRADIFI_PERPETUAL"}
    client = SimpleNamespace(markets={"SPCX/USDT:USDT": {"info": info}})
    assert get_underlying_type(client, "SPCX/USDT:USDT") == "EQUITY"
