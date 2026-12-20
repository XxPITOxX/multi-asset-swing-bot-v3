"""Kiểm thử luồng đặt lệnh trên một sàn giả lập trong bộ nhớ (không gọi mạng)."""
import json
import time

import ccxt
import pytest
from ccxt.base.decimal_to_precision import decimal_to_precision

import exchange_client
from exchange_client import MultiAssetFuturesClientV3

SYM = "BTC/USDT:USDT"


class FakeExchange:
    def __init__(self, step=0.001, price=100.0):
        self.step, self.price = step, price
        self.qty, self.side, self.entry = 0.0, None, price
        self.orders, self.log, self.next_id = {}, [], 1
        self.fail = {}  # {"SL"|"TP"|"ENTRY"|"OPEN_ORDERS": exception}
        self.entry_fills_despite_error = False
        self.lookup_works = False
        self.fill_ratio = 1.0

    def amount_to_precision(self, symbol, qty):
        return decimal_to_precision(qty, ccxt.TRUNCATE, self.step, ccxt.TICK_SIZE)

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def set_margin_mode(self, mode, symbol):
        pass

    def set_leverage(self, leverage, symbol):
        pass

    def fetch_positions(self):
        if self.qty <= 1e-12:
            return []
        return [{"symbol": SYM, "contracts": round(self.qty, 8), "side": self.side, "entryPrice": self.entry}]

    def fetch_open_orders(self, symbol, params=None):
        if "OPEN_ORDERS" in self.fail:
            raise self.fail["OPEN_ORDERS"]
        return [dict(o) for o in self.orders.values()] if (params or {}).get("trigger") else []

    def cancel_order(self, oid, symbol, params=None):
        self.log.append(("cancel", self.orders.pop(oid)["kind"]))

    def fetch_order(self, oid, symbol, params=None):
        if not self.lookup_works:
            raise ccxt.RequestTimeout("lookup")
        return {"id": "1", "status": "closed", "filled": self.qty, "average": self.price}

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        params = params or {}
        if type == "market":
            if params.get("reduceOnly"):
                self.log.append(("close", amount))
                self.qty = max(0.0, round(self.qty - amount, 8))
                return {"id": "c"}
            self.log.append(("entry", amount))
            exc = self.fail.get("ENTRY")
            if exc is None or self.entry_fills_despite_error:
                self.qty = round(amount * self.fill_ratio, 8)
                self.side, self.entry = ("long" if side == "buy" else "short"), self.price
            if exc:
                raise exc
            return {"id": "e", "status": "closed", "filled": self.qty, "average": self.price}
        kind = "SL" if type == "STOP_MARKET" else "TP"
        if kind in self.fail:
            raise self.fail[kind]
        oid = str(self.next_id)
        self.next_id += 1
        self.orders[oid] = {
            "id": oid, "kind": kind, "type": "market", "side": side, "amount": amount,
            "triggerPrice": params["triggerPrice"], "info": {"orderType": type},
        }
        self.log.append(("place", kind, amount, params["triggerPrice"]))
        return {"id": oid}

    def hit(self, price):
        """Giá chạm `price`: khớp đúng các TP tại mức đó."""
        self.price = price
        for oid, o in list(self.orders.items()):
            if o["kind"] == "TP" and o["triggerPrice"] == price:
                self.qty = round(self.qty - o["amount"], 8)
                del self.orders[oid]

    def of(self, kind):
        return sorted((o["amount"], o["triggerPrice"]) for o in self.orders.values() if o["kind"] == kind)


@pytest.fixture
def client(cfg, monkeypatch):
    c = MultiAssetFuturesClientV3(cfg)
    c.exchange = FakeExchange()
    c.markets = {SYM: {"limits": {"cost": {"min": 0.01}, "amount": {"min": 0.001}}, "precision": {"amount": 0.001}}}
    c.valid_watchlist = [SYM]
    monkeypatch.setattr(exchange_client.time, "sleep", lambda s: None)
    return c


def open_long(client, margin=0.18):
    return client.open_position_with_sl_tp(SYM, "LONG", 100.0, margin, 97.0, 103.0, 106.0)


def manage(client, price=None):
    pos = client.get_all_open_positions()[SYM]
    return client.manage_position_protection(pos, price or client.exchange.price)


def test_tp_split_never_leaves_a_remainder(client):
    for n in range(2, 5000):
        total = round(n * 0.001, 3)
        tp1, tp2 = client.split_tp_quantities(SYM, total)
        assert round(tp1 / 0.001) + round(tp2 / 0.001) == n
        assert client.round_amount(SYM, tp1) == tp1 and client.round_amount(SYM, tp2) == tp2


def test_reported_dust_case_closes_everything(client):
    open_long(client)  # 0.009: trước đây đặt TP 0.004 + 0.004 và để sót 0.001
    ex = client.exchange
    assert ex.of("TP") == [(0.004, 103.0), (0.005, 106.0)]
    ex.hit(103.0)
    manage(client)
    ex.hit(106.0)
    assert ex.qty == 0


def test_old_position_with_dust_is_swept(client):
    ex = client.exchange
    ex.qty, ex.side, ex.price = 0.001, "long", 105.0
    client._save_symbol_state(SYM, {
        "side": "LONG", "initial_qty": 0.009, "tp1_qty": 0.004, "tp2_qty": 0.004, "sl_price": 100.15,
        "tp1_price": 103.0, "tp2_price": 106.0, "breakeven_moved": True,
    })
    assert "còn dư" in manage(client)
    assert ex.qty == 0


def test_breakeven_places_new_stop_before_cancelling_old(client):
    open_long(client)
    ex = client.exchange
    ex.hit(103.0)
    ex.log.clear()
    assert "Hòa Vốn" in manage(client)
    assert [e[:2] for e in ex.log] == [("place", "SL"), ("cancel", "SL")]
    assert ex.of("SL") == [(0.005, 100.15)]


def test_failed_breakeven_keeps_old_stop(client):
    open_long(client)
    ex = client.exchange
    ex.hit(103.0)
    ex.fail["SL"] = ccxt.ExchangeError("boom")
    with pytest.raises(ccxt.ExchangeError):
        manage(client)
    assert ex.of("SL") == [(0.009, 97.0)]
    ex.fail.clear()
    assert "Hòa Vốn" in manage(client)


def test_api_error_is_not_mistaken_for_missing_stop(client):
    open_long(client)
    ex = client.exchange
    ex.fail["OPEN_ORDERS"] = ccxt.RequestTimeout("x")
    ex.log.clear()
    assert "Không đọc được" in manage(client)
    assert ex.log == []


def test_missing_stop_is_restored_at_planned_price(client):
    open_long(client)
    ex = client.exchange
    ex.orders = {k: o for k, o in ex.orders.items() if o["kind"] != "SL"}
    manage(client)
    assert ex.of("SL") == [(0.009, 97.0)]


def test_failed_tp_keeps_position_tracked_and_is_repaired(client):
    ex = client.exchange
    ex.fail["TP"] = ccxt.ExchangeError("boom")
    open_long(client)
    assert ex.of("SL") and not ex.of("TP")
    assert client.load_full_state()["positions"][SYM]["tp1_price"] == 103.0
    ex.fail.clear()
    assert "Thiếu TP" in manage(client)
    assert ex.of("TP") == [(0.004, 103.0), (0.005, 106.0)]
    assert manage(client) is None


def test_repair_closes_immediately_when_target_already_passed(client):
    ex = client.exchange
    ex.fail["TP"] = ccxt.ExchangeError("boom")
    open_long(client)
    ex.fail.clear()
    ex.price = 104.0
    manage(client)
    assert ex.qty == 0.005 and ex.of("TP") == [(0.005, 106.0)]


def test_healthy_position_is_left_alone(client):
    open_long(client)
    client.exchange.log.clear()
    assert manage(client) is None
    assert client.exchange.log == []


def test_timeout_but_filled_is_found_by_client_order_id(client):
    ex = client.exchange
    ex.fail["ENTRY"], ex.entry_fills_despite_error, ex.lookup_works = ccxt.RequestTimeout("x"), True, True
    open_long(client)
    assert ex.of("SL") == [(0.009, 97.0)] and len(ex.of("TP")) == 2
    assert [e for e in ex.log if e[0] == "entry"] == [("entry", 0.009)]


def test_timeout_and_lookup_failure_is_adopted_next_scan(client):
    ex = client.exchange
    ex.fail["ENTRY"], ex.entry_fills_despite_error = ccxt.RequestTimeout("x"), True
    with pytest.raises(ccxt.RequestTimeout):
        open_long(client)
    ex.fail.clear()
    manage(client)
    manage(client)
    assert ex.of("SL") == [(0.009, 97.0)]
    assert ex.of("TP") == [(0.004, 103.0), (0.005, 106.0)]


def test_rejected_entry_leaves_no_state(client):
    client.exchange.fail["ENTRY"] = ccxt.InsufficientFunds("x")
    with pytest.raises(ccxt.InsufficientFunds):
        open_long(client)
    assert client.load_full_state()["positions"] == {}


def test_unfilled_pending_entry_expires_without_counting_as_trade(client):
    client.exchange.fail["ENTRY"] = ccxt.RequestTimeout("x")
    with pytest.raises(ccxt.RequestTimeout):
        open_long(client)
    client.cleanup_closed_symbols_orders({})
    assert SYM in client.load_full_state()["positions"]
    st = client.load_full_state()
    st["positions"][SYM]["opened_at_ts"] = time.time() - 999
    client.save_full_state(st)
    _, outcomes = client.cleanup_closed_symbols_orders({})
    assert outcomes == [] and client.load_full_state()["positions"] == {}


def test_partial_fill_resizes_protection(client):
    client.exchange.fill_ratio = 5 / 9
    open_long(client)
    ex = client.exchange
    assert ex.qty == 0.005 and ex.of("SL")[0][0] == 0.005
    assert round(sum(q for q, _ in ex.of("TP")), 3) == 0.005


def test_stop_failure_closes_position(client):
    client.exchange.fail["SL"] = ccxt.ExchangeError("boom")
    with pytest.raises(ccxt.ExchangeError):
        open_long(client)
    assert client.exchange.qty == 0


def test_corrupt_state_is_backed_up(client, cfg):
    cfg.state_file.write_text("{oops", encoding="utf-8")
    assert client.load_full_state()["positions"] == {}
    assert cfg.state_file.with_suffix(".corrupt.json").exists()


def test_state_file_from_older_version_is_readable(client, cfg):
    """Bản cũ còn ghi `streak_guard`: bỏ qua phần đó, giữ nguyên vị thế và cầu dao ngày."""
    old = {"positions": {SYM: {"side": "LONG"}}, "streak_guard": {"consecutive_losses": 2}, "daily_guard": {"day": "x"}}
    cfg.state_file.write_text(json.dumps(old), encoding="utf-8")
    assert client.load_full_state() == {"positions": old["positions"], "daily_guard": {"day": "x"}}
