"""Bot hybrid trên sàn giả lập và Telegram giả (không gọi mạng)."""
import json
from dataclasses import replace
import time

import ccxt
import pytest
from ccxt.base.decimal_to_precision import decimal_to_precision

import exchange_client
import numpy as np

from hybrid import risk
from hybrid.app import App
from hybrid.client import HybridClient
from hybrid.config import HybridConfig
from hybrid.levels import Levels, auto_stop
from hybrid.risk import OrderError, OrderRequest, parse_order
from hybrid.telegram import Incoming, Telegram

BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"


class Exchange:
    """Sàn giả có nhiều mã, SL/TP tự khớp khi giá chạm."""

    def __init__(self):
        self.prices = {BTC: 100.0, ETH: 100.0}
        self.pos, self.orders, self.log = {}, {}, []
        self.equity, self.next_id, self.fail, self.incomes, self.margin_mode = 10_000.0, 1, {}, [], "isolated"
        self.candles = [[0, 100, 101, 99, 100, 1]] * 120  # ATR = 2
        self.filled = {}

    def amount_to_precision(self, symbol, qty):
        return decimal_to_precision(qty, ccxt.TRUNCATE, 0.001, ccxt.TICK_SIZE)

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def set_margin_mode(self, *a): pass
    def set_leverage(self, *a): pass

    def fetch_balance(self):
        return {"info": {"totalMarginBalance": str(self.equity), "availableBalance": str(self.equity)}}

    def fetch_ticker(self, symbol):
        return {"last": self.prices[symbol]}

    def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.candles[-limit:]

    def fetch_positions(self):
        return [
            {"symbol": s, "contracts": abs(q), "side": "long" if q > 0 else "short", "entryPrice": e,
             "markPrice": self.prices[s], "unrealizedPnl": q * (self.prices[s] - e), "marginMode": self.margin_mode}
            for s, (q, e) in self.pos.items() if abs(q) > 1e-9
        ]  # fmt: skip

    def fetch_open_orders(self, symbol, params=None):
        trigger = bool((params or {}).get("trigger"))  # Binance trả lệnh kích hoạt và lệnh thường ở hai API khác nhau
        return [dict(o) for o in self.orders.values() if o["symbol"] == symbol and (o["type"] != "limit") == trigger]

    def cancel_order(self, oid, symbol, params=None):
        self.log.append(("cancel", self.orders.pop(oid)["kind"]))

    def fetch_order(self, oid, symbol=None, params=None):
        if oid in self.filled:
            return {"id": oid, "status": "closed", "average": self.filled[oid]}
        raise ccxt.RequestTimeout("lookup")

    def fapiPrivateGetIncome(self, params):
        return [x for x in self.incomes if x["time"] >= params["startTime"]]

    def _move(self, symbol, delta, reduce):
        q, e = self.pos.get(symbol, (0.0, 0.0))
        if reduce:
            delta = max(-abs(q), min(abs(q), delta)) if q * delta < 0 else 0.0
        self.pos[symbol] = (round(q + delta, 8), e if reduce else self.prices[symbol])

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        params, delta = params or {}, amount if side == "buy" else -amount
        if type == "market":
            reduce = bool(params.get("reduceOnly"))
            self.log.append(("close" if reduce else "entry", amount))
            if not reduce and "ENTRY_LOST" in self.fail:
                self._move(symbol, delta, False)
                raise ccxt.RequestTimeout("lost")
            self._move(symbol, delta, reduce)
            return {"id": "m", "status": "closed", "filled": amount, "average": self.prices[symbol]}
        kind = "SL" if type == "STOP_MARKET" else "TP"
        if kind in self.fail:
            raise self.fail[kind]
        if type == "limit":
            return {"id": self.add(symbol, kind, side, amount, float(price), bool(params.get("reduceOnly")), limit=True)}
        return {"id": self.add(symbol, kind, side, amount, params["triggerPrice"], bool(params.get("reduceOnly")))}

    def add(self, symbol, kind, side, amount, trigger, reduce=True, close_position=False, limit=False):
        oid = str(self.next_id)
        self.next_id += 1
        info = "LIMIT" if limit else "STOP_MARKET" if kind == "SL" else "TAKE_PROFIT_MARKET"
        self.orders[oid] = {
            "id": oid, "symbol": symbol, "kind": kind, "side": side, "amount": amount, "triggerPrice": trigger, "reduceOnly": reduce,
            "type": "limit" if limit else info.lower(), "price": trigger if limit else None, "filled": 0.0,
            "info": {"orderType": info, "closePosition": close_position},
        }  # fmt: skip
        if limit:
            del self.orders[oid]["triggerPrice"]
        self.log.append(("place", kind))
        return oid

    def go(self, price, symbol=BTC):
        self.prices[symbol] = price
        for oid, o in list(self.orders.items()):
            up = (o["kind"] == "TP") == (o["side"] == "sell")
            at = o.get("triggerPrice") or o["price"]
            if o["symbol"] == symbol and (price >= at if up else price <= at):
                self._move(symbol, o["amount"] if o["side"] == "buy" else -o["amount"], o["reduceOnly"])
                self.filled[oid] = at if o["type"] == "limit" else price  # lệnh limit khớp đúng giá đặt
                del self.orders[oid]

    def of(self, kind, symbol=BTC):
        return sorted((o.get("triggerPrice") or o["price"], o["amount"]) for o in self.orders.values() if o["kind"] == kind and o["symbol"] == symbol)

    def qty(self, symbol=BTC):
        return self.pos.get(symbol, (0.0, 0.0))[0]


@pytest.fixture
def hcfg(cfg, tmp_path):
    cfg.watchlist, cfg.state_file = [BTC, ETH], tmp_path / "hybrid_state.json"
    return HybridConfig(base=cfg, telegram_token="t", telegram_user_id=7, split_tp=True, risk_pct=0.005, max_risk_pct=0.01)  # đa số test đi qua cả 3 phần TP


def build(hcfg, ex):
    c = HybridClient(hcfg)
    c.exchange, c.valid_watchlist = ex, [BTC, ETH]
    c.markets = {s: {"id": s[:3] + "USDT", "limits": {"cost": {"min": 5}, "amount": {"min": 0.001}}, "precision": {"amount": 0.001}} for s in (BTC, ETH)}
    return c


@pytest.fixture
def client(hcfg, monkeypatch):
    monkeypatch.setattr(exchange_client.time, "sleep", lambda s: None)
    return build(hcfg, Exchange())


def run(client, n=2):
    return "\n".join(e.text for _ in range(n) for e in client.cycle())


def open_(client, side="LONG", sl=98.0, **k):
    return client.open_plan(client.make_plan(OrderRequest(side, "BTC", sl, **k)))


# ---------------------------------------------------------------- đọc lệnh & phép tính
def test_parse_order():
    assert parse_order("/long btcusdt sl 98500.5 tp 101000 risk 0.3") == OrderRequest("LONG", "BTC", 98500.5, 101000.0, 0.003)
    assert parse_order("Short ETH SL 4100") == OrderRequest("SHORT", "ETH", 4100.0)
    assert parse_order("/long BTC") == OrderRequest("LONG", "BTC", None)
    for bad in ("/long", "/long BTC 98500", "/long BTC sl", "/long BTC sl 98,500", "/long BTC sl 98.500.1",
                "/long BTC sl -5", "/long BTC sl nan", "/long BTC sl 1 sl 2", "/long <b> sl 5"):  # fmt: skip
        with pytest.raises(OrderError):
            parse_order(bad)


@pytest.mark.parametrize("side,sl,tp", [("LONG", 101, None), ("SHORT", 99, None), ("LONG", 80, None), ("LONG", 98, 101.5), ("SHORT", 102, 99)])
def test_bad_levels_are_rejected(side, sl, tp):
    with pytest.raises(OrderError):
        risk.check_levels(side, 100.0, sl, tp, 1.0)


def test_split_always_adds_up():
    for n in range(1, 2000):
        qty = round(n * 0.001, 3)
        assert sum(round(x / 0.001) for x in risk.split_legs(qty, 100, 0.001, 0.001, 5)) == n


def test_breakeven_really_pays_the_fees():
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        be = risk.breakeven_price(100, side, 0.0005)
        assert sign * (be - 100) > 0.0005 * (100 + be)


# ---------------------------------------------------------------- lệnh từ Telegram
def test_size_matches_risk_including_fees(client):
    p = client.make_plan(OrderRequest("LONG", "BTC", 98.0))
    assert p.risk_usdt == pytest.approx(50, abs=0.1) and not p.capped  # 0.5% của 10.000
    assert (p.tp1, p.tp2) == (102.0, 104.0)
    tight = client.make_plan(OrderRequest("LONG", "BTC", 99.95, risk_pct=0.01))
    assert tight.capped and tight.risk_pct < 0.01 and tight.margin <= 8000


@pytest.mark.parametrize("side,s", [("LONG", 1), ("SHORT", -1)])
def test_full_life_of_a_trade(client, side, s):
    ex = client.exchange
    ex.candles = [[0, 100, 101, 99, 100, 1]] * 100 + [[0, 0, 100 + s * 4.5 + 0.5, 100 + s * 4.5 - 0.5, 0, 1]] * 11
    open_(client, side, 100 - s * 2)
    total = abs(ex.qty())
    assert [p for p, _ in ex.of("SL")] == [100 - s * 2] and sum(q for _, q in ex.of("TP")) < total
    assert run(client) == ""  # không có gì lệch thì không làm gì

    ex.go(100 + s * 2)
    ex.log.clear()
    out = run(client)
    assert "khớp TP1" in out and f"@ {client.fmt(BTC, 100 + s * 2)}." in out and "rủi ro còn 0.5R" in out
    assert "(đặt" not in out  # TP limit khớp đúng giá đặt
    assert ex.log == [("place", "SL"), ("cancel", "SL")]
    assert ex.of("SL")[0][0] == 100 - s * 1  # còn nửa rủi ro, chưa về hòa vốn
    assert run(client) == ""

    ex.go(100 + s * 3)  # 1.5R
    assert "hòa vốn" in run(client)
    assert ex.of("SL")[0][0] == pytest.approx(100 + s * 0.12)

    ex.go(100 + s * 5)
    out = run(client)
    assert "khớp TP2" in out and "SL đuổi" in out
    assert ex.of("SL")[0][0] == 100 + s * 4 and ex.of("SL")[0][1] == pytest.approx(abs(ex.qty()))

    ex.incomes = [{"tranId": 1, "incomeType": "REALIZED_PNL", "income": "80", "time": time.time() * 1000},
                  {"tranId": 1, "incomeType": "COMMISSION", "income": "-5", "time": time.time() * 1000}]  # fmt: skip
    ex.go(100 + s * 4)
    assert ex.qty() == 0
    out = run(client)
    assert "+75.00 USDT (+1.50R)" in out
    assert not client.tracked and not ex.orders
    row = json.loads(client.cfg.state_file.with_name("hybrid_trades.jsonl").read_text())
    assert row["net_usdt"] == 75 and row["source"] == "telegram"
    assert (row["sl"], row["pnl"], row["fees"], row["funding"]) == (100 - s * 2, 80, -5, 0)  # SL ban đầu, không phải SL đuổi
    assert row["closed_ts"] >= row["opened_ts"]


def test_rejected_stop_closes_the_position(client):
    client.exchange.fail["SL"] = ccxt.InvalidOrder("no")
    with pytest.raises(OrderError, match="từ chối SL"):
        open_(client)
    assert client.exchange.qty() == 0


def test_entry_price_comes_from_the_real_position(client, monkeypatch):
    ex, real = client.exchange, client.exchange.create_order

    def slipped(symbol, type, side, amount, price=None, params=None):
        out = real(symbol, type, side, amount, price, params)
        if type == "market":
            ex.pos[symbol] = (ex.pos[symbol][0], 100.4)
            return {"id": "m", "status": "open", "filled": 0, "average": None}
        return out

    monkeypatch.setattr(ex, "create_order", slipped)
    open_(client)
    assert client.tracked[BTC]["entry"] == 100.4 and [p for p, _ in ex.of("TP")] == [102.8, 105.2]


def test_lost_entry_response_is_recovered_with_planned_stop(client):
    ex = client.exchange
    ex.fail["ENTRY_LOST"] = True
    with pytest.raises(ccxt.RequestTimeout):
        open_(client)
    assert ex.qty() > 0 and not ex.orders
    assert "mất phản hồi" in run(client, 3)
    assert ex.of("SL")[0][0] == 98.0 and len(ex.of("TP")) == 2


def test_open_is_refused(client):
    with pytest.raises(OrderError, match="vượt trần"):
        open_(client, risk_pct=0.02)
    client.set_paused(True)
    with pytest.raises(OrderError, match="tạm dừng"):
        open_(client)
    client.set_paused(False)
    open_(client)
    with pytest.raises(OrderError, match="đang có vị thế"):
        open_(client)


def test_restart_keeps_managing(client, hcfg):
    open_(client)
    again = build(hcfg, client.exchange)
    assert run(again) == ""
    client.exchange.go(102)
    assert "rủi ro còn 0.5R" in run(again)
    client.exchange.go(103)
    assert "hòa vốn" in run(again)


# ---------------------------------------------------------------- lệnh tay
def test_manual_position_gets_stop_and_targets(client):
    ex = client.exchange
    ex.create_order(BTC, "market", "buy", 3)
    assert client.cycle() == []  # vòng đầu chờ SL gắn kèm hiện ra
    assert "CHƯA có SL" in run(client, 1)
    assert ex.of("SL") == [(97.0, 3)] and [p for p, _ in ex.of("TP")] == [103.0, 106.0]  # 1.5 x ATR = 3
    assert run(client) == ""


def test_oversized_manual_position_gets_tighter_stop(client):
    ex = client.exchange
    ex.create_order(BTC, "market", "sell", 60)
    ex.margin_mode = "cross"
    out = run(client)
    sl, qty = ex.of("SL")[0]
    assert qty == 60 and 60 * risk.loss_per_unit(100, sl, 0.0005) == pytest.approx(100, abs=2)
    assert "CROSS" in out and "QUÁ RỦI RO" not in out
    assert "CROSS" not in run(client, 5)  # chỉ báo một lần


def test_manual_position_with_own_orders_is_respected(client):
    ex = client.exchange
    ex.create_order(BTC, "market", "buy", 60)
    ex.add(BTC, "SL", "sell", 0, 95.0, close_position=True)
    ex.add(BTC, "TP", "sell", 60, 110.0)
    ex.add(BTC, "SL", "sell", 5, 90.0, reduce=False)  # lệnh chờ MỞ short của người dùng
    out = run(client)
    assert "đã có SL của bạn" in out and "QUÁ RỦI RO" in out
    assert len(ex.orders) == 3
    ex._move(BTC, -60, True)
    run(client)
    assert [o["reduceOnly"] for o in ex.orders.values()] == [False]


def test_losing_manual_position_is_not_dumped(client):
    ex = client.exchange
    ex.create_order(BTC, "market", "buy", 3)
    ex.prices[BTC] = 90.0
    assert "lỗ sẵn" in run(client)
    assert ex.qty() == 3 and ex.of("SL") == [(87.0, 3)]


def test_removed_stop_is_restored_and_moved_stop_is_accepted(client):
    ex = client.exchange
    open_(client)
    ex.orders = {k: o for k, o in ex.orders.items() if o["kind"] != "SL"}
    assert "thiếu SL" in run(client)
    assert ex.of("SL")[0][0] == 98.0
    ex.orders = {k: o for k, o in ex.orders.items() if o["kind"] != "SL"}
    ex.add(BTC, "SL", "sell", ex.qty(), 99.0)
    assert "bạn tự đặt tại 99" in run(client)
    assert [p for p, _ in ex.of("SL")] == [99.0]


def test_cancelled_target_is_not_replaced(client):
    ex = client.exchange
    open_(client)
    oid = next(k for k, o in ex.orders.items() if o.get("triggerPrice", o["price"]) == 104)
    del ex.orders[oid]
    assert "TP2 đã bị hủy" in run(client)
    assert len(ex.of("TP")) == 1


@pytest.mark.parametrize("delta", [-9, 9])
def test_user_changes_size(client, delta):
    ex = client.exchange
    open_(client)
    ex._move(BTC, delta, delta < 0)
    run(client, 6)
    left = ex.qty()
    assert sum(q for _, q in ex.of("SL")) >= left - 1e-9 and len(ex.of("SL")) == 1
    assert sum(q for _, q in ex.of("TP")) == pytest.approx(left * 2 / 3, abs=0.01)
    ex.go(102)
    assert "khớp TP1" in run(client) and client.tracked[BTC]["qty"] == pytest.approx(ex.qty())


def test_flip_side_by_hand(client):
    ex = client.exchange
    open_(client)
    ex.pos[BTC] = (-2.0, 100.0)
    run(client, 3)
    assert client.tracked[BTC]["side"] == "SHORT"
    assert {o["side"] for o in ex.orders.values()} == {"buy"}


# ---------------------------------------------------------------- khóa lỗ ngày
def test_daily_loss_closes_everything_and_stays_locked(client, hcfg):
    ex = client.exchange
    open_(client)
    client.cycle()
    ex.equity = 9_690
    assert "ĐÓNG MÁY" not in run(client, 1) and ex.qty() > 0  # một lần đọc chưa đủ
    assert "ĐÓNG MÁY" in run(client, 1) and ex.qty() == 0
    ex.equity = 9_990
    again = build(hcfg, ex)  # khởi động lại vẫn khóa
    ex.create_order(ETH, "market", "buy", 1)
    run(again)
    assert ex.qty(ETH) == 0 and not ex.orders
    with pytest.raises(OrderError, match="lỗ ngày"):
        open_(again)


def test_zero_balance_reading_does_not_lock(client):
    client.cycle()
    client.exchange.equity = 0
    run(client, 3)
    assert not client.locked


def test_zero_mark_price_never_closes(client):
    open_(client)
    client.exchange.orders.clear()
    client.exchange.prices[BTC] = 0.0
    assert "chưa xử lý được" in run(client, 3)
    assert client.exchange.qty() > 0


def test_one_bad_symbol_does_not_block_the_other(client, monkeypatch):
    ex = client.exchange
    ex.create_order(BTC, "market", "buy", 1)
    ex.create_order(ETH, "market", "buy", 1)
    real = ex.fetch_open_orders
    monkeypatch.setattr(ex, "fetch_open_orders", lambda s, params=None: 1 / 0 if s == BTC else real(s, params))
    assert run(client, 4).count("chưa xử lý được") == 1
    assert ex.of("SL", ETH)


def test_income_pages_without_double_counting(client, monkeypatch):
    rows = [{"tranId": i, "incomeType": "REALIZED_PNL", "income": "1", "time": 1000 + i // 10} for i in range(2500)]
    monkeypatch.setattr(client.exchange, "fapiPrivateGetIncome", lambda p: [r for r in rows if r["time"] >= p["startTime"]][: p["limit"]], raising=False)
    assert client.income(0)["REALIZED_PNL"] == 2500


# ---------------------------------------------------------------- Telegram
class FakeTg:
    def __init__(self):
        self.sent, self.cleared = [], []

    def send(self, text, buttons=None, keyboard=None, silent=False, ttl=None):
        self.sent.append((text, buttons))

    def edit_buttons(self, mid, buttons):
        self.cleared.append((mid, buttons))

    def press(self, app, index=0):
        buttons = next(b for _, b in reversed(self.sent) if b)
        app.handle(Incoming(buttons[0][index][1], True, 1))


@pytest.fixture
def app(client, hcfg):
    return App(hcfg, client, FakeTg())


def test_order_needs_confirmation_and_token_works_once(app):
    ex = app.client.exchange
    app.handle(Incoming("/long BTC sl 98"))
    assert ex.qty() == 0 and "0.50%" in app.tg.sent[-1][0]
    plan_button = app.tg.sent[-1][1][0][0][1]
    app.tg.press(app)
    size = ex.qty()
    assert size > 0 and "Đã mở LONG BTC" in app.tg.sent[-1][0]
    app.handle(Incoming(plan_button, True, 1))
    assert ex.qty() == size and "hết hạn" in app.tg.sent[-1][0]


def test_auto_stop_follows_structure_within_limits():
    bars = lambda lo, hi: np.array([[0, 100, hi, lo, 100, 1, 1]] * 20, float)  # noqa: E731
    assert auto_stop("LONG", 100, bars(97, 101), 2) == 96.5 and auto_stop("SHORT", 100, bars(97, 103), 2) == 103.5
    assert auto_stop("LONG", 100, bars(99.9, 101), 2) == 98 and auto_stop("SHORT", 100, bars(99, 150), 2) == 106


@pytest.mark.parametrize("data,sl", [
    ("trade:long:BTC:", 96.5), ("trade:short:BTC:", 103.5),  # bot tự tính
    ("trade:long:BTC:97.5", 97.5),  # theo cảnh báo
    ("trade:long:BTC:80", 96.5), ("trade:short:BTC:100.1", 103.5),  # SL cảnh báo quá xa hoặc quá sát
])  # fmt: skip
def test_alert_button_fills_stop_and_still_asks(app, monkeypatch, data, sl):
    monkeypatch.setattr("hybrid.app.fetch_bars", lambda base: np.array([[0, 100, 103, 97, 100, 1, 1]] * 20, float))
    monkeypatch.setattr("hybrid.app.compute_levels", lambda kind, bars: Levels(100.0, {}, 2.0, 2.0))
    app.handle(Incoming(data, True, 1))
    ex = app.client.exchange
    assert ex.qty() == 0 and "0.50%" in app.tg.sent[-1][0]
    app.tg.press(app)
    assert ex.of("SL") == [(sl, abs(ex.qty()))] and len(ex.of("TP")) == 2 and (ex.qty() > 0) == ("long" in data)


def test_dead_setup_and_typed_order_without_stop(app, monkeypatch):
    monkeypatch.setattr("hybrid.app.fetch_bars", lambda base: np.array([[0, 100, 103, 97, 100, 1, 1]] * 20, float))
    monkeypatch.setattr("hybrid.app.compute_levels", lambda kind, bars: Levels(100.0, {}, 2.0, 2.0))
    app.handle(Incoming("trade:long:BTC:101", True, 1))
    assert "không còn hiệu lực" in app.tg.sent[-1][0]
    app.handle(Incoming("/long BTC"))
    assert "96.5" in app.tg.sent[-1][0] and "tự tính" in app.tg.sent[-1][0]
    app.handle(Incoming("/long DOGE"))
    assert "không có trong danh sách" in app.tg.sent[-1][0]


def test_cancel_expiry_and_price_drift(app, monkeypatch):
    ex = app.client.exchange
    app.handle(Incoming("/long BTC sl 98"))
    app.tg.press(app, 1)
    assert "Đã hủy" in app.tg.sent[-1][0]
    app.handle(Incoming("/long BTC sl 98"))
    ex.prices[BTC] = 101.0
    app.tg.press(app)
    assert ex.qty() == 0 and "101" in app.tg.sent[-1][0]
    real = time.time
    monkeypatch.setattr("hybrid.app.time.time", lambda: real() + 61)
    app.tg.press(app)
    assert ex.qty() == 0 and "hết hạn" in app.tg.sent[-1][0]


def test_close_buttons_and_status(app):
    ex = app.client.exchange
    app.handle(Incoming("/long BTC sl 98"))
    app.tg.press(app)
    app.tg.press(app, 0)  # SL hòa vốn khi giá chưa chạy
    assert "Chưa dời SL" in app.tg.sent[-1][0]
    app.handle(Incoming("📊 Trạng thái"))
    assert "LONG BTC" in app.tg.sent[-1][0]
    app.tg.press(app, 1)
    assert ex.qty() > 0 and "Đóng toàn bộ" in app.tg.sent[-1][0]
    app.tg.press(app)
    assert ex.qty() == 0
    for text in ("💰 PnL", "/start", "", "/", "⏸ Tạm dừng", "▶️ Mở lại", "🧯 Đóng hết"):
        app.handle(Incoming(text))
        assert "🚨" not in app.tg.sent[-1][0]


def test_only_owner_in_private_chat_and_fresh(monkeypatch):
    tg = Telegram("SECRET", 7)
    msg = lambda uid=7, kind="private", date=1000: {"message": {"from": {"id": uid}, "chat": {"type": kind}, "date": date, "text": "hi"}}  # noqa: E731
    assert tg.parse(msg(), 1001) == Incoming("hi")
    for bad in (msg(8), msg(kind="group"), msg(date=900), {}):
        assert tg.parse(bad, 1001) is None
    press = {"callback_query": {"id": "q", "from": {"id": 8}, "data": "ok:x", "message": {"chat": {"type": "private"}, "message_id": 5}}}
    assert tg.parse(press, 1001) is None
    press["callback_query"]["from"]["id"] = 7
    assert tg.parse(press, 1001) == Incoming("ok:x", True, 5)
    assert Telegram("SECRET", 0).parse(msg(0), 1001) is None


def test_messages_survive_a_long_outage_but_old_alerts_do_not(monkeypatch):
    clock, sent = [1000.0], []
    monkeypatch.setattr("hybrid.telegram.time.time", lambda: clock[0])
    monkeypatch.setattr("hybrid.telegram.time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    tg = Telegram("SECRET", 7)

    def call(method, params, timeout=10):
        if clock[0] < 3000:
            raise ConnectionError("x")
        sent.append(params["text"])
        return {"ok": True}

    monkeypatch.setattr(tg, "call", call)
    tg.send("quan trọng")
    tg.send("cảnh báo", ttl=900)
    while not tg._outbox.empty():
        tg._deliver(*tg._outbox.get())
    assert len(sent) == 1 and sent[0].startswith("quan trọng") and "gửi trễ" in sent[0]


def test_network_errors_do_not_leak_the_token(monkeypatch):
    import requests

    def boom(url, **k):
        raise requests.ConnectionError(url)

    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(ConnectionError) as err:
        Telegram("SECRET", 7).call("getMe", {})
    assert "SECRET" not in str(err.value) and err.value.__suppress_context__


# ---------------------------------------------------------------- TP limit, khớp từng phần, nút cũ
def test_targets_are_reduce_only_limits_and_report_the_real_fill(client):
    ex = client.exchange
    open_(client)
    tps = [o for o in ex.orders.values() if o["kind"] == "TP"]
    assert tps and all(o["type"] == "limit" and o["reduceOnly"] and "triggerPrice" not in o for o in tps)
    tp1 = min(tps, key=lambda o: o["price"])
    ex._move(BTC, -tp1["amount"], True)  # khớp ở giá tốt hơn giá đặt
    ex.filled[tp1["id"]] = 102.3
    del ex.orders[tp1["id"]]
    ex.prices[BTC] = 102.3
    out = run(client)
    assert "khớp TP1" in out and "@ 102.3 (đặt 102)" in out


def test_partly_filled_target_is_not_a_size_change(client):
    ex = client.exchange
    open_(client)
    tp1 = min((o for o in ex.orders.values() if o["kind"] == "TP"), key=lambda o: o["price"])
    part = round(tp1["amount"] / 2, 3)
    ex._move(BTC, -part, True)
    tp1["filled"] = part
    ex.prices[BTC] = 102.0
    out = run(client, 4)
    assert "khối lượng đổi" not in out and "khớp TP1" not in out
    assert len(ex.of("TP")) == 2


def test_old_alert_button_is_refused(app, monkeypatch):
    monkeypatch.setattr("hybrid.app.fetch_bars", lambda base: np.array([[0, 100, 103, 97, 100, 1, 1]] * 20, float))
    monkeypatch.setattr("hybrid.app.compute_levels", lambda kind, bars: Levels(100.0, {}, 2.0, 2.0))
    now = time.time()
    app.handle(Incoming(f"trade:long:BTC:97.5:{int(now - 16 * 60)}", True, 9))
    assert "16 phút" in app.tg.sent[-1][0] and app.tg.cleared == [(9, [])]
    app.handle(Incoming("trade:long:BTC:97.5", True, 9, now - 20 * 60))  # nút kiểu cũ: dựa vào giờ gửi tin
    assert "20 phút" in app.tg.sent[-1][0]
    app.handle(Incoming(f"trade:long:BTC:97.5:{int(now - 60)}", True, 9))
    assert "0.50%" in app.tg.sent[-1][0]


# ---------------------------------------------------------------- một TP cho cả lệnh (mặc định, cho tài khoản nhỏ)
@pytest.fixture
def single(hcfg, monkeypatch):
    monkeypatch.setattr(exchange_client.time, "sleep", lambda s: None)
    return build(replace(hcfg, split_tp=False), Exchange())


@pytest.mark.parametrize("side,s", [("LONG", 1), ("SHORT", -1)])
def test_one_target_for_the_whole_position(single, side, s):
    ex = single.exchange
    open_(single, side, 100 - s * 2)
    total = abs(ex.qty())
    assert ex.of("TP") == [(100 + s * 4, total)]  # một lệnh limit ở 2R cho toàn bộ khối lượng
    assert "TP " in single.describe(single.tracked[BTC]) and "TP1" not in single.describe(single.tracked[BTC])

    ex.go(100 + s * 2)  # 1R: SL còn nửa rủi ro
    assert "rủi ro còn 0.5R" in run(single) and ex.of("SL")[0][0] == 100 - s * 1
    ex.go(100 + s * 3)  # 1.5R: hòa vốn
    assert "hòa vốn" in run(single) and ex.of("SL")[0][0] == pytest.approx(100 + s * 0.12)
    ex.go(100 + s * 4)
    assert ex.qty() == 0
    out = run(single)
    assert "đã đóng" in out and not single.tracked and not ex.orders  # TP khớp hết thì báo đóng lệnh kèm R


def test_one_target_proposal_and_too_small_account(single):
    tg = FakeTg()
    a = App(single.h, single, tg)
    a.propose(OrderRequest("LONG", "BTC", 98.0))
    text = tg.sent[-1][0]
    assert "TP 104 cho cả lệnh" in text and "tới 1R thì SL còn 0.5R" in text and "TP1" not in text
    single.exchange.equity = 20.0  # 0.5% của 20 USDT = 0.10 USDT, chưa đủ cho lệnh 5 USDT nhỏ nhất của sàn
    with pytest.raises(OrderError, match=r"Lệnh nhỏ nhất sàn cho phép \(0.05 BTC ≈ 5.00 USDT\) chạm SL sẽ lỗ 0.10 USDT \(0.52% vốn\), quá mức 0.50%"):
        single.make_plan(OrderRequest("LONG", "BTC", 98.0))


def test_split_is_opt_in(monkeypatch):
    monkeypatch.setenv("HYBRID_SPLIT_TP", "")
    assert not HybridConfig.from_env(require_credentials=False).split_tp
    monkeypatch.setenv("HYBRID_SPLIT_TP", "1")
    assert HybridConfig.from_env(require_credentials=False).split_tp


def test_percent_stop_is_parsed():
    assert parse_order("/short ANT sl 1.5%") == OrderRequest("SHORT", "ANT", None, sl_pct=0.015)
    assert parse_order("/long btc sl 2% tp 105") == OrderRequest("LONG", "BTC", None, 105.0, sl_pct=0.02)
    for bad in ("/short ANT sl %", "/short ANT sl 1.5%%", "/short ANT tp 2%", "/short ANT risk 1%"):
        with pytest.raises(OrderError):
            parse_order(bad)


def test_full_account_short_with_stop_one_and_a_half_percent_away(single):
    """Lệnh dự định trên tài khoản thật: 20 USDT, SHORT cả vốn, SL cách 1.5%, tức mất khoảng 1.5% vốn nếu chạm SL."""
    c = build(replace(single.h, risk_pct=0.015, max_risk_pct=0.015), single.exchange)
    c.exchange.equity, c.exchange.prices[BTC] = 20.0, 157.33
    tg = FakeTg()
    a = App(c.h, c, tg)
    a.handle(Incoming("/short BTC sl 1.5%"))
    text = tg.sent[-1][0]
    assert "SL <b>159.69</b> (1.50%)" in text and "tự tính" not in text and "Không đủ ký quỹ" not in text
    plan = c.make_plan(parse_order("/short BTC sl 1.5%"))
    assert plan.risk_usdt <= 0.30 and plan.risk_pct == pytest.approx(0.015, abs=0.0005)
    assert 18 < plan.notional < 20 and plan.legs == (0.0, plan.qty, 0.0) and plan.tp2 == pytest.approx(157.33 - 2 * (159.69 - 157.33))
    c.exchange.prices[BTC] = 157.6  # giá đổi (dưới 0.25R) trước khi bấm xác nhận: SL tính lại để vẫn cách 1.5%
    tg.press(a)
    st = c.tracked[BTC]
    assert st["sl"] == pytest.approx(157.6 * 1.015, abs=0.01) and c.exchange.of("SL")[0][1] == pytest.approx(abs(c.exchange.qty()))
    assert len(c.exchange.of("TP")) == 1


def test_real_account_defaults():
    h = HybridConfig.from_env(require_credentials=False)
    assert (h.risk_pct, h.max_risk_pct, h.split_tp) == (0.015, 0.015, False)
