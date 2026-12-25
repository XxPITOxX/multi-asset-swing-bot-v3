"""
Phần giao dịch của bot hybrid: mở lệnh theo rủi ro, giữ SL/TP, nhận quản lý lệnh tay, khóa lỗ ngày.

Nguyên tắc:
- Mọi lệnh gọi sàn chạy trên một luồng. Mỗi vòng `cycle()` đối chiếu sàn với kế hoạch đã lưu rồi sửa phần lệch.
- SL mới luôn đặt TRƯỚC khi hủy SL cũ. Thiếu SL thì tự đặt lại, kể cả khi người dùng xóa tay.
- TP người dùng tự hủy thì tôn trọng, không đặt lại.
- Vị thế và lệnh chờ đọc ở hai lần gọi API khác nhau, nên thay đổi khó hiểu phải thấy hai vòng liên tiếp mới xử lý.
"""
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config import classify_asset_category
from exchange_client import PENDING_ENTRY_TIMEOUT_SECONDS, MultiAssetFuturesClientV3
from hybrid import risk
from hybrid.config import TRADES_FILE, HybridConfig
from hybrid.risk import OrderError, OrderRequest, side_sign
from risk_guard import is_blocked, update_daily_guard

logger = logging.getLogger("hybrid")
TRAIL_REFRESH_SECONDS = 60


@dataclass(frozen=True)
class Event:
    text: str
    symbol: str = ""  # có mã thì tin nhắn kèm nút quản lý vị thế
    silent: bool = False


@dataclass(frozen=True)
class Plan:
    symbol: str
    side: str
    entry: float
    sl: float
    qty: float
    legs: tuple[float, float, float]
    tp1: float
    tp2: float
    custom_tp2: Optional[float]
    risk_usdt: float
    risk_pct: float
    notional: float
    margin: float
    fee_r: float
    capped: bool


def short(symbol: str) -> str:
    return symbol.split("/")[0]


class HybridClient(MultiAssetFuturesClientV3):
    def __init__(self, cfg: HybridConfig):
        super().__init__(cfg.base)
        self.h = cfg
        self._state = self._load()
        self._seen: dict[str, int] = {}  # số vòng liên tiếp thấy cùng một bất thường
        self._trail_at: dict[str, float] = {}
        self._alerted: set[tuple[str, str]] = set()  # (loại cảnh báo, mã) đã gửi cho vị thế hiện tại

    # ---------------------------------------------------------------- trạng thái
    def _load(self) -> dict:
        state = {"positions": {}, "guard": {}, "paused": False, "brief_day": "", "focus": {}}
        path = self.cfg.state_file
        if path.exists():
            try:
                state.update(json.loads(path.read_text(encoding="utf-8")))
            except ValueError:
                os.replace(path, path.with_suffix(".corrupt.json"))
                logger.error("File trạng thái hỏng, đã cất riêng. Vị thế đang mở sẽ được nhận lại như lệnh tay.")
        return state

    def save(self) -> None:
        tmp = self.cfg.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        os.replace(tmp, self.cfg.state_file)

    def _delete_symbol_state(self, symbol: str) -> None:  # `_submit_entry` cũng gọi khi sàn từ chối lệnh mở
        if self.tracked.pop(symbol, None) is not None:
            self.save()

    @property
    def tracked(self) -> dict:
        return self._state["positions"]

    @property
    def guard(self) -> dict:
        return self._state["guard"]

    @property
    def paused(self) -> bool:
        return bool(self._state["paused"])

    def set_paused(self, value: bool) -> None:
        self._state["paused"] = value
        self.save()

    @property
    def brief_day(self) -> str:
        return self._state["brief_day"]

    def focus(self, day: str) -> Optional[list[str]]:
        """Các mã được canh trong ngày `day` (VN), hoặc None nếu chưa chọn."""
        chosen = self._state["focus"]
        return list(chosen["symbols"]) if chosen.get("day") == day else None

    def set_focus(self, day: str, symbols: list[str]) -> None:
        self._state["focus"] = {"day": day, "symbols": symbols}
        self.save()

    def mark_brief_sent(self, day: str) -> None:
        self._state["brief_day"] = day
        self.save()

    @property
    def locked(self) -> bool:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.guard.get("day") == today and is_blocked(self.guard, self.h.daily_loss_pct)

    # ---------------------------------------------------------------- đọc sàn
    def wallet(self) -> dict:
        info = self.exchange.fetch_balance()["info"]
        return {"equity": float(info["totalMarginBalance"]), "free": float(info["availableBalance"])}

    def positions(self) -> dict[str, dict]:
        out = {}
        for p in self.exchange.fetch_positions():
            qty = abs(float(p.get("contracts") or 0))
            if qty:
                out[p["symbol"]] = {
                    "symbol": p["symbol"], "side": (p.get("side") or "").upper(), "qty": qty,
                    "entry": float(p.get("entryPrice") or 0), "mark": float(p.get("markPrice") or 0),
                    "pnl": float(p.get("unrealizedPnl") or 0), "margin_mode": str(p.get("marginMode") or "").lower(),
                }  # fmt: skip
        return out

    def price(self, symbol: str) -> float:
        value = float(self.exchange.fetch_ticker(symbol).get("last") or 0)
        if value <= 0:
            raise ConnectionError(f"Không đọc được giá {short(symbol)}")
        return value

    def _closed_15m(self, symbol: str, n: int) -> list:
        return self.exchange.fetch_ohlcv(symbol, timeframe="15m", limit=n + 1)[:-1]

    def atr15(self, symbol: str) -> float:
        bars = self._closed_15m(symbol, 100)
        return risk.atr([b[2] for b in bars], [b[3] for b in bars], [b[4] for b in bars])

    def _exit_orders(self, symbol: str, side: str) -> tuple[list[dict], list[dict]]:
        """(SL, TP) đang chờ của vị thế. Không tính lệnh chờ MỞ vị thế của người dùng."""
        close_side = "sell" if side == "LONG" else "buy"
        sls, tps = [], []
        for o in self.fetch_symbol_open_orders(symbol):
            if str(o.get("side") or "").lower() == close_side and self._is_reduce(o):
                (sls if self._order_kind(o) == "SL" else tps).append(o)
        return sls, tps

    @staticmethod
    def _is_reduce(order: dict) -> bool:
        info = order.get("info") or {}
        flags = (order.get("reduceOnly"), info.get("reduceOnly"), info.get("closePosition"))
        return any(str(f).lower() == "true" for f in flags)

    @staticmethod
    def _covers(order: dict) -> float:
        if str((order.get("info") or {}).get("closePosition")).lower() == "true":
            return float("inf")
        return float(order.get("amount") or 0)

    @staticmethod
    def _trigger(order: dict) -> float:
        return float(order.get("triggerPrice") or order.get("stopPrice") or 0)

    def _loosest(self, sls: list[dict], side: str) -> dict:
        """SL xa nhất: mức mà toàn bộ vị thế chắc chắn đã thoát."""
        return min(sls, key=lambda o: side_sign(side) * self._trigger(o))

    def _cancel_exits(self, symbol: str) -> None:
        for o in self.fetch_symbol_open_orders(symbol):
            if self._is_reduce(o):
                self._cancel_order(symbol, o)

    def fmt(self, symbol: str, price: float) -> str:
        return f"{self.round_price(symbol, price):,.10g}"

    def kinds(self) -> dict[str, str]:
        """Mã ngắn -> loại tài sản (CRYPTO, COMMODITY, TRADFI)."""
        out = {}
        for s in self.valid_watchlist:
            info = self.markets[s].get("info") or {}
            out[short(s)] = classify_asset_category(s, str(info.get("underlyingType") or ""))
        return out

    # ---------------------------------------------------------------- mở lệnh từ Telegram
    def make_plan(self, req: OrderRequest) -> Plan:
        symbol = next((s for s in self.valid_watchlist if short(s) == req.base), None)
        if symbol is None:
            raise OrderError(f"{req.base} không có trong danh sách: {', '.join(short(s) for s in self.valid_watchlist)}.")
        risk_pct = req.risk_pct if req.risk_pct is not None else self.h.risk_pct
        if risk_pct > self.h.max_risk_pct:
            raise OrderError(f"Rủi ro {risk_pct:.2%} vượt trần {self.h.max_risk_pct:.2%} mỗi lệnh.")
        self._check_can_open(symbol)

        entry = self.price(symbol)
        sl = self.round_price(symbol, req.sl if req.sl is not None else entry * (1 - side_sign(req.side) * req.sl_pct))
        risk.check_levels(req.side, entry, sl, req.tp2, self.h.tp1_r)
        w = self.wallet()
        lev, bracket = self.get_effective_leverage_and_max_notional(symbol)
        free = max(0.0, w["free"] - w["equity"] * self.cfg.portfolio_reserve_ratio)
        max_notional = min(free * lev, bracket * 0.95 if bracket else float("inf"))
        raw, capped = risk.position_size(entry, sl, w["equity"] * risk_pct, self.h.fee_rate, max_notional)
        step = self.amount_step(symbol)
        min_notional, min_qty = self.get_symbol_limits(symbol)
        qty = risk.floor_step(raw, step)
        if qty < min_qty or qty * entry < min_notional:
            smallest = risk.ceil_step(max(min_qty, min_notional / entry), step)
            least = smallest * risk.loss_per_unit(entry, sl, self.h.fee_rate)
            raise OrderError(
                f"Lệnh nhỏ nhất sàn cho phép ({smallest:g} {req.base} ≈ {smallest * entry:,.2f} USDT) chạm SL sẽ lỗ {least:,.2f} USDT "
                f"({least / w['equity']:.2%} vốn), quá mức {risk_pct:.2%}. Chọn SL gần hơn hoặc mã khác."
            )
        sign, dist = side_sign(req.side), abs(entry - sl)
        loss = qty * risk.loss_per_unit(entry, sl, self.h.fee_rate)
        return Plan(
            symbol=symbol, side=req.side, entry=entry, sl=sl, qty=qty,
            legs=self._split(symbol, qty, entry),
            tp1=entry + sign * self.h.tp1_r * dist, tp2=req.tp2 or entry + sign * self.h.tp2_r * dist,
            custom_tp2=req.tp2, risk_usdt=loss, risk_pct=loss / w["equity"], notional=qty * entry,
            margin=qty * entry / lev, fee_r=risk.fee_in_r(entry, sl, self.h.fee_rate), capped=capped,
        )  # fmt: skip

    def _check_can_open(self, symbol: str) -> None:
        if self.locked:
            raise OrderError("⛔ Đã chạm giới hạn lỗ ngày. Không mở lệnh mới tới 7h sáng VN.")
        if self.paused:
            raise OrderError("Bot đang tạm dừng mở lệnh. Bấm ▶️ Mở lại để tiếp tục.")
        in_use = set(self.positions()) | set(self.tracked)
        if symbol in in_use:
            raise OrderError(f"{short(symbol)} đang có vị thế. Bot không nhồi thêm lệnh cùng mã.")
        if len(in_use) >= self.h.max_positions:
            raise OrderError(f"Đã đủ {self.h.max_positions} vị thế cùng lúc.")

    def open_plan(self, plan: Plan) -> Event:
        symbol, side = plan.symbol, plan.side
        self._ensure_symbol_leverage_and_margin(symbol)
        self._cancel_exits(symbol)
        st = self._new_state(symbol, side, plan.entry, plan.qty, plan.sl, "telegram")
        st["confirmed"], st["custom_tp2"] = False, plan.custom_tp2
        self.tracked[symbol] = st
        self.save()  # ghi trước khi gửi: mất phản hồi hay tắt bot giữa chừng thì vòng sau vẫn biết SL cần có

        entry_side = "buy" if side == "LONG" else "sell"
        order = self._submit_entry(symbol, entry_side, plan.qty, side, f"hy-{uuid.uuid4().hex[:28]}")
        qty = float(order.get("filled") or 0) or plan.qty
        self._confirm_entry(st, qty, float(order.get("average") or plan.entry))
        try:
            self._place_sl(st, qty, st["sl"])
        except Exception:
            logger.exception(f"[{symbol}] Không đặt được SL, đóng ngay vị thế")
            self._close_market(symbol, side, qty)
            raise OrderError(f"🚨 {short(symbol)}: sàn từ chối SL nên bot đã đóng ngay vị thế vừa mở.") from None
        # Sàn thường chưa trả giá khớp trong phản hồi lệnh, nên đọc lại từ vị thế rồi mới tính TP
        try:
            real = self.positions().get(symbol)
        except Exception as exc:
            logger.warning(f"[{symbol}] Chưa đọc lại được giá vào thật: {exc}")
            real = None
        if real and real["side"] == side:
            self._confirm_entry(st, real["qty"], real["entry"])
        self._place_legs(st, st["entry"])
        return Event(f"✅ <b>Đã mở {side} {short(symbol)}</b>\n{self.describe(st)}", symbol)

    def _new_state(self, symbol: str, side: str, entry: float, qty: float, sl: float, source: str) -> dict:
        return {
            "symbol": symbol, "side": side, "entry": entry, "qty": qty, "init_qty": qty, "sl": sl, "init_sl": sl, "sl_id": "",
            "r_dist": abs(entry - sl), "risk_usdt": qty * risk.loss_per_unit(entry, sl, self.h.fee_rate),
            "legs": [], "custom_tp2": None, "be_done": False, "risk_cut": False, "source": source, "opened_ts": time.time(),
            "confirmed": True,
        }  # fmt: skip

    def _confirm_entry(self, st: dict, qty: float, entry: float) -> None:
        """Khớp xong mới biết giá và khối lượng thật, nên R, TP và rủi ro tính lại từ đó."""
        st.update(entry=entry, qty=qty, init_qty=qty, confirmed=True, r_dist=abs(entry - st["sl"]))
        st["risk_usdt"] = qty * risk.loss_per_unit(entry, st["sl"], self.h.fee_rate)
        st["legs"] = self._build_legs(st)
        self.save()

    def _split(self, symbol: str, qty: float, entry: float) -> tuple[float, float, float]:
        """(TP1, TP2, phần SL đuổi). Mặc định một TP cho cả lệnh: tài khoản nhỏ chia ba thì mỗi phần dưới mức tối thiểu của sàn."""
        if not self.h.split_tp:
            return 0.0, qty, 0.0
        min_notional, min_qty = self.get_symbol_limits(symbol)
        return risk.split_legs(qty, entry, self.amount_step(symbol), min_qty, min_notional)

    def _tp(self, leg: dict) -> str:
        return f"TP{leg['n']}" if self.h.split_tp else "TP"

    def _build_legs(self, st: dict) -> list[dict]:
        q1, q2, _ = self._split(st["symbol"], st["qty"], st["entry"])
        sign = side_sign(st["side"])
        tp1 = st["entry"] + sign * self.h.tp1_r * st["r_dist"]
        tp2 = st["custom_tp2"] or st["entry"] + sign * self.h.tp2_r * st["r_dist"]
        return [
            {"n": n, "qty": q, "price": self.round_price(st["symbol"], p), "id": "", "status": "pending"}
            for n, q, p in ((1, q1, tp1), (2, q2, tp2))
            if q > 0
        ]

    # ---------------------------------------------------------------- SL / TP
    def _place_sl(self, st: dict, qty: float, price: float, replace: Optional[list[dict]] = None) -> None:
        order = self.place_protective_trigger(st["symbol"], "SL", st["side"], qty, price)
        st["sl"], st["sl_id"] = self.round_price(st["symbol"], price), str(order.get("id"))
        self.save()
        for old in replace or []:
            self._cancel_order(st["symbol"], old)

    def _place_legs(self, st: dict, price: float) -> list[str]:
        """Đặt các TP còn chờ. Giá đã vượt mức thì chốt luôn phần đó. Lỗi thì để vòng sau thử lại."""
        notes = []
        for leg in (x for x in st["legs"] if x["status"] == "pending"):
            try:
                if side_sign(st["side"]) * (price - leg["price"]) >= 0:
                    self._close_market(st["symbol"], st["side"], leg["qty"])
                    leg.update(status="open", id="market")
                    notes.append(f"giá đã qua {self._tp(leg)} nên chốt phần đó theo thị trường")
                else:
                    order = self._place_tp(st, leg)
                    leg.update(status="open", id=str(order.get("id")))
            except Exception as exc:
                logger.warning(f"[{st['symbol']}] Chưa đặt được {self._tp(leg)}: {exc}")
            self.save()
        return notes

    def _place_tp(self, st: dict, leg: dict) -> dict:
        """TP là lệnh LIMIT reduce-only: chỉ khớp ở đúng giá TP hoặc tốt hơn.
        Lệnh TP kích hoạt theo mark price rồi khớp market từng trượt hơn 1 điểm trên SPY (sổ lệnh Binance rất mỏng)."""
        symbol = st["symbol"]
        params = self._position_params(st["side"], is_reduce=True)
        params["timeInForce"] = "GTC"
        side = "sell" if st["side"] == "LONG" else "buy"
        return self.exchange.create_order(
            symbol, "limit", side, self.round_amount(symbol, leg["qty"]), self.round_price(symbol, leg["price"]), params
        )

    def _fill_price(self, symbol: str, leg: dict) -> float:
        """Giá khớp thật của một TP, đọc không được thì lấy giá đặt."""
        if leg["id"] in ("", "market"):
            return leg["price"]
        try:
            order = self.exchange.fetch_order(leg["id"], symbol)
            return float(order.get("average") or order.get("price") or leg["price"])
        except Exception as exc:
            logger.warning(f"[{symbol}] Chưa đọc được giá khớp {self._tp(leg)}: {exc}")
            return leg["price"]

    def _cut_risk(self, st: dict, pos: dict, sls: list[dict]) -> bool:
        """Sau TP1: SL dời lên còn `tp1_stop_r` rủi ro. False nếu SL hiện tại đã tốt hơn hoặc giá chưa cho phép."""
        sign = side_sign(st["side"])
        target = self.round_price(st["symbol"], st["entry"] - sign * self.h.tp1_stop_r * st["r_dist"])
        if sign * (target - st["sl"]) <= 0:
            st["risk_cut"] = True
            self.save()
            return False
        if sign * (pos["mark"] - target) <= 0:
            return False
        self._place_sl(st, pos["qty"], target, replace=sls)
        st["risk_cut"] = True
        self.save()
        return True

    def _breakeven(self, st: dict) -> float:
        return self.round_price(st["symbol"], risk.breakeven_price(st["entry"], st["side"], self.h.fee_rate))

    def move_to_breakeven(self, symbol: str) -> Event:
        pos, st = self.positions().get(symbol), self.tracked.get(symbol)
        if not pos or not st:
            raise OrderError(f"{short(symbol)} không còn vị thế.")
        if not self._try_breakeven(st, pos, self._exit_orders(symbol, pos["side"])[0]):
            raise OrderError(
                f"Chưa dời SL {short(symbol)}: giá phải vượt điểm hòa vốn {self.fmt(symbol, self._breakeven(st))}, "
                f"hoặc SL hiện tại {self.fmt(symbol, st['sl'])} đã tốt hơn."
            )
        return Event(f"🛡 {short(symbol)}: SL đã về hòa vốn {self.fmt(symbol, st['sl'])} (đã tính phí).", symbol)

    def _try_breakeven(self, st: dict, pos: dict, sls: list[dict]) -> bool:
        sign, be = side_sign(st["side"]), self._breakeven(st)
        if sign * (be - st["sl"]) <= 0:
            st["be_done"] = True
            return False
        if sign * (pos["mark"] - be) <= 0:
            return False
        self._place_sl(st, pos["qty"], be, replace=sls)
        st["be_done"] = True
        self.save()
        return True

    # ---------------------------------------------------------------- vòng giám sát
    def cycle(self) -> list[Event]:
        events: list[Event] = []
        wallet, positions = self.wallet(), self.positions()
        self._update_guard(wallet["equity"], events)
        if self.locked:
            self._flatten(positions, events)
        else:
            for symbol, pos in positions.items():
                if symbol not in self.markets:
                    continue
                try:
                    self._reconcile(pos, wallet["equity"], events)
                    self._alerted.discard(("error", symbol))
                except Exception as exc:
                    logger.exception(f"[{symbol}] Lỗi khi giữ vị thế")
                    self._alert_once(
                        "error", symbol, events,
                        f"🚨 <b>{short(symbol)}</b>: bot chưa xử lý được SL/TP ({type(exc).__name__}). "
                        "Đang thử lại liên tục, bạn nên mở Binance kiểm tra.",
                    )  # fmt: skip
        for symbol in list(self.tracked):
            if symbol in positions:
                self._seen.pop(f"gone:{symbol}", None)
            else:
                self._finalize(symbol, events)
        self._alerted = {a for a in self._alerted if a[1] in positions}
        return events

    def _alert_once(self, kind: str, symbol: str, events: list[Event], text: str) -> None:
        if (kind, symbol) not in self._alerted:
            self._alerted.add((kind, symbol))
            events.append(Event(text, symbol))

    def _twice(self, key: str) -> bool:
        """True khi cùng một bất thường xuất hiện ở hai vòng liên tiếp."""
        self._seen[key] = self._seen.get(key, 0) + 1
        if self._seen[key] >= 2:
            del self._seen[key]
            return True
        return False

    def _update_guard(self, equity: float, events: list[Event]) -> None:
        if equity <= 0:
            return
        was = self.locked
        new = update_daily_guard(self.guard, equity, time.time(), self.h.daily_loss_pct)
        if new["tripped"] and not was:
            if not self._twice("guard"):  # một lần đọc số dư sai không được phép đóng hết lệnh
                new = {**new, "tripped": False}
        else:
            self._seen.pop("guard", None)
        if new != self.guard:
            self._state["guard"] = new
            self.save()
        if self.locked and not was:
            events.append(Event(
                f"⛔⛔ <b>ĐẠT GIỚI HẠN LỖ NGÀY, ĐÓNG MÁY</b>\nTài sản {equity:,.2f} / đầu ngày {new['start_equity']:,.2f} "
                f"USDT ({equity / new['start_equity'] - 1:+.2%}).\n"
                "Bot đang đóng hết vị thế và sẽ đóng mọi lệnh mới tới 7h sáng VN."
            ))  # fmt: skip

    def _flatten(self, positions: dict, events: list[Event]) -> None:
        for symbol, pos in positions.items():
            name = short(symbol)
            try:
                self._close_market(symbol, pos["side"], pos["qty"])
                self._alert_once("flat", symbol, events, f"⛔ Đã gửi lệnh đóng {pos['side']} {name} (đang khóa lỗ ngày).")
            except Exception as exc:
                logger.exception(f"[{symbol}] Chưa đóng được vị thế khi khóa lỗ ngày")
                self._alert_once(
                    "flatfail", symbol, events,
                    f"🚨 CHƯA đóng được {name} ({type(exc).__name__}), bot đang thử lại. Hãy đóng tay trên Binance.",
                )  # fmt: skip

    def _reconcile(self, pos: dict, equity: float, events: list[Event]) -> None:
        symbol, name, qty, sign = pos["symbol"], short(pos["symbol"]), pos["qty"], side_sign(pos["side"])
        if pos["mark"] <= 0 or pos["entry"] <= 0:
            raise ConnectionError("Sàn trả về giá bằng 0")
        half_step = self.amount_step(symbol) / 2
        st = self.tracked.get(symbol)
        if st and st["side"] != pos["side"]:  # người dùng đảo chiều trên Binance
            for o in sum(self._exit_orders(symbol, st["side"]), []):
                self._cancel_order(symbol, o)
            self._delete_symbol_state(symbol)
            st = None
        sls, tps = self._exit_orders(symbol, pos["side"])

        if st is None:
            if self._twice(f"new:{symbol}"):  # chờ một vòng để SL/TP gắn kèm lệnh tay kịp hiện ra
                self._warn_discipline(pos, self._adopt(pos, equity, sls, tps, events), equity, events)
            return
        if not st["confirmed"]:
            self._confirm_entry(st, qty, pos["entry"])
            events.append(Event(f"♻️ Lệnh {st['side']} {name} mất phản hồi nhưng đã khớp, bot nhận lại theo kế hoạch.", symbol))
        self._warn_discipline(pos, st, equity, events)

        # 1. SL phải phủ đủ khối lượng. Người dùng tự dời SL trên Binance thì theo mức mới.
        if sum(self._covers(o) for o in sls) < qty - half_step:
            if not self._twice(f"nosl:{symbol}") or not self._still(symbol, qty):
                return
            if sign * (pos["mark"] - st["sl"]) <= 0:
                self._close_market(symbol, pos["side"], qty)
                events.append(Event(f"🚨 {name} thiếu SL và giá đã vượt {self.fmt(symbol, st['sl'])}: đã đóng vị thế."))
                return
            self._place_sl(st, qty, st["sl"], replace=sls)
            events.append(Event(f"🛡 {name} thiếu SL, đã đặt tại {self.fmt(symbol, st['sl'])}.", symbol))
            return
        self._seen.pop(f"nosl:{symbol}", None)
        if st["sl_id"] not in {str(o.get("id")) for o in sls}:
            theirs = self._loosest(sls, pos["side"])
            st["sl_id"] = str(theirs.get("id"))
            if abs(self._trigger(theirs) - st["sl"]) > 1e-9:
                st["sl"] = self._trigger(theirs)
                events.append(Event(f"✋ {name}: ghi nhận SL bạn tự đặt tại {self.fmt(symbol, st['sl'])}.", symbol))
            self.save()

        # 2. TP đã khớp, hoặc khối lượng thay đổi do người dùng
        if not self._sync_quantity(pos, st, tps, half_step, events):
            return
        for note in self._place_legs(st, pos["mark"]):
            events.append(Event(f"{name}: {note}.", symbol))

        # 3. Sau TP1 (hoặc khi giá chạm 1R nếu không có TP1): SL giảm còn nửa rủi ro, giá tới 1.5R mới về hòa vốn.
        #    Rồi SL đuổi khi hết TP. Dời thẳng về hòa vốn lúc khớp TP1 thì SL chỉ cách giá vài giá nhỏ, nhiễu là chạm.
        tp1 = next((x for x in st["legs"] if x["n"] == 1), None)
        if tp1:
            reached = tp1["status"] == "done"
        else:
            reached = sign * (pos["mark"] - st["entry"]) >= self.h.tp1_r * st["r_dist"]
        if reached and not st["be_done"]:
            if sign * (pos["mark"] - st["entry"]) >= self.h.breakeven_r * st["r_dist"]:
                if self._try_breakeven(st, pos, sls):
                    events.append(Event(f"🛡 {name}: giá đã đi {self.h.breakeven_r:g}R, SL về hòa vốn {self.fmt(symbol, st['sl'])} (đã tính phí).", symbol))
                    return
            elif not st.get("risk_cut") and self._cut_risk(st, pos, sls):
                events.append(Event(
                    f"🛡 {name}: SL dời lên {self.fmt(symbol, st['sl'])}, rủi ro còn {self.h.tp1_stop_r:g}R. "
                    f"Giá đi tới {self.h.breakeven_r:g}R thì SL về hòa vốn.", symbol))  # fmt: skip
                return
        if tp1 and reached and all(x["status"] in ("done", "cancelled") for x in st["legs"]):
            self._trail(st, pos, sls, events)

    def _still(self, symbol: str, qty: float) -> bool:
        now = self.positions().get(symbol)
        return now is not None and abs(now["qty"] - qty) < self.amount_step(symbol) / 2

    def _sync_quantity(self, pos: dict, st: dict, tps: list[dict], half_step: float, events: list[Event]) -> bool:
        """Cập nhật TP đã khớp và khối lượng. False = chờ vòng sau cho chắc."""
        symbol, name, qty, step = pos["symbol"], short(pos["symbol"]), pos["qty"], half_step * 2
        live = {str(o.get("id")) for o in tps}
        for leg in st["legs"]:
            gone = leg["status"] == "open" and leg["id"] not in live
            if gone and st["qty"] - qty >= leg["qty"] - half_step:
                leg["status"], st["qty"] = "done", risk.floor_step(st["qty"] - leg["qty"] + half_step, step)
                self.save()
                fill = self._fill_price(symbol, leg)
                planned = "" if abs(fill - leg["price"]) < 1e-9 else f" (đặt {self.fmt(symbol, leg['price'])})"
                events.append(Event(f"🎯 {name} khớp {self._tp(leg)}: {leg['qty']:g} @ {self.fmt(symbol, fill)}{planned}. Còn {qty:g}.", symbol))
        missing = [x for x in st["legs"] if x["status"] == "open" and x["id"] not in live]
        # TP là lệnh limit nên có thể khớp từng phần: phần đó không phải người dùng đổi khối lượng
        mine = {x["id"] for x in st["legs"] if x["status"] == "open"}
        partial = sum(float(o.get("filled") or 0) for o in tps if str(o.get("id")) in mine)
        changed = abs(st["qty"] - partial - qty) > half_step
        key = f"sync:{symbol}"
        if not missing and not changed:
            self._seen.pop(key, None)
            return True
        if not self._twice(key):
            return False

        for leg in missing:
            leg["status"] = "cancelled"
            events.append(Event(f"✋ {name}: {self._tp(leg)} đã bị hủy trên sàn, bot không đặt lại.", symbol))
        if changed:
            scale = qty / st["qty"]
            st["entry"] = pos["entry"]
            if qty > st["qty"]:
                st["init_qty"] = max(st["init_qty"], qty)
                st["risk_usdt"] = max(st["risk_usdt"], qty * risk.loss_per_unit(st["entry"], st["sl"], self.h.fee_rate))
            st["qty"] = qty
            for leg in (x for x in st["legs"] if x["status"] == "open"):  # chia lại TP còn chờ theo khối lượng mới
                for o in (o for o in tps if str(o.get("id")) == leg["id"]):
                    self._cancel_order(symbol, o)
                new_qty = risk.floor_step(leg["qty"] * scale + half_step * 1e-6, step)
                enough = new_qty >= self.get_symbol_limits(symbol)[1]
                leg.update(qty=new_qty, id="", status="pending" if enough else "cancelled")
            events.append(Event(f"✋ {name}: khối lượng đổi thành {qty:g}, đã chia lại TP.", symbol))
        self.save()
        return True

    def _trail(self, st: dict, pos: dict, sls: list[dict], events: list[Event]) -> None:
        symbol, sign, now = st["symbol"], side_sign(st["side"]), time.time()
        if now - self._trail_at.get(symbol, 0) < TRAIL_REFRESH_SECONDS:
            return
        bars = self._closed_15m(symbol, self.h.trail_bars)
        self._trail_at[symbol] = now
        stop = self.round_price(symbol, min(b[3] for b in bars) if sign > 0 else max(b[2] for b in bars))
        if sign * (stop - st["sl"]) <= 0 or sign * (pos["mark"] - stop) <= 0:
            return
        old = st["sl"]
        self._place_sl(st, pos["qty"], stop, replace=sls)
        events.append(Event(f"📈 {short(symbol)}: SL đuổi {self.fmt(symbol, old)} → {self.fmt(symbol, stop)}.", symbol, silent=True))

    # ---------------------------------------------------------------- lệnh đặt tay
    def _adopt(self, pos: dict, equity: float, sls: list[dict], tps: list[dict], events: list[Event]) -> dict:
        symbol, side, entry, qty, mark = pos["symbol"], pos["side"], pos["entry"], pos["qty"], pos["mark"]
        sign = side_sign(side)
        covered = sum(self._covers(o) for o in sls) >= qty - self.amount_step(symbol) / 2
        note, theirs = "", self._loosest(sls, side) if covered else None
        if theirs:
            sl = self._trigger(theirs)
        else:
            dist = self.h.fallback_sl_atr * self.atr15(symbol)
            by_risk = equity * self.h.max_risk_pct / qty - 2 * self.h.fee_rate * entry
            if by_risk < dist:
                note = f"\n⚠️ Khối lượng lớn nên SL phải sát hơn {self.h.fallback_sl_atr:g} × ATR để giữ rủi ro quanh {self.h.max_risk_pct:.0%}."
                dist = max(by_risk, 0.2 * dist)
            sl = entry - sign * dist
            if sign * (mark - sl) < 0.2 * dist:  # lệnh đã lỗ qua mức đó: không đóng đột ngột, đặt SL từ giá hiện tại
                sl = mark - sign * dist
                note += "\n⚠️ Lệnh đang lỗ sẵn nên SL tính từ giá hiện tại, mức lỗ có thể vượt trần rủi ro."
        st = self._new_state(symbol, side, entry, qty, self.round_price(symbol, sl), "manual")
        if sign * (entry - st["sl"]) <= 0:  # SL có sẵn đã khóa lãi
            st["be_done"], st["r_dist"] = True, self.h.fallback_sl_atr * self.atr15(symbol)
        if theirs:
            st["sl_id"] = str(theirs.get("id"))
        else:
            self._place_sl(st, qty, st["sl"], replace=sls)
        if tps:
            note += "\nĐã có TP của bạn, bot giữ nguyên."
        elif sign * (mark - entry) >= self.h.tp1_r * st["r_dist"]:
            note += "\nGiá đã qua 1R nên bot không đặt TP, chỉ giữ SL."
        else:
            st["legs"] = self._build_legs(st)
        self.tracked[symbol] = st
        self.save()
        self._place_legs(st, mark)
        head = "đã có SL của bạn" if theirs else "CHƯA có SL, bot vừa đặt"
        events.append(Event(f"👋 <b>Phát hiện lệnh tay {side} {short(symbol)}</b> ({head})\n{self.describe(st)}{note}", symbol))
        return st

    def _warn_discipline(self, pos: dict, st: dict, equity: float, events: list[Event]) -> None:
        symbol, name, sign = pos["symbol"], short(pos["symbol"]), side_sign(pos["side"])
        if pos["margin_mode"] == "cross":
            self._alert_once(
                "cross", symbol, events,
                f"🔴 <b>{name} đang để CROSS MARGIN</b>. Lỗ có thể ăn vào cả ví. Đóng lệnh rồi chuyển sang Isolated.",
            )  # fmt: skip
        loss = pos["qty"] * (sign * (pos["entry"] - st["sl"]) + self.h.fee_rate * (pos["entry"] + st["sl"]))
        if loss > equity * self.h.max_risk_pct * 1.1:
            self._alert_once(
                "risk", symbol, events,
                f"🔴 <b>{name} QUÁ RỦI RO</b>: chạm SL sẽ lỗ khoảng {loss:,.2f} USDT ({loss / equity:.2%} vốn, "
                f"trần {self.h.max_risk_pct:.0%}). Hãy giảm khối lượng.",
            )  # fmt: skip
        else:
            self._alerted.discard(("risk", symbol))

    # ---------------------------------------------------------------- đóng lệnh
    def close(self, symbol: str) -> Event:
        pos = self.positions().get(symbol)
        if not pos:
            raise OrderError(f"{short(symbol)} không còn vị thế.")
        self._close_market(symbol, pos["side"], pos["qty"])  # SL/TP thừa được dọn khi chắc chắn vị thế đã đóng
        return Event(f"Đã gửi lệnh đóng {pos['side']} {short(symbol)} {pos['qty']:g}.")

    def _finalize(self, symbol: str, events: list[Event]) -> None:
        st = self.tracked[symbol]
        if not st["confirmed"] and time.time() - st["opened_ts"] < PENDING_ENTRY_TIMEOUT_SECONDS:
            return
        if not self._twice(f"gone:{symbol}"):
            return
        self._cancel_exits(symbol)
        if st["confirmed"]:
            title = f"<b>{short(symbol)} {st['side']} đã đóng</b>"
            try:
                income = self.income(st["opened_ts"] - 5, symbol)
                net = sum(income.values())
                r = net / st["risk_usdt"]
                self._journal(st, income, r)
                events.append(Event(f"{'🟢' if net >= 0 else '🔴'} {title}: {net:+,.2f} USDT ({r:+.2f}R), đã trừ phí."))
            except Exception as exc:
                logger.warning(f"[{symbol}] Chưa đọc được PnL: {exc}")
                events.append(Event(f"{title} (chưa đọc được PnL)."))
        self._trail_at.pop(symbol, None)
        self._delete_symbol_state(symbol)

    def _journal(self, st: dict, income: dict[str, float], r: float) -> None:
        """Một dòng cho mỗi lệnh đã đóng; `hybrid.journal` đọc lại để chấm điểm. SL là mức ban đầu, trước mọi lần dời."""
        sl = st.get("init_sl", st["entry"] - side_sign(st["side"]) * st["r_dist"])
        row = {
            "closed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": short(st["symbol"]),
            "side": st["side"], "source": st["source"], "entry": st["entry"], "qty": st["init_qty"], "sl": sl,
            "risk_usdt": round(st["risk_usdt"], 2), "opened_ts": int(st["opened_ts"]), "closed_ts": int(time.time()),
            "net_usdt": round(sum(income.values()), 2), "r": round(r, 2), "pnl": round(income["REALIZED_PNL"], 2),
            "fees": round(income["COMMISSION"], 2), "funding": round(income["FUNDING_FEE"], 2),
        }  # fmt: skip
        with open(self.cfg.state_file.with_name(TRADES_FILE), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def income(self, since_ts: float, symbol: str = "") -> dict[str, float]:
        """Lãi/lỗ đã chốt, phí và funding từ sàn, cộng theo loại."""
        total = {"REALIZED_PNL": 0.0, "COMMISSION": 0.0, "FUNDING_FEE": 0.0}
        start, seen = int(since_ts * 1000), set()
        while True:
            params = {"startTime": start, "endTime": int(time.time() * 1000) + 5000, "limit": 1000}
            if symbol:
                params["symbol"] = self.markets[symbol]["id"]
            rows = self.exchange.fapiPrivateGetIncome(params)
            fresh = [x for x in rows if (x["tranId"], x["incomeType"]) not in seen]
            for x in fresh:
                seen.add((x["tranId"], x["incomeType"]))
                if x["incomeType"] in total:
                    total[x["incomeType"]] += float(x["income"])
            if len(rows) < 1000 or not fresh:
                return total
            start = int(rows[-1]["time"])

    def describe(self, st: dict) -> str:
        s, icon = st["symbol"], {"pending": "⏳", "open": "⏺", "done": "✅", "cancelled": "✖️"}
        lines = [f"Vào {self.fmt(s, st['entry'])} | KL {st['qty']:g} | SL <b>{self.fmt(s, st['sl'])}</b>"]
        if st["legs"]:
            lines.append(" | ".join(f"{self._tp(x)} {self.fmt(s, x['price'])} ({x['qty']:g}) {icon[x['status']]}" for x in st["legs"]))
        if any(x["n"] == 1 for x in st["legs"]):
            lines.append("Phần còn lại: SL đuổi sau khi hết TP")
        lines.append(f"Rủi ro ban đầu ≈ {st['risk_usdt']:,.2f} USDT")
        return "\n".join(lines)
