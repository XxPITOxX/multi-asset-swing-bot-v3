import json
import logging
import time
from typing import Optional
import ccxt
import pandas as pd
from config import MultiBotV3Config

logger = logging.getLogger("multi_asset_swing_bot_v3")


DEFAULT_STREAK_GUARD = {
    "consecutive_losses": 0,
    "loss_timestamps": [],
    "cooldown_until_ts": 0.0,
    "in_recovery_mode": False,
    "symbol_sl_cooldowns": {},
    "last_outcome": None,
    "total_tracked_wins": 0,
    "total_tracked_losses": 0,
}


class MultiAssetFuturesClientV3:
    """
    Client quản lý danh mục Đa Tài Sản v3 trên Binance USD-M Futures.
    CAM KẾT BẢO VỆ VÍ:
    - Chỉ khởi tạo với `defaultType = 'future'` (chỉ đọc và giao dịch trong ví USD-M Futures).
    - Không chứa bất kỳ hàm chuyển tiền nội bộ (transfer/sapi) nào -> tuyệt đối không bao giờ
      lấy tiền từ ví Spot, Funding hay Earn.
    - [V3] Bổ sung định cỡ lệnh theo 1% Risk + EWMA Vol-Scaling + Cơ chế "Nghỉ lấy nhịp" sau chuỗi thua.
    """

    def __init__(self, cfg: MultiBotV3Config):
        self.cfg = cfg
        self.exchange = ccxt.binance(
            {
                "apiKey": cfg.api_key,
                "secret": cfg.api_secret,
                "enableRateLimit": True,
                "options": {
                    "defaultType": "future",
                    "adjustForTimeDifference": True,
                },
            }
        )

        if cfg.demo_mode:
            self.exchange.enable_demo_trading(True)

        self.markets: dict = {}
        self.leverage_tiers: dict = {}
        self.valid_watchlist: list[str] = []
        self.skipped_symbols: list[tuple[str, str]] = []
        self.hedged_mode: bool = False
        self._configured_symbols: set[str] = set()

    def initialize(self) -> dict:
        self.markets = self.exchange.load_markets()

        try:
            pos_mode = self.exchange.fetch_position_mode(self.cfg.watchlist[0])
            self.hedged_mode = bool(pos_mode.get("hedged", False))
        except Exception as exc:
            logger.warning(f"Không đọc được position mode (mặc định One-Way): {exc}")
            self.hedged_mode = False

        self.valid_watchlist = []
        self.skipped_symbols = []

        for sym in self.cfg.watchlist:
            m = self.markets.get(sym)
            if not m:
                self.skipped_symbols.append((sym, "Không tồn tại trên sàn"))
                continue
            status = str((m.get("info") or {}).get("status") or "TRADING")
            if not m.get("active", True) or status != "TRADING":
                self.skipped_symbols.append((sym, f"Trạng thái sàn={status}"))
                continue
            self.valid_watchlist.append(sym)

        if self.valid_watchlist:
            try:
                self.leverage_tiers = self.exchange.fetch_leverage_tiers(self.valid_watchlist)
            except Exception as exc:
                logger.warning(f"Không tải được bảng leverage tiers (dùng hạn mức mặc định): {exc}")
                self.leverage_tiers = {}

        for sym in self.valid_watchlist:
            self._ensure_symbol_leverage_and_margin(sym)

        return {
            "demo_mode": self.cfg.demo_mode,
            "hedged_mode": self.hedged_mode,
            "valid_watchlist": self.valid_watchlist,
            "skipped_symbols": self.skipped_symbols,
        }

    def get_effective_leverage_and_max_notional(
        self, symbol: str
    ) -> tuple[int, Optional[float]]:
        tiers = self.leverage_tiers.get(symbol) or []
        if not tiers:
            return self.cfg.leverage, None

        max_supported_lev = max(
            int(float(t.get("maxLeverage") or 1)) for t in tiers
        )
        eff_lev = min(self.cfg.leverage, max(1, max_supported_lev))

        eligible_caps = [
            float(t["maxNotional"])
            for t in tiers
            if float(t.get("maxLeverage") or 0) >= eff_lev
            and t.get("maxNotional") is not None
        ]
        max_notional = max(eligible_caps) if eligible_caps else None
        return eff_lev, max_notional

    def _ensure_symbol_leverage_and_margin(self, symbol: str) -> None:
        if symbol in self._configured_symbols:
            return

        eff_lev, _ = self.get_effective_leverage_and_max_notional(symbol)

        try:
            self.exchange.set_margin_mode(self.cfg.margin_mode, symbol)
        except Exception as exc:
            msg = str(exc)
            if (
                "-4046" not in msg
                and "-4067" not in msg
                and "No need to change margin type" not in msg
            ):
                logger.warning(f"[{symbol}] Lưu ý set margin mode: {msg}")

        try:
            self.exchange.set_leverage(eff_lev, symbol)
            self._configured_symbols.add(symbol)
        except Exception as exc:
            logger.warning(f"[{symbol}] Lưu ý set leverage x{eff_lev}: {exc}")

    def get_symbol_limits(self, symbol: str) -> tuple[float, float]:
        m = self.markets.get(symbol) or {}
        limits = m.get("limits", {})
        min_notional = float((limits.get("cost") or {}).get("min") or 5.0)
        min_amount = float((limits.get("amount") or {}).get("min") or 0.001)
        return min_notional, min_amount

    def round_amount(self, symbol: str, qty: float) -> float:
        return float(self.exchange.amount_to_precision(symbol, qty))

    def round_price(self, symbol: str, price: float) -> float:
        return float(self.exchange.price_to_precision(symbol, price))

    def fetch_futures_usdt_wallet(self) -> dict:
        bal = self.exchange.fetch_balance()
        usdt = bal.get("USDT", {})
        wallet_total = float(usdt.get("total") or 0.0)
        free_usdt = float(usdt.get("free") or 0.0)
        used_usdt = float(usdt.get("used") or 0.0)
        return {
            "wallet_total": wallet_total,
            "free": free_usdt,
            "used": used_usdt,
        }

    def compute_portfolio_budget(self, wallet: dict, active_positions_count: int) -> dict:
        """
        Tính trần phân bổ Margin tối đa của danh mục từ ví USD-M Futures:
        - Giữ lại 20% dự phòng, 80% chia tối đa 3 slot làm TRẦN MARGIN TỐI ĐA mỗi lệnh (`safe_slot_margin_usdt`).
        - Trong v3, khối lượng thực tế của từng lệnh sẽ còn được bóp gọn hơn theo quy tắc 1% Risk + Vol-Scaling.
        """
        wallet_total = wallet["wallet_total"]
        free_usdt = wallet["free"]
        used_usdt = wallet["used"]

        if self.cfg.futures_budget_cap_usdt > 0:
            effective_total = min(wallet_total, self.cfg.futures_budget_cap_usdt)
        else:
            effective_total = wallet_total

        reserve_usdt = round(effective_total * self.cfg.portfolio_reserve_ratio, 2)
        deployable_pool = round(max(0.0, effective_total - reserve_usdt), 2)
        target_slot_margin = round(deployable_pool / self.cfg.max_concurrent_positions, 2)

        open_slots_left = max(0, self.cfg.max_concurrent_positions - active_positions_count)
        free_above_reserve = max(0.0, free_usdt - (wallet_total - effective_total) - reserve_usdt)
        if self.cfg.futures_budget_cap_usdt > 0:
            pool_remaining = max(0.0, deployable_pool - used_usdt)
            free_above_reserve = min(free_above_reserve, pool_remaining)

        if open_slots_left > 0:
            safe_slot_margin = round(
                min(target_slot_margin, free_above_reserve / open_slots_left), 2
            )
        else:
            safe_slot_margin = 0.0

        max_risk_per_trade_usdt = round(effective_total * self.cfg.risk_per_trade_pct, 2)

        return {
            "wallet_total_usdt": round(wallet_total, 2),
            "free_usdt": round(free_usdt, 2),
            "used_usdt": round(used_usdt, 2),
            "effective_budget_usdt": round(effective_total, 2),
            "reserve_usdt": reserve_usdt,
            "deployable_pool_usdt": deployable_pool,
            "target_slot_margin_usdt": target_slot_margin,
            "target_slot_notional_usdt": round(target_slot_margin * self.cfg.leverage, 2),
            "safe_slot_margin_usdt": safe_slot_margin,
            "safe_slot_notional_usdt": round(safe_slot_margin * self.cfg.leverage, 2),
            "max_risk_per_trade_usdt": max_risk_per_trade_usdt,
            "open_slots_left": open_slots_left,
        }

    def compute_dynamic_trade_margin(
        self,
        symbol: str,
        budget: dict,
        sl_pct_actual: float,
        vol_scale_factor: float = 1.0,
        streak_size_factor: float = 1.0,
    ) -> dict:
        """
        [V3 - Nâng cấp 1 & 4]:
        Kết hợp 3 tầng bảo vệ vốn để quyết định Margin thực tế cho 1 lệnh:
        1. Quy tắc Patrick Nill 1% Risk: Nếu chạm SL (cộng 0.12% phí hai chiều), số tiền lỗ <= 1.0% ngân sách ví.
        2. Hệ số EWMA/GARCH Vol-Scaling (`0.35 - 1.00`): Biến động càng gắt, khối lượng tự động càng thu nhỏ.
        3. Hệ số Phục hồi sau chuỗi thua (`0.55` khi vừa hết thời gian nghỉ lấy nhịp, `1.00` khi bình thường).
        4. Không bao giờ vượt quá trần `safe_slot_margin_usdt` (80% ví / 3 slot).
        """
        eff_lev, _ = self.get_effective_leverage_and_max_notional(symbol)
        slot_ceiling_margin = float(budget["safe_slot_margin_usdt"])
        effective_budget = float(budget["effective_budget_usdt"])

        fee_roundtrip_pct = 0.0012
        eff_sl_loss_pct = max(float(sl_pct_actual), 0.005) + fee_roundtrip_pct

        if self.cfg.enable_risk_based_sizing and effective_budget > 0:
            base_risk_usdt = effective_budget * self.cfg.risk_per_trade_pct
            risk_notional = base_risk_usdt / eff_sl_loss_pct
            risk_margin = risk_notional / max(eff_lev, 1)
            base_margin = min(slot_ceiling_margin, risk_margin)
        else:
            base_margin = slot_ceiling_margin

        combined_scale = max(0.0, float(vol_scale_factor) * float(streak_size_factor))
        scaled_margin = round(min(slot_ceiling_margin, base_margin * combined_scale), 2)
        est_notional = round(scaled_margin * eff_lev, 2)
        est_max_loss_usdt = round(est_notional * eff_sl_loss_pct, 2)
        est_max_loss_pct = (
            round((est_max_loss_usdt / effective_budget) * 100.0, 2)
            if effective_budget > 0
            else 0.0
        )

        return {
            "slot_ceiling_margin_usdt": slot_ceiling_margin,
            "base_risk_margin_usdt": round(base_margin, 2),
            "vol_scale_factor": round(float(vol_scale_factor), 3),
            "streak_size_factor": round(float(streak_size_factor), 3),
            "final_margin_usdt": scaled_margin,
            "est_notional_usdt": est_notional,
            "est_max_loss_usdt": est_max_loss_usdt,
            "est_max_loss_pct": est_max_loss_pct,
        }

    def calculate_symbol_quantities(
        self, symbol: str, entry_price: float, slot_margin_usdt: float
    ) -> dict:
        min_notional, min_amount = self.get_symbol_limits(symbol)
        eff_lev, bracket_max_notional = self.get_effective_leverage_and_max_notional(symbol)
        target_notional = slot_margin_usdt * eff_lev

        capped_by_bracket = False
        if bracket_max_notional is not None:
            safe_bracket_cap = round(bracket_max_notional * 0.95, 2)
            if target_notional > safe_bracket_cap:
                target_notional = safe_bracket_cap
                capped_by_bracket = True

        if target_notional < min_notional:
            return {
                "tradable": False,
                "reason": (
                    f"Notional mục tiêu ({target_notional:.2f} USDT) nhỏ hơn mức tối thiểu "
                    f"của {symbol} ({min_notional:.2f} USDT)"
                ),
                "min_notional": min_notional,
            }

        raw_qty = target_notional / entry_price
        total_qty = self.round_amount(symbol, raw_qty)
        if total_qty < min_amount:
            total_qty = min_amount

        if total_qty * entry_price < min_notional:
            total_qty = self.round_amount(symbol, total_qty + min_amount)

        actual_notional = round(total_qty * entry_price, 2)
        actual_margin = round(actual_notional / eff_lev, 2)

        if bracket_max_notional is not None and actual_notional >= bracket_max_notional:
            total_qty = self.round_amount(symbol, max(min_amount, total_qty - min_amount))
            actual_notional = round(total_qty * entry_price, 2)
            actual_margin = round(actual_notional / eff_lev, 2)

        if actual_margin > max(slot_margin_usdt * 1.15, slot_margin_usdt + 1.0):
            return {
                "tradable": False,
                "reason": (
                    f"Bước nhảy tối thiểu ({min_amount}) của {symbol} yêu cầu {actual_margin:.2f} USDT margin "
                    f"(vượt hạn mức lệnh {slot_margin_usdt:.2f} USDT)"
                ),
                "min_notional": min_notional,
            }

        tp1_qty = self.round_amount(symbol, total_qty * self.cfg.tp1_close_ratio)
        tp2_qty = self.round_amount(symbol, total_qty - tp1_qty)

        can_split_tp = (
            tp1_qty >= min_amount
            and tp2_qty >= min_amount
            and (tp1_qty * entry_price >= min_notional)
            and (tp2_qty * entry_price >= min_notional)
        )
        if not can_split_tp:
            tp1_qty = 0.0
            tp2_qty = total_qty

        return {
            "tradable": True,
            "min_notional": min_notional,
            "effective_leverage": eff_lev,
            "bracket_max_notional": bracket_max_notional,
            "capped_by_bracket": capped_by_bracket,
            "actual_margin_usdt": actual_margin,
            "actual_notional_usdt": actual_notional,
            "total_qty": total_qty,
            "tp1_qty": tp1_qty,
            "tp2_qty": tp2_qty,
            "can_split_tp": can_split_tp,
        }

    def fetch_live_prices(self, symbols: list[str]) -> dict[str, float]:
        prices = {}
        try:
            tickers = self.exchange.fetch_tickers(symbols)
            for sym, t in tickers.items():
                prices[sym] = float(t.get("last") or t.get("close") or 0.0)
        except Exception:
            for sym in symbols:
                try:
                    t = self.exchange.fetch_ticker(sym)
                    prices[sym] = float(t.get("last") or t.get("close") or 0.0)
                except Exception:
                    prices[sym] = 0.0
        return prices

    def fetch_ohlcv_df(self, symbol: str, timeframe: str, limit: int = 490) -> pd.DataFrame:
        ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(
            ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df

    def get_all_open_positions(self) -> dict[str, dict]:
        positions = self.exchange.fetch_positions()
        active: dict[str, dict] = {}
        for pos in positions:
            contracts = float(pos.get("contracts") or 0.0)
            if abs(contracts) > 0:
                sym = pos.get("symbol")
                side = (pos.get("side") or "").upper()
                entry_price = float(pos.get("entryPrice") or 0.0)
                unrealized_pnl = float(pos.get("unrealizedPnl") or 0.0)
                notional = abs(float(pos.get("notional") or (contracts * entry_price)))
                leverage = int(pos.get("leverage") or self.cfg.leverage)
                active[sym] = {
                    "symbol": sym,
                    "side": side,
                    "contracts": abs(contracts),
                    "entry_price": entry_price,
                    "unrealized_pnl": unrealized_pnl,
                    "notional": notional,
                    "leverage": leverage,
                }
        return active

    def fetch_symbol_open_orders(self, symbol: str) -> list[dict]:
        regular_orders = []
        trigger_orders = []
        try:
            regular_orders = self.exchange.fetch_open_orders(symbol)
        except Exception:
            pass
        try:
            trigger_orders = self.exchange.fetch_open_orders(
                symbol, params={"trigger": True}
            )
        except Exception:
            pass

        seen = set()
        merged = []
        for o in regular_orders + trigger_orders:
            oid = str(o.get("id"))
            if oid not in seen:
                seen.add(oid)
                merged.append(o)
        return merged

    def cancel_symbol_orders(self, symbol: str) -> int:
        cancelled = 0
        for o in self.fetch_symbol_open_orders(symbol):
            oid = o.get("id")
            is_trig = bool(
                o.get("triggerPrice")
                or o.get("stopPrice")
                or (o.get("info") or {}).get("algoId")
            )
            try:
                if is_trig:
                    self.exchange.cancel_order(oid, symbol, params={"trigger": True})
                else:
                    self.exchange.cancel_order(oid, symbol)
                cancelled += 1
            except Exception:
                try:
                    self.exchange.cancel_order(oid, symbol)
                    cancelled += 1
                except Exception as exc:
                    logger.warning(f"[{symbol}] Không hủy được order {oid}: {exc}")
        return cancelled

    def _position_params(self, pos_side: str, is_reduce: bool) -> dict:
        params = {}
        if self.hedged_mode:
            params["positionSide"] = pos_side.upper()
        elif is_reduce:
            params["reduceOnly"] = True
        return params

    def place_protective_trigger(
        self, symbol: str, kind: str, pos_side: str, qty: float, trigger_price: float
    ) -> dict:
        close_side = "sell" if pos_side.upper() == "LONG" else "buy"
        rounded_qty = self.round_amount(symbol, qty)
        rounded_trig = self.round_price(symbol, trigger_price)
        order_type = "STOP_MARKET" if kind.upper() == "SL" else "TAKE_PROFIT_MARKET"

        params = self._position_params(pos_side, is_reduce=True)
        params["triggerPrice"] = rounded_trig
        params["workingType"] = "MARK_PRICE"

        return self.exchange.create_order(
            symbol=symbol,
            type=order_type,
            side=close_side,
            amount=rounded_qty,
            price=None,
            params=params,
        )

    def open_position_with_sl_tp(
        self,
        symbol: str,
        pos_side: str,
        entry_ref_price: float,
        slot_margin_usdt: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float,
        score: float = 0.0,
        sizing_meta: Optional[dict] = None,
    ) -> dict:
        self._ensure_symbol_leverage_and_margin(symbol)
        self.cancel_symbol_orders(symbol)

        sizing = self.calculate_symbol_quantities(symbol, entry_ref_price, slot_margin_usdt)
        if not sizing["tradable"]:
            raise ValueError(f"[{symbol}] Không đủ điều kiện khối lượng: {sizing['reason']}")

        total_qty = sizing["total_qty"]
        entry_order_side = "buy" if pos_side.upper() == "LONG" else "sell"

        cap_note = (
            f" | Đã kẹp theo trần sàn {sizing['bracket_max_notional']:.0f}$ @ x{sizing['effective_leverage']}"
            if sizing.get("capped_by_bracket")
            else ""
        )
        risk_note = ""
        if sizing_meta:
            risk_note = (
                f" | Rủi ro SL ~{sizing_meta['est_max_loss_usdt']:.2f}$ ({sizing_meta['est_max_loss_pct']:.2f}% ví) "
                f"| VolScale={sizing_meta['vol_scale_factor']*100:.0f}%"
            )
            if sizing_meta.get("streak_size_factor", 1.0) < 0.999:
                risk_note += f" | PhụcHồi={sizing_meta['streak_size_factor']*100:.0f}%"

        logger.info(
            f"[{symbol}] Gửi lệnh {pos_side} {total_qty} (~{sizing['actual_notional_usdt']} USDT | "
            f"Margin ~{sizing['actual_margin_usdt']} USDT{risk_note}{cap_note} | Score={score})..."
        )
        entry_order = self.exchange.create_order(
            symbol=symbol,
            type="market",
            side=entry_order_side,
            amount=total_qty,
            price=None,
            params=self._position_params(pos_side, is_reduce=False),
        )
        filled_price = float(entry_order.get("average") or entry_ref_price)

        try:
            sl_order = self.place_protective_trigger(symbol, "SL", pos_side, total_qty, sl_price)
        except Exception as exc:
            logger.error(f"[{symbol}] LỖI ĐẶT SL! Đóng khẩn cấp vị thế để bảo vệ vốn: {exc}")
            close_side = "sell" if pos_side.upper() == "LONG" else "buy"
            self.exchange.create_order(
                symbol,
                "market",
                close_side,
                total_qty,
                None,
                self._position_params(pos_side, is_reduce=True),
            )
            raise

        tp_orders = []
        if sizing["can_split_tp"] and sizing["tp1_qty"] > 0:
            tp1_o = self.place_protective_trigger(
                symbol, "TP", pos_side, sizing["tp1_qty"], tp1_price
            )
            tp2_o = self.place_protective_trigger(
                symbol, "TP", pos_side, sizing["tp2_qty"], tp2_price
            )
            tp_orders = [tp1_o, tp2_o]
        else:
            tp2_o = self.place_protective_trigger(symbol, "TP", pos_side, total_qty, tp2_price)
            tp_orders = [tp2_o]

        full_state = self.load_full_state()
        sym_state = {
            "symbol": symbol,
            "side": pos_side.upper(),
            "score": score,
            "entry_price": filled_price,
            "initial_qty": total_qty,
            "initial_margin_usdt": sizing["actual_margin_usdt"],
            "tp1_qty": sizing["tp1_qty"],
            "tp2_qty": sizing["tp2_qty"],
            "sl_price": self.round_price(symbol, sl_price),
            "tp1_price": self.round_price(symbol, tp1_price),
            "tp2_price": self.round_price(symbol, tp2_price),
            "sl_order_id": str(sl_order.get("id")),
            "breakeven_moved": False,
            "opened_at_ts": time.time(),
        }
        full_state["positions"][symbol] = sym_state
        self.save_full_state(full_state)

        return {
            "entry_order": entry_order,
            "sl_order": sl_order,
            "tp_orders": tp_orders,
            "sizing": sizing,
            "state": sym_state,
        }

    def manage_position_protection(self, pos: dict, live_price: float) -> Optional[str]:
        """Dời SL về Hòa Vốn khi TP1 khớp & tự bổ sung SL nếu vị thế trên sàn bị thiếu SL."""
        symbol = pos["symbol"]
        if symbol not in self.markets:
            return None

        full_state = self.load_full_state()
        positions_state = full_state["positions"]
        sym_state = positions_state.get(symbol)
        open_orders = self.fetch_symbol_open_orders(symbol)

        pos_side = pos["side"].upper()
        current_qty = pos["contracts"]
        entry_price = pos["entry_price"]
        close_side = "sell" if pos_side == "LONG" else "buy"

        active_sl_orders = []
        for o in open_orders:
            otype = str(o.get("type") or "").upper()
            oside = str(o.get("side") or "").lower()
            raw_type = str(
                (o.get("info") or {}).get("orderType")
                or (o.get("info") or {}).get("type")
                or ""
            ).upper()
            if oside == close_side and ("STOP" in otype or "STOP" in raw_type):
                active_sl_orders.append(o)

        if (
            sym_state
            and not sym_state.get("breakeven_moved", False)
            and sym_state.get("tp1_qty", 0) > 0
            and current_qty <= (sym_state["initial_qty"] - sym_state["tp1_qty"] * 0.85)
        ):
            fee_buf = 0.0012
            be_price = (
                entry_price * (1.0 + fee_buf)
                if pos_side == "LONG"
                else entry_price * (1.0 - fee_buf)
            )
            px = live_price if live_price > 0 else entry_price
            can_move = (pos_side == "LONG" and px > be_price) or (
                pos_side == "SHORT" and px < be_price
            )
            if can_move:
                for sl_o in active_sl_orders:
                    oid = sl_o.get("id")
                    try:
                        self.exchange.cancel_order(oid, symbol, params={"trigger": True})
                    except Exception:
                        try:
                            self.exchange.cancel_order(oid, symbol)
                        except Exception:
                            pass

                new_sl = self.place_protective_trigger(symbol, "SL", pos_side, current_qty, be_price)
                sym_state["breakeven_moved"] = True
                sym_state["sl_price"] = self.round_price(symbol, be_price)
                sym_state["sl_order_id"] = str(new_sl.get("id"))
                positions_state[symbol] = sym_state
                self.save_full_state(full_state)
                return (
                    f"[{symbol}] TP1 đã khớp! Còn {current_qty} -> Đã dời SL về Hòa Vốn "
                    f"({self.round_price(symbol, be_price)} USDT)."
                )

        if not active_sl_orders:
            fallback_sl = (
                entry_price * (1.0 - self.cfg.sl_pct)
                if pos_side == "LONG"
                else entry_price * (1.0 + self.cfg.sl_pct)
            )
            self.place_protective_trigger(symbol, "SL", pos_side, current_qty, fallback_sl)
            return (
                f"[{symbol}] Vị thế {pos_side} {current_qty} chưa có SL -> "
                f"Đã tự động đặt SL tại {self.round_price(symbol, fallback_sl)} USDT."
            )

        return None

    # -------------------------------------------------------------------------
    # [V3 - Nâng cấp 4] Cơ chế "Nghỉ lấy nhịp" (Streak Cooldown & Recovery Mode)
    # -------------------------------------------------------------------------
    def _detect_closed_trade_outcome(
        self, symbol: str, sym_state: dict, fallback_price: float = 0.0
    ) -> tuple[str, float]:
        """
        Xác định kết quả lệnh vừa đóng ('WIN', 'LOSS', hoặc 'NEUTRAL') và PnL thực tế (nếu đọc được):
        1. Nếu đã khớp TP1 và dời SL về Hòa Vốn (`breakeven_moved == True`) -> Chắc chắn là 'WIN'.
        2. Đọc lịch sử khớp lệnh thực tế trên Binance (`fetch_my_trades`) tính từ thời điểm mở lệnh.
        3. Dự phòng (nếu sàn Demo không trả realizedPnl): đối chiếu giá khớp hiện tại với Entry/SL.
        """
        if sym_state.get("breakeven_moved", False):
            return "WIN", 0.0

        opened_at_ts = float(sym_state.get("opened_at_ts") or 0.0)
        since_ms = int(max(0.0, opened_at_ts - 10.0) * 1000) if opened_at_ts > 0 else None

        if symbol in self.markets:
            try:
                trades = self.exchange.fetch_my_trades(symbol, since=since_ms, limit=25)
                realized_list = [
                    float((t.get("info") or {}).get("realizedPnl") or 0.0)
                    for t in trades
                    if abs(float((t.get("info") or {}).get("realizedPnl") or 0.0)) > 1e-8
                ]
                if realized_list:
                    net_pnl = round(sum(realized_list), 4)
                    min_noise = max(0.02, float(sym_state.get("initial_margin_usdt") or 1.0) * 0.01)
                    if net_pnl < -min_noise:
                        return "LOSS", net_pnl
                    if net_pnl > min_noise:
                        return "WIN", net_pnl
                    return "NEUTRAL", net_pnl
            except Exception:
                pass

        entry_px = float(sym_state.get("entry_price") or 0.0)
        px = fallback_price
        if px <= 0 and symbol in self.markets:
            px = self.fetch_live_prices([symbol]).get(symbol, 0.0)

        if entry_px > 0 and px > 0:
            side = str(sym_state.get("side") or "LONG").upper()
            ret_pct = (px - entry_px) / entry_px if side == "LONG" else (entry_px - px) / entry_px
            if ret_pct <= -0.004:
                return "LOSS", 0.0
            if ret_pct >= 0.004:
                return "WIN", 0.0

        return "NEUTRAL", 0.0

    def record_trade_outcome(
        self,
        streak_guard: dict,
        outcome: str,
        symbol: Optional[str] = None,
        now_ts: Optional[float] = None,
    ) -> Optional[str]:
        """
        Cập nhật bộ đếm chuỗi thắng/thua trong cửa sổ 24h, cooldown riêng cho mã vừa dính SL,
        và kích hoạt chế độ 'Nghỉ lấy nhịp' (tạm nghỉ thời gian, giữ đều 100% size chuẩn Patrick Nill).
        """
        ts = float(now_ts if now_ts is not None else time.time())
        cutoff_24h = ts - 86400.0
        loss_ts_list = [
            float(t) for t in streak_guard.get("loss_timestamps", []) if float(t) >= cutoff_24h
        ]
        streak_guard["loss_timestamps"] = loss_ts_list
        sym_cd = {
            str(k): float(v)
            for k, v in (streak_guard.get("symbol_sl_cooldowns") or {}).items()
            if float(v) > ts
        }
        streak_guard["symbol_sl_cooldowns"] = sym_cd

        if outcome == "WIN":
            was_recovering = bool(streak_guard.get("in_recovery_mode", False)) or (
                int(streak_guard.get("consecutive_losses", 0)) > 0
            )
            streak_guard["consecutive_losses"] = 0
            streak_guard["loss_timestamps"] = []
            streak_guard["cooldown_until_ts"] = 0.0
            streak_guard["in_recovery_mode"] = False
            streak_guard["last_outcome"] = "WIN"
            streak_guard["total_tracked_wins"] = int(streak_guard.get("total_tracked_wins", 0)) + 1
            if was_recovering:
                return "[NGHỈ LẤY NHỊP -> RESET] Đã có lệnh chốt lời! Bộ đếm chuỗi thua về 0."
            return None

        if outcome == "LOSS":
            if symbol and self.cfg.symbol_sl_cooldown_minutes > 0:
                sym_cd[symbol] = ts + self.cfg.symbol_sl_cooldown_minutes * 60.0
                streak_guard["symbol_sl_cooldowns"] = sym_cd

            consec = int(streak_guard.get("consecutive_losses", 0)) + 1
            loss_ts_list.append(ts)
            streak_guard["consecutive_losses"] = consec
            streak_guard["loss_timestamps"] = loss_ts_list
            streak_guard["last_outcome"] = "LOSS"
            streak_guard["total_tracked_losses"] = int(streak_guard.get("total_tracked_losses", 0)) + 1

            if self.cfg.enable_streak_guard and consec >= self.cfg.streak_loss_trigger and len(loss_ts_list) >= self.cfg.streak_loss_trigger:
                mult = 2.0 if consec >= (self.cfg.streak_loss_trigger + 1) else 1.0
                pause_min = int(self.cfg.streak_cooldown_minutes * mult)
                streak_guard["cooldown_until_ts"] = max(
                    float(streak_guard.get("cooldown_until_ts", 0.0)),
                    ts + pause_min * 60.0,
                )
                streak_guard["in_recovery_mode"] = self.cfg.streak_recovery_size_factor < 0.999
                size_msg = (
                    f" và đánh {self.cfg.streak_recovery_size_factor*100:.0f}% size khi quay lại"
                    if self.cfg.streak_recovery_size_factor < 0.999
                    else " (giữ nguyên khối lượng đều tay chuẩn Patrick Nill khi quay lại)"
                )
                return (
                    f"[KÍCH HOẠT NGHỈ LẤY NHỊP] Ghi nhận {consec} lệnh cắt lỗ liên tiếp trong 24h -> "
                    f"Tạm dừng mở lệnh mới {pause_min} phút{size_msg}!"
                )
            return (
                f"[GHI NHẬN SL] Chuỗi cắt lỗ hiện tại: {consec}/{self.cfg.streak_loss_trigger} lệnh "
                f"(Tạm khóa vào lại mã {symbol} trong {self.cfg.symbol_sl_cooldown_minutes} phút)."
                if symbol and self.cfg.symbol_sl_cooldown_minutes > 0
                else f"[GHI NHẬN SL] Chuỗi cắt lỗ hiện tại: {consec}/{self.cfg.streak_loss_trigger} lệnh."
            )

        return None

    def get_streak_guard_status(self, now_ts: Optional[float] = None) -> dict:
        ts = float(now_ts if now_ts is not None else time.time())
        full_state = self.load_full_state()
        sg = full_state["streak_guard"]

        cutoff_24h = ts - 86400.0
        losses_24h = [float(t) for t in sg.get("loss_timestamps", []) if float(t) >= cutoff_24h]
        sym_cd = {
            str(k): float(v)
            for k, v in (sg.get("symbol_sl_cooldowns") or {}).items()
            if float(v) > ts
        }
        consec = int(sg.get("consecutive_losses", 0))
        cooldown_until = float(sg.get("cooldown_until_ts", 0.0))
        in_recovery = bool(sg.get("in_recovery_mode", False)) and (self.cfg.streak_recovery_size_factor < 0.999)

        if not self.cfg.enable_streak_guard:
            return {
                "is_in_cooldown": False,
                "cooldown_remaining_min": 0.0,
                "in_recovery_mode": False,
                "size_factor": 1.0,
                "consecutive_losses": consec,
                "losses_24h": len(losses_24h),
                "symbol_sl_cooldowns": sym_cd,
                "wins_total": int(sg.get("total_tracked_wins", 0)),
                "losses_total": int(sg.get("total_tracked_losses", 0)),
                "status_label": "TẮT (100% size)",
            }

        if cooldown_until > ts:
            rem_min = round((cooldown_until - ts) / 60.0, 1)
            return {
                "is_in_cooldown": True,
                "cooldown_remaining_min": rem_min,
                "in_recovery_mode": in_recovery,
                "size_factor": 0.0,
                "consecutive_losses": consec,
                "losses_24h": len(losses_24h),
                "symbol_sl_cooldowns": sym_cd,
                "wins_total": int(sg.get("total_tracked_wins", 0)),
                "losses_total": int(sg.get("total_tracked_losses", 0)),
                "status_label": f"ĐANG NGHỈ LẤY NHỊP (còn {rem_min} phút | Chuỗi thua={consec})",
            }

        if in_recovery:
            fac = self.cfg.streak_recovery_size_factor
            return {
                "is_in_cooldown": False,
                "cooldown_remaining_min": 0.0,
                "in_recovery_mode": True,
                "size_factor": fac,
                "consecutive_losses": consec,
                "losses_24h": len(losses_24h),
                "symbol_sl_cooldowns": sym_cd,
                "wins_total": int(sg.get("total_tracked_wins", 0)),
                "losses_total": int(sg.get("total_tracked_losses", 0)),
                "status_label": f"VÀO LẠI NHỊP THẬN TRỌNG ({fac*100:.0f}% size | Chờ 1 lệnh thắng để reset)",
            }

        return {
            "is_in_cooldown": False,
            "cooldown_remaining_min": 0.0,
            "in_recovery_mode": False,
            "size_factor": 1.0,
            "consecutive_losses": consec,
            "losses_24h": len(losses_24h),
            "symbol_sl_cooldowns": sym_cd,
            "wins_total": int(sg.get("total_tracked_wins", 0)),
            "losses_total": int(sg.get("total_tracked_losses", 0)),
            "status_label": f"ỔN ĐỊNH - ĐÁNH ĐỀU TAY 100% (Chuỗi thua={consec}/{self.cfg.streak_loss_trigger})",
        }

    def cleanup_closed_symbols_orders(
        self, active_positions: dict[str, dict], track_outcomes: bool = True
    ) -> tuple[list[str], list[str]]:
        """
        Dọn lệnh SL/TP chờ còn sót của những mã vừa đóng vị thế & cập nhật bộ đếm 'Nghỉ lấy nhịp'.
        """
        cleaned = []
        streak_events = []
        full_state = self.load_full_state()
        positions_state = full_state["positions"]
        streak_guard = full_state["streak_guard"]
        state_changed = False

        tracked_symbols = set(self.valid_watchlist) | set(positions_state.keys())
        for sym in tracked_symbols:
            if sym in active_positions:
                continue
            if sym in positions_state:
                sym_state = positions_state[sym]
                n = self.cancel_symbol_orders(sym)

                if track_outcomes:
                    outcome, pnl_val = self._detect_closed_trade_outcome(sym, sym_state)
                    pnl_note = f" (PnL={pnl_val:+.2f}$)" if abs(pnl_val) > 1e-6 else ""
                    streak_msg = self.record_trade_outcome(streak_guard, outcome, symbol=sym)
                    streak_events.append(f"[{sym}] Vị thế đã đóng -> Kết quả: {outcome}{pnl_note}")
                    if streak_msg:
                        streak_events.append(streak_msg)

                del positions_state[sym]
                state_changed = True
                if n > 0:
                    cleaned.append(f"{sym} ({n} lệnh chờ)")

        if state_changed:
            self.save_full_state(full_state)
        return cleaned, streak_events

    def close_symbol_position(self, symbol: str) -> Optional[dict]:
        active = self.get_all_open_positions()
        pos = active.get(symbol)
        self.cancel_symbol_orders(symbol)

        full_state = self.load_full_state()
        if symbol in full_state["positions"]:
            del full_state["positions"][symbol]
            self.save_full_state(full_state)

        if not pos:
            return None

        close_side = "sell" if pos["side"].upper() == "LONG" else "buy"
        return self.exchange.create_order(
            symbol=symbol,
            type="market",
            side=close_side,
            amount=self.round_amount(symbol, pos["contracts"]),
            price=None,
            params=self._position_params(pos["side"], is_reduce=True),
        )

    def close_all_portfolio_positions(self) -> list[str]:
        active = self.get_all_open_positions()
        closed_syms = []
        for sym in list(active.keys()):
            if sym in self.markets:
                self.close_symbol_position(sym)
                closed_syms.append(sym)
        for sym in self.valid_watchlist:
            if sym not in active:
                self.cancel_symbol_orders(sym)

        full_state = self.load_full_state()
        full_state["positions"] = {}
        self.save_full_state(full_state)
        return closed_syms

    def load_full_state(self) -> dict:
        if not self.cfg.state_file.exists():
            return {"positions": {}, "streak_guard": dict(DEFAULT_STREAK_GUARD)}
        try:
            raw = json.loads(self.cfg.state_file.read_text(encoding="utf-8"))
            if "positions" in raw and isinstance(raw["positions"], dict):
                sg = dict(DEFAULT_STREAK_GUARD)
                sg.update(raw.get("streak_guard") or {})
                return {"positions": raw["positions"], "streak_guard": sg}
            # Tương thích ngược nếu đọc file state định dạng cũ
            return {"positions": raw if isinstance(raw, dict) else {}, "streak_guard": dict(DEFAULT_STREAK_GUARD)}
        except Exception:
            return {"positions": {}, "streak_guard": dict(DEFAULT_STREAK_GUARD)}

    def save_full_state(self, data: dict) -> None:
        payload = {
            "positions": data.get("positions") or {},
            "streak_guard": data.get("streak_guard") or dict(DEFAULT_STREAK_GUARD),
        }
        self.cfg.state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
