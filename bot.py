import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import ccxt
from config import MultiBotV3Config, classify_asset_category
from daily_bars import DailyBars, WaitingForRetry
from earnings_calendar import EarningsCalendar, entry_block_reason
from exchange_client import DEFAULT_STREAK_GUARD, MultiAssetFuturesClientV3
from market_calendar import previous_session, session_block_reason, to_new_york
from strategies import CRYPTO_TREND, DIP_BUY, SWING, position_strategy, slot_block_reason, strategy_for
from strategies import crypto_trend, dip_buy
from strategy import AssetSignalPlan, calculate_sl_tp_levels, evaluate_asset_strategy


def setup_logging(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("multi_asset_swing_bot_v3")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def normalize_symbol_input(raw: str, valid_watchlist: list[str]) -> str:
    s = raw.strip().upper()
    if "/" in s:
        return s
    candidate = f"{s}/USDT:USDT"
    for sym in valid_watchlist:
        if sym.upper() == candidate or sym.split("/")[0].upper() == s:
            return sym
    return candidate


def build_earnings_calendar(cfg: MultiBotV3Config) -> EarningsCalendar:
    return EarningsCalendar(
        cfg.earnings_cache_file, cfg.earnings_manual_file, cfg.earnings_days_before, cfg.earnings_days_after
    )


def get_underlying_type(client: MultiAssetFuturesClientV3, symbol: str) -> str:
    info = (client.markets.get(symbol) or {}).get("info") or {}
    utype = str(info.get("underlyingType") or "")
    # Sàn demo vẫn gắn PREMARKET cho cổ phiếu đã niêm yết (vd SPCX, trên mainnet là EQUITY)
    if utype == "PREMARKET" and info.get("contractType") == "TRADIFI_PERPETUAL":
        return "EQUITY"
    return utype


def refresh_earnings(
    client: MultiAssetFuturesClientV3, cfg: MultiBotV3Config, calendar: EarningsCalendar
) -> None:
    if cfg.enable_earnings_filter:
        calendar.refresh_if_needed(
            [
                s.split("/")[0]
                for s in client.valid_watchlist
                if s in cfg.swing_symbols + cfg.dip_buy_symbols
                and classify_asset_category(s, get_underlying_type(client, s)) == "TRADFI"
            ]
        )


def plan_block_reason(
    client: MultiAssetFuturesClientV3, cfg: MultiBotV3Config, calendar: EarningsCalendar, plan: AssetSignalPlan
) -> str:
    return entry_block_reason(
        cfg,
        calendar,
        plan.symbol.split("/")[0],
        get_underlying_type(client, plan.symbol),
        plan.asset_group,
        int(time.time() * 1000),
    )


def describe_assignment(symbols: list[str], cfg: MultiBotV3Config) -> str:
    names = {CRYPTO_TREND: "CryptoTrend 4H", DIP_BUY: "DipBuy ngày", SWING: "Swing 1H", "": "Tạm ngừng mở lệnh"}
    groups: dict[str, list[str]] = {}
    for s in symbols:
        groups.setdefault(strategy_for(s, cfg), []).append(s.split("/")[0])
    return " | ".join(f"{label}: {', '.join(groups[k])}" for k, label in names.items() if k in groups)


def scan_dip_buy(sym: str, live_price: float, cfg: MultiBotV3Config, daily: DailyBars, now_ms: int) -> AssetSignalPlan:
    base = sym.split("/")[0]
    plan = dip_buy.evaluate_live(sym, daily.closed_bars(base, now_ms), live_price, cfg, now_ms)
    if plan.action != "LONG":
        return plan
    # Tín hiệu tính từ giá cổ phiếu thật nhưng mua trên Binance -> hai giá phải khớp nhau
    spot = daily.spot_price(base)
    if spot <= 0 or abs(live_price / spot - 1.0) > dip_buy.MAX_PRICE_GAP:
        return replace(plan, action="HOLD", score=0.0, reason=f"Giá Binance {live_price:.2f} lệch giá thật {spot:.2f}")
    return plan


def scan_all_watchlist(
    client: MultiAssetFuturesClientV3, cfg: MultiBotV3Config, logger: logging.Logger, daily: DailyBars
) -> list[AssetSignalPlan]:
    """Chấm từng mã bằng đúng chiến lược được phân công. Mã không có chiến lược thì bỏ qua."""
    symbols = [s for s in client.valid_watchlist if strategy_for(s, cfg)]
    live_prices = client.fetch_live_prices(symbols) if symbols else {}
    plans: list[AssetSignalPlan] = []
    ltf_limit = max(220, cfg.vp_lookback_bars + 10)

    for sym in symbols:
        try:
            if strategy_for(sym, cfg) == CRYPTO_TREND:
                df = client.fetch_ohlcv_df(sym, crypto_trend.TIMEFRAME, limit=crypto_trend.FETCH_BARS)
                px, now_ms = live_prices.get(sym, 0.0), int(time.time() * 1000)
                plans.append(crypto_trend.evaluate_live(sym, df, px, cfg, now_ms=now_ms))
                continue
            if strategy_for(sym, cfg) == DIP_BUY:
                plans.append(scan_dip_buy(sym, live_prices.get(sym, 0.0), cfg, daily, int(time.time() * 1000)))
                continue
            df_ltf = client.fetch_ohlcv_df(sym, cfg.timeframe, limit=ltf_limit)
            df_htf = client.fetch_ohlcv_df(sym, cfg.htf_timeframe, limit=400)
            px = live_prices.get(sym, 0.0)
            plan = evaluate_asset_strategy(
                sym, df_ltf, df_htf, px, cfg, underlying_type=get_underlying_type(client, sym)
            )
            plans.append(plan)
        except WaitingForRetry:
            continue
        except Exception as exc:
            logger.warning(f"[{sym}] Bỏ qua lần quét này do lỗi dữ liệu: {exc}")

    plans.sort(
        key=lambda p: (1 if p.action in ("LONG", "SHORT") else 0, p.score),
        reverse=True,
    )
    return plans


def discover_binance_futures_assets(cfg: MultiBotV3Config, keyword: str = "") -> None:
    """
    Tra cứu trực tiếp danh sách tài sản Hợp đồng Vĩnh cửu USDT trên Binance Mainnet
    (chia theo nhóm Hàng hóa / Cổ phiếu TradFi / Crypto) để người dùng chỉ việc gõ mã ngắn vào `watchlist.txt`.
    """
    ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
    markets = ex.load_markets()
    kw = (keyword or "").strip().upper()
    current_set = set(cfg.watchlist)

    grouped: dict[str, list[str]] = {"COMMODITY": [], "TRADFI": [], "CRYPTO": [], "OTHER": []}
    for sym, m in markets.items():
        if not m.get("swap") or m.get("quote") != "USDT" or not m.get("linear"):
            continue
        status = str((m.get("info") or {}).get("status") or "TRADING")
        if not m.get("active", True) or status != "TRADING":
            continue
        base = str(m.get("base") or sym.split("/")[0]).upper()
        utype = str((m.get("info") or {}).get("underlyingType") or "")
        cat = classify_asset_category(sym, utype)
        if kw and (kw not in base and kw not in cat and kw not in utype.upper()):
            continue
        tag = f"{base}*" if sym in current_set else base
        grouped.setdefault(cat, []).append(tag)

    print("\n" + "=" * 96)
    print(f" TRA CỨU MÃ HỢP ĐỒNG VĨNH CỬU USDT TRÊN BINANCE FUTURES (Dấu * = Đang bật trong {cfg.watchlist_file.name})")
    print("=" * 96)
    for cat, label in [
        ("COMMODITY", "1. HÀNG HÓA / KIM LOẠI QUÝ (COMMODITY)"),
        ("TRADFI", "2. CỔ PHIẾU & ETF QUỐC TẾ (TRADFI)"),
        ("CRYPTO", "3. TÀI SẢN SỐ (CRYPTO - Hiển thị tối đa 40 mã tiêu biểu)"),
    ]:
        items = sorted(set(grouped.get(cat, [])))
        if not items:
            continue
        shown = items[:40] if (cat == "CRYPTO" and not kw) else items
        suffix = f" ... (+{len(items) - 40} mã khác, gõ `--discover TÊN_MÃ` để lọc)" if len(items) > len(shown) else ""
        print(f"• {label} ({len(items)} mã):")
        print(f"  {', '.join(shown)}{suffix}\n")
    print(f"-> Mẹo: Muốn thêm/bớt mã nào, bạn chỉ cần mở duy nhất file `{cfg.watchlist_file.name}` và gõ mã ngắn (vd: AAPL, XAG)!")
    print("=" * 96 + "\n")


def position_label(sym_state: dict | None) -> str:
    return position_strategy(sym_state) if sym_state else "không do bot này mở"


def print_trend_table(
    client: MultiAssetFuturesClientV3, plans: list[AssetSignalPlan], budget: dict, active_positions: dict
) -> None:
    print("-" * 108)
    print(" CRYPTOTREND 4H (vào khi nến 4H đóng ngoài biên 20 nến + khối lượng > TB + ADX > 20)")
    print("-" * 108)
    print(f"{'Tài sản':<17} {'Giá':>11} {'Đáy 20 nến':>12} {'Đỉnh 20 nến':>12} {'ADX':>6} {'KL/TB':>6} {'Tín hiệu':>9}")
    for p in plans:
        m = p.metrics
        print(
            f"{p.symbol + ('*' if p.symbol in active_positions else ''):<17} {m['live_price']:>11} "
            f"{m['entry_low']:>12.2f} {m['entry_high']:>12.2f} {m['adx']:>6.1f} {m['vol_ratio']:>6.2f} {p.action:>9}"
        )
        print(f"    {p.reason}")
        if p.action != "HOLD":
            dyn = client.compute_dynamic_trade_margin(p.symbol, budget, p.sl_pct_actual)
            print(
                f"    -> Margin ~{dyn['final_margin_usdt']:.2f}$ | Rủi ro ~{dyn['est_max_loss_usdt']:.2f}$ "
                f"({dyn['est_max_loss_pct']:.2f}% ví) | SL={client.round_price(p.symbol, p.sl_price)}"
            )


def print_dip_table(client: MultiAssetFuturesClientV3, plans: list[AssetSignalPlan], budget: dict, blocked: dict) -> None:
    print("-" * 108)
    print(" DIPBUY NGÀY (mua khi phiên trước có IBS < 0.25 + RSI5 < 25 + trên SMA200; vào đầu phiên Mỹ kế tiếp)")
    print("-" * 108)
    print(f"{'Tài sản':<17} {'Giá':>11} {'SMA200':>11} {'IBS':>6} {'RSI5':>6} {'SL cách':>8} {'Phiên':>11} {'Tín hiệu':>9}")
    for p in plans:
        m = p.metrics
        print(
            f"{p.symbol:<17} {m['live_price']:>11} {m['sma']:>11.2f} {m['ibs']:>6.2f} {m['rsi']:>6.1f} "
            f"{p.sl_pct_actual*100:>7.1f}% {m['bar_date']:>11} {p.action:>9}"
        )
        print(f"    {p.reason}")
        if p.action != "HOLD":
            dyn = client.compute_dynamic_trade_margin(p.symbol, budget, p.sl_pct_actual)
            print(
                f"    -> Margin ~{dyn['final_margin_usdt']:.2f}$ | Rủi ro ~{dyn['est_max_loss_usdt']:.2f}$ "
                f"({dyn['est_max_loss_pct']:.2f}% ví) | SL={client.round_price(p.symbol, p.sl_price)} {blocked.get(p.symbol, '')}"
            )


def print_swing_table(
    client: MultiAssetFuturesClientV3,
    cfg: MultiBotV3Config,
    swing_plans: list[AssetSignalPlan],
    active_positions: dict,
    budget: dict,
    streak: dict,
    blocked: dict,
) -> None:
    print("-" * 108)
    print(
        f" SWING 1H (Ngưỡng vào lệnh: Score >= {cfg.min_signal_score:.0f}/100 | Lọc Regime + Volume Profile)"
    )
    print("-" * 108)
    htf_lbl = cfg.htf_timeframe.upper()
    header = (
        f"{'#':<3} {'Tài sản':<15} {'Giá':>10} {htf_lbl + ' Bias':>8} {'Regime (' + htf_lbl + ')':>14} "
        f"{'VP Zone':>10} {'POC':>10} {'VolScale':>9} {'Tín hiệu':>9} {'Score':>6}"
    )
    print(header)
    print("-" * 108)

    for idx, p in enumerate(swing_plans, start=1):
        m = p.metrics
        pos_tag = "*" if p.symbol in active_positions else " "
        vscale_str = f"{p.vol_scale_factor*100:.0f}%"
        print(
            f"{idx:<2}{pos_tag} {p.symbol:<15} {m['live_price']:>10} {p.htf_bias:>8} "
            f"{p.market_regime:>14} {p.vp_zone:>10} {m['vp_poc']:>10} "
            f"{vscale_str:>9} {p.action:>9} {p.score:>6.1f}"
        )

    print("-" * 108)
    triggered = [p for p in swing_plans if p.action in ("LONG", "SHORT")]
    if triggered:
        print(" CHI TIẾT KÈO ĐỦ ĐIỀU KIỆN (Đã qua lọc Regime + Patrick Nill PBD/VP):")
        for p in triggered:
            in_pos = " [ĐANG GIỮ VỊ THẾ]" if p.symbol in active_positions else ""
            dyn = client.compute_dynamic_trade_margin(
                p.symbol,
                budget,
                p.sl_pct_actual,
                p.vol_scale_factor,
                streak["size_factor"] if not streak["is_in_cooldown"] else cfg.streak_recovery_size_factor,
            )
            print(
                f"  • {p.symbol} [{p.action}] Score={p.score}/100{in_pos}: {p.reason}\n"
                f"    -> Margin dự kiến: ~{dyn['final_margin_usdt']:.2f}$ (Rủi ro SL ~{dyn['est_max_loss_usdt']:.2f}$ = {dyn['est_max_loss_pct']:.2f}% ví) | "
                f"SL={client.round_price(p.symbol, p.sl_price)} (-{p.sl_pct_actual*100:.2f}%) | "
                f"TP1={client.round_price(p.symbol, p.tp1_price)} | TP2={client.round_price(p.symbol, p.tp2_price)}"
            )
    else:
        print("• Hiện chưa có mã nào đồng thời vượt qua bộ lọc Regime, Volume Profile và ngưỡng Score tối ưu.")

    if any(blocked.values()):
        print("-" * 108)
        print(" ĐANG TẠM KHÔNG MỞ LỆNH MỚI (bộ lọc phiên & lịch báo cáo):")
        for sym, why in blocked.items():
            if why:
                print(f"  • {sym.split('/')[0]:<6}: {why}")


def print_portfolio_status(
    client: MultiAssetFuturesClientV3, cfg: MultiBotV3Config, logger: logging.Logger
) -> None:
    env_label = "DEMO TRADING (demo.binance.com)" if cfg.demo_mode else "MAINNET (TIỀN THẬT)"
    init_info = client.initialize()
    wallet = client.fetch_futures_usdt_wallet()
    active_positions = client.get_all_open_positions()
    budget = client.compute_portfolio_budget(wallet, len(active_positions))
    streak = client.get_streak_guard_status()
    plans = scan_all_watchlist(client, cfg, logger, DailyBars())
    calendar = build_earnings_calendar(cfg)
    refresh_earnings(client, cfg, calendar)
    blocked = {p.symbol: plan_block_reason(client, cfg, calendar, p) for p in plans}

    print("\n" + "=" * 108)
    print(f" MULTI-ASSET BOT v4 - BẢNG ĐIỀU KHIỂN [{env_label}]")
    print("=" * 108)
    wl_short = ", ".join(s.split("/")[0] for s in cfg.watchlist)
    print(
        f"• Danh mục ({len(cfg.watchlist):>2} mã): Đọc từ `{cfg.watchlist_file.name}` -> {wl_short}"
    )
    print(
        "• Phạm vi vốn     : CHỈ VÍ USD-M FUTURES (Tuyệt đối không lấy tiền từ ví Spot/Funding)"
    )
    print(
        f"• Số dư Ví Futures: Tổng = {budget['wallet_total_usdt']:.2f} USDT | "
        f"Đang ký quỹ = {budget['used_usdt']:.2f} USDT | Khả dụng = {budget['free_usdt']:.2f} USDT"
    )
    cap_note = (
        f"Giới hạn trần {cfg.futures_budget_cap_usdt:.2f} USDT"
        if cfg.futures_budget_cap_usdt > 0
        else "Tự động 100% theo ví Futures"
    )
    print(
        f"• Quản trị Vốn    : Ngân sách = {budget['effective_budget_usdt']:.2f} USDT ({cap_note}) | "
        f"Đòn bẩy: x{cfg.leverage} ({cfg.margin_mode.upper()}) | Dự phòng 20%: {budget['reserve_usdt']:.2f} USDT"
    )
    print(f"• Phân công       : {describe_assignment(client.valid_watchlist, cfg)}")
    print(
        f"• Slot            : Tối đa {cfg.max_concurrent_positions} lệnh, trong đó CryptoTrend tối đa "
        f"{cfg.crypto_trend_max_positions}"
    )
    daily = client.load_full_state()["daily_guard"]
    if cfg.max_daily_loss_pct > 0:
        print(
            f"• Dừng lỗ ngày    : {cfg.max_daily_loss_pct*100:.1f}% | "
            + (
                f"Ngày {daily['day']} UTC bắt đầu {daily['start_equity']:.2f} USDT"
                f"{' -> ĐANG DỪNG' if daily.get('tripped') else ''}"
                if daily
                else "Bắt đầu tính khi bot chạy"
            )
        )
    risk_mode_str = (
        f"Patrick Nill Đều Tay ({cfg.risk_per_trade_pct*100:.2f}% ví = tối đa ~{budget['max_risk_per_trade_usdt']:.2f} USDT lỗ/lệnh) + EWMA Vol-Scaling"
        if cfg.enable_risk_based_sizing
        else "Chia đều theo trần Slot + EWMA Vol-Scaling"
    )
    print(
        f"• Cơ chế Đi Vốn   : {risk_mode_str} "
        f"(Trần Slot: {budget['target_slot_margin_usdt']:.2f} USDT | Rảnh/Slot: {budget['safe_slot_margin_usdt']:.2f} USDT)"
    )
    print(
        f"• Nghỉ (chỉ Swing): {streak['status_label']} "
        f"(Thắng/Thua đã theo dõi: {streak['wins_total']}W / {streak['losses_total']}L)"
    )
    if init_info["skipped_symbols"]:
        skipped_str = ", ".join(f"{s} ({r})" for s, r in init_info["skipped_symbols"])
        print(f"• Mã tạm bỏ qua   : {skipped_str}")

    trend_plans = [p for p in plans if p.strategy == CRYPTO_TREND]
    swing_plans = [p for p in plans if p.strategy == SWING]
    if trend_plans:
        print_trend_table(client, trend_plans, budget, active_positions)
    dip_plans = [p for p in plans if p.strategy == DIP_BUY]
    if dip_plans:
        print_dip_table(client, dip_plans, budget, blocked)
    if swing_plans:
        print_swing_table(client, cfg, swing_plans, active_positions, budget, streak, blocked)

    print("-" * 108)
    print(f" VỊ THẾ ĐANG MỞ ({len(active_positions)}/{cfg.max_concurrent_positions} SLOTS):")
    if not active_positions:
        print("  • Không có vị thế nào đang mở.")
    else:
        positions_state = client.load_full_state()["positions"]
        for sym, pos in active_positions.items():
            try:
                order_count = str(len(client.fetch_symbol_open_orders(sym))) if sym in client.markets else "0"
            except Exception as exc:
                order_count = f"không đọc được ({type(exc).__name__})"
            print(
                f"  • {sym:<15} | {position_label(positions_state.get(sym))} | {pos['side']:<5} {pos['contracts']} @ {pos['entry_price']:.2f} USDT | "
                f"Notional ~{pos['notional']:.2f} USDT | PnL: {pos['unrealized_pnl']:+.2f} USDT | "
                f"Lệnh SL/TP chờ: {order_count}"
            )
    print("=" * 108 + "\n")


def run_demo_test_order(
    raw_symbol: str,
    side: str,
    client: MultiAssetFuturesClientV3,
    cfg: MultiBotV3Config,
    logger: logging.Logger,
) -> None:
    if not cfg.demo_mode:
        logger.error("Lệnh --test-order chỉ cho phép chạy khi DEMO_MODE=true để bảo vệ tiền thật!")
        sys.exit(1)

    client.initialize()
    symbol = normalize_symbol_input(raw_symbol, client.valid_watchlist)
    if symbol not in client.markets:
        logger.error(f"Không tìm thấy mã {symbol} trên Binance Futures!")
        sys.exit(1)

    active_positions = client.get_all_open_positions()
    if symbol in active_positions:
        logger.warning(f"Đã có vị thế mở tại {symbol}. Hãy đóng trước khi test lệnh mới.")
        return

    if len(active_positions) >= cfg.max_concurrent_positions:
        logger.warning(
            f"Đã chạm trần tối đa {len(active_positions)}/{cfg.max_concurrent_positions} lệnh mở cùng lúc! "
            f"Hãy đóng bớt vị thế trước khi mở lệnh mới."
        )
        return

    wallet = client.fetch_futures_usdt_wallet()
    budget = client.compute_portfolio_budget(wallet, len(active_positions))
    streak = client.get_streak_guard_status()

    pos_side = side.upper()
    if strategy_for(symbol, cfg) == DIP_BUY:
        logger.error(f"--test-order chưa hỗ trợ mã DipBuy ({symbol}). Dùng BTC hoặc ETH.")
        return
    is_trend = strategy_for(symbol, cfg) == CRYPTO_TREND
    if is_trend:
        df = client.fetch_ohlcv_df(symbol, crypto_trend.TIMEFRAME, limit=crypto_trend.FETCH_BARS)
        live_price = client.fetch_live_prices([symbol]).get(symbol, float(df.iloc[-1]["close"]))
        plan = crypto_trend.evaluate_live(symbol, df, live_price, cfg)
        sl, tp1, tp2 = crypto_trend.initial_stop(pos_side, live_price, plan.metrics["atr"]), 0.0, 0.0
        sl_p = abs(live_price - sl) / live_price
    else:
        ltf_limit = max(220, cfg.vp_lookback_bars + 10)
        df_ltf = client.fetch_ohlcv_df(symbol, cfg.timeframe, limit=ltf_limit)
        df_htf = client.fetch_ohlcv_df(symbol, cfg.htf_timeframe, limit=400)
        live_price = client.fetch_live_prices([symbol]).get(symbol, float(df_ltf.iloc[-1]["close"]))
        plan = evaluate_asset_strategy(symbol, df_ltf, df_htf, live_price, cfg)
        sl, tp1, tp2, sl_p, _, _ = calculate_sl_tp_levels(pos_side, live_price, float(plan.metrics["ltf_atr"]), cfg)
    eff_streak_fac = 1.0 if is_trend else (streak["size_factor"] or cfg.streak_recovery_size_factor)
    dyn = client.compute_dynamic_trade_margin(
        symbol, budget, sl_p, plan.vol_scale_factor, eff_streak_fac
    )

    try:
        res = client.open_position_with_sl_tp(
            symbol=symbol,
            pos_side=pos_side,
            entry_ref_price=live_price,
            slot_margin_usdt=dyn["final_margin_usdt"],
            sl_price=sl,
            tp1_price=tp1,
            tp2_price=tp2,
            score=plan.score,
            sizing_meta=dyn,
            strategy=CRYPTO_TREND if is_trend else SWING,
            exit_mode="trail" if is_trend else "tp",
            signal_bar_ts=plan.signal_bar_ts,
        )
    except Exception as exc:
        if "-4411" in str(exc) or "TradFi-Perps agreement" in str(exc):
            logger.error(
                f"[{symbol}] Tài khoản chưa ký điều khoản 'TradFi-Perps Agreement' trên web Binance (-4411). "
                f"Hãy mở cặp {symbol.split('/')[0]}USDT trên web Binance Futures -> bấm tích đồng ý 1 lần!"
            )
            return
        raise

    logger.info(
        f"[TEST DEMO v4 THÀNH CÔNG] {symbol} {pos_side} {res['sizing']['total_qty']} | "
        f"Margin ~{res['sizing']['actual_margin_usdt']} USDT (Rủi ro SL ~{dyn['est_max_loss_pct']:.2f}% ví) | "
        f"SL={res['state']['sl_price']} | "
        + ("SL bám, không TP" if is_trend else f"TP1={res['state']['tp1_price']} | TP2={res['state']['tp2_price']}")
    )


def trail_open_position(
    client: MultiAssetFuturesClientV3, pos: dict, sym_state: dict, live_price: float, now_ms: int
) -> tuple[bool, str]:
    """Dời SL bám của một vị thế CryptoTrend. Trả về (đã xử lý xong nến này chưa, thông báo)."""
    sym = pos["symbol"]
    tf_ms = crypto_trend.TF_MS
    df = client.fetch_ohlcv_df(sym, crypto_trend.TIMEFRAME, limit=crypto_trend.FETCH_BARS)
    df = crypto_trend.keep_closed_bars(df, crypto_trend.TIMEFRAME, now_ms)
    if df.empty or int(df["timestamp"].iloc[-1]) < now_ms // tf_ms * tf_ms - tf_ms:
        return False, ""  # Sàn chưa trả nến vừa đóng -> lần quét sau thử lại
    stop = crypto_trend.trailing_stop(
        crypto_trend.TrendArrays(df),
        pos["side"].upper(),
        float(sym_state["sl_price"]),
        int(sym_state.get("signal_bar_ts") or 0),
    )
    return True, client.update_trailing_stop(pos, live_price, stop) or ""


def manage_dip_position(
    client: MultiAssetFuturesClientV3, pos: dict, sym_state: dict, daily: DailyBars, now_ms: int
) -> str:
    """Đóng vị thế DipBuy khi có tín hiệu ra, chỉ trong phiên chính Mỹ."""
    if session_block_reason("EQUITY", "TRADFI", now_ms, 0, 0):
        return ""
    bars = daily.closed_bars(pos["symbol"].split("/")[0], now_ms)
    entry_date = to_new_york(int(float(sym_state["opened_at_ts"]) * 1000)).date()
    why = dip_buy.exit_reason(bars, entry_date)
    if not why or not client.close_on_signal(pos):
        return ""
    return f"[{pos['symbol']}] DipBuy đóng vị thế: {why} | PnL tạm tính {pos.get('unrealized_pnl', 0.0):+.2f}$"


def run_portfolio_loop(
    client: MultiAssetFuturesClientV3, cfg: MultiBotV3Config, logger: logging.Logger
) -> None:
    env_label = "DEMO (demo.binance.com)" if cfg.demo_mode else "MAINNET (TIỀN THẬT)"
    init_info = client.initialize()
    logger.info(
        f"Khởi động Multi-Asset Bot v4 [{env_label}] | "
        f"Theo dõi {len(client.valid_watchlist)} tài sản: {', '.join(s.split('/')[0] for s in client.valid_watchlist)} | "
        f"{describe_assignment(client.valid_watchlist, cfg)} | Tối đa {cfg.max_concurrent_positions} lệnh x{cfg.leverage} | "
        f"Risk/Trade={cfg.risk_per_trade_pct*100:.2f}%"
    )
    if init_info["skipped_symbols"]:
        skipped_msg = ", ".join(f"{s} ({r})" for s, r in init_info["skipped_symbols"])
        logger.warning(
            f"Tạm bỏ qua {len(init_info['skipped_symbols'])} mã chưa hỗ trợ trên [{env_label}]: {skipped_msg}"
        )

    calendar = build_earnings_calendar(cfg)
    daily = DailyBars()
    last_logged_candle_ts = None
    last_block_log: dict[str, str] = {}
    symbol_cooldown_until: dict[str, float] = {}
    trailed_bar: dict[str, int] = {}
    entered_bar: dict[str, int] = {}  # Mỗi nến tín hiệu chỉ được vào tối đa một lần
    tradfi_agreement_cooldown_until: float = 0.0

    while True:
        try:
            active_positions = client.get_all_open_positions()

            # 1. Dọn dẹp các lệnh SL/TP mồ côi & cập nhật bộ đếm 'Nghỉ lấy nhịp'
            cleaned, streak_events = client.cleanup_closed_symbols_orders(
                active_positions, track_outcomes=True
            )
            if cleaned:
                logger.info(f"Đã dọn lệnh chờ sau khi đóng vị thế: {', '.join(cleaned)}")
            for ev in streak_events:
                logger.info(ev)

            # 2. Quản lý các vị thế đang mở (Dời SL về Hòa Vốn khi khớp TP1 + Đảm bảo luôn có SL)
            # Lưu ý: Luôn bảo vệ vị thế đang mở ngay cả khi bot đang trong thời gian Nghỉ lấy nhịp!
            if active_positions:
                pos_symbols = [s for s in active_positions if s in client.markets]
                live_pos_prices = client.fetch_live_prices(pos_symbols) if pos_symbols else {}
                for sym, pos in active_positions.items():
                    # Lỗi ở một mã không được làm các vị thế còn lại mất bảo vệ
                    try:
                        msg = client.manage_position_protection(pos, live_pos_prices.get(sym, 0.0))
                    except Exception as exc:
                        logger.error(f"[{sym}] Lỗi khi kiểm tra SL/TP (thử lại lần quét sau): {exc}")
                        continue
                    if msg:
                        logger.info(msg)

                # 2b. CryptoTrend: dời SL bám mỗi khi có nến 4H mới đóng
                positions_state = client.load_full_state()["positions"]
                now_ms = int(time.time() * 1000)
                bar_no = now_ms // crypto_trend.TF_MS
                for sym, pos in active_positions.items():
                    sym_state = positions_state.get(sym)
                    if not sym_state or sym_state.get("exit_mode") != "trail" or trailed_bar.get(sym) == bar_no:
                        continue
                    try:
                        done, msg = trail_open_position(client, pos, sym_state, live_pos_prices.get(sym, 0.0), now_ms)
                    except Exception as exc:
                        logger.error(f"[{sym}] Chưa dời được SL bám (SL cũ vẫn giữ, thử lại lần quét sau): {exc}")
                        continue
                    if done:
                        trailed_bar[sym] = bar_no
                    if msg:
                        logger.info(msg)

                # 2c. DipBuy: đóng khi giá hồi phục hoặc giữ quá lâu
                for sym, pos in active_positions.items():
                    sym_state = positions_state.get(sym)
                    if not sym_state or position_strategy(sym_state) != DIP_BUY:
                        continue
                    # Đã giữ trong hôm nay thì không mua lại bằng tín hiệu của phiên trước
                    entered_bar[sym] = dip_buy.bar_ts(previous_session(to_new_york(now_ms).date()))
                    try:
                        msg = manage_dip_position(client, pos, sym_state, daily, now_ms)
                    except WaitingForRetry:
                        continue
                    except Exception as exc:
                        logger.error(f"[{sym}] Chưa kiểm tra được tín hiệu đóng (SL vẫn giữ, sẽ thử lại): {exc}")
                        continue
                    if msg:
                        logger.info(msg)

            # 3. Các chốt dừng: lỗ trong ngày (mọi chiến lược) và nghỉ sau chuỗi thua (chỉ Swing)
            wallet = client.fetch_futures_usdt_wallet()
            day_guard = client.check_daily_loss_guard(wallet["wallet_total"])
            if day_guard["just_tripped"]:
                logger.warning(
                    f"[DỪNG NGÀY] Tài sản {wallet['wallet_total']:.2f}$ đã giảm >= {cfg.max_daily_loss_pct*100:.1f}% so với "
                    f"đầu ngày ({day_guard['start_equity']:.2f}$) -> Ngừng mở lệnh mới tới 00:00 UTC (7h sáng VN)."
                )
            if day_guard["blocked"]:
                time.sleep(cfg.poll_interval_seconds)
                continue
            streak = client.get_streak_guard_status()

            # 4. Kiểm tra số slot còn trống
            slots_left = cfg.max_concurrent_positions - len(active_positions)

            if slots_left <= 0:
                pnl_sum = sum(p["unrealized_pnl"] for p in active_positions.values())
                held_list = ", ".join(
                    f"{s.split('/')[0]}({p['side']} {p['unrealized_pnl']:+.2f}$)"
                    for s, p in active_positions.items()
                )
                logger.info(
                    f"Danh mục đã đầy ({len(active_positions)}/{cfg.max_concurrent_positions} lệnh): "
                    f"{held_list} | Tổng PnL tạm tính: {pnl_sum:+.2f} USDT"
                )
            else:
                budget = client.compute_portfolio_budget(wallet, len(active_positions))
                plans = scan_all_watchlist(client, cfg, logger, daily)

                refresh_earnings(client, cfg, calendar)
                now_ts = time.time()
                sym_sl_cd = streak.get("symbol_sl_cooldowns") or {}
                candidates = [
                    p
                    for p in plans
                    if p.action in ("LONG", "SHORT")
                    and p.symbol not in active_positions
                    and now_ts >= symbol_cooldown_until.get(p.symbol, 0.0)
                    and entered_bar.get(p.symbol) != p.signal_bar_ts
                    and (
                        p.strategy != SWING
                        or (not streak["is_in_cooldown"] and now_ts >= float(sym_sl_cd.get(p.symbol, 0.0)))
                    )
                    and not (
                        p.asset_group == "TRADFI"
                        and now_ts < tradfi_agreement_cooldown_until
                    )
                ]

                allowed = []
                for cand in candidates:
                    why = plan_block_reason(client, cfg, calendar, cand)
                    if not why:
                        allowed.append(cand)
                    elif last_block_log.get(cand.symbol) != why:
                        last_block_log[cand.symbol] = why
                        logger.info(f"[{cand.symbol}] Có tín hiệu {cand.action} (Score={cand.score}) nhưng bỏ qua: {why}")
                candidates = allowed

                opened_this_round = 0
                for cand in candidates:
                    cur_open_count = len(active_positions)
                    no_slot = slot_block_reason(
                        cand.strategy, active_positions, client.load_full_state()["positions"], cfg
                    )
                    if no_slot:
                        if last_block_log.get(cand.symbol) != no_slot:
                            last_block_log[cand.symbol] = no_slot
                            logger.info(f"[{cand.symbol}] Có tín hiệu {cand.action} nhưng bỏ qua: {no_slot}")
                        continue

                    # Quy tắc 2+1 Slot của Swing: Slot thứ 3 chỉ mở khi TRENDING + Score >= third_slot_min_score
                    if cand.strategy == SWING and cur_open_count >= cfg.base_concurrent_positions and not (
                        cand.market_regime == "TRENDING"
                        and cand.score >= cfg.third_slot_min_score
                    ):
                        continue

                    if budget["safe_slot_margin_usdt"] <= 0:
                        logger.warning(
                            "Margin khả dụng trong ví Futures (sau khi trừ 20% dự phòng) không đủ mở thêm lệnh."
                        )
                        break

                    dyn = client.compute_dynamic_trade_margin(
                        cand.symbol,
                        budget,
                        cand.sl_pct_actual,
                        cand.vol_scale_factor,
                        streak["size_factor"] if cand.strategy == SWING else 1.0,
                    )
                    trade_margin = dyn["final_margin_usdt"]

                    sizing_check = client.calculate_symbol_quantities(
                        cand.symbol, cand.entry_price, trade_margin
                    )
                    if not sizing_check["tradable"]:
                        logger.info(
                            f"[{cand.symbol}] Có tín hiệu {cand.action} (Score={cand.score}) nhưng bỏ qua: "
                            f"{sizing_check['reason']} -> Xét kèo tối ưu tiếp theo."
                        )
                        continue

                    logger.info(
                        f"VÀO LỆNH #{opened_this_round + 1} [{cand.symbol} - {cand.action} - {cand.strategy}] {cand.reason}"
                    )
                    try:
                        res = client.open_position_with_sl_tp(
                            symbol=cand.symbol,
                            pos_side=cand.action,
                            entry_ref_price=cand.entry_price,
                            slot_margin_usdt=trade_margin,
                            sl_price=cand.sl_price,
                            tp1_price=cand.tp1_price,
                            tp2_price=cand.tp2_price,
                            score=cand.score,
                            sizing_meta=dyn,
                            strategy=cand.strategy,
                            exit_mode=cand.exit_mode,
                            signal_bar_ts=cand.signal_bar_ts,
                        )
                    except Exception as order_exc:
                        err_str = str(order_exc)
                        if "-4411" in err_str or "TradFi-Perps agreement" in err_str:
                            tradfi_agreement_cooldown_until = time.time() + 600.0
                            symbol_cooldown_until[cand.symbol] = time.time() + 600.0
                            logger.warning(
                                f"[{cand.symbol}] Tài khoản chưa ký điều khoản 'TradFi-Perps Agreement' (-4411) -> "
                                f"Tạm bỏ qua nhóm TradFi 10 phút."
                            )
                        else:
                            symbol_cooldown_until[cand.symbol] = time.time() + 300.0
                            logger.error(
                                f"[{cand.symbol}] Không mở được lệnh ({err_str}) -> Tạm bỏ qua 5 phút và xét kèo tiếp theo."
                            )
                        # Lệnh có thể đã khớp dù báo lỗi -> đọc lại vị thế thật trước khi xét kèo kế tiếp
                        active_positions = client.get_all_open_positions()
                        continue

                    entered_bar[cand.symbol] = cand.signal_bar_ts
                    exits = {
                        "trail": "SL bám 10 nến 4H, không TP",
                        "signal": "SL cố định, đóng khi giá hồi phục hoặc sau 7 phiên",
                    }.get(cand.exit_mode, f"TP1={res['state']['tp1_price']} | TP2={res['state']['tp2_price']}")
                    logger.info(
                        f"[{cand.symbol}] ĐÃ KHỚP {cand.action} {res['sizing']['total_qty']} | "
                        f"SL={res['state']['sl_price']} | {exits}"
                    )
                    opened_this_round += 1
                    active_positions[cand.symbol] = {"side": cand.action}
                    budget = client.compute_portfolio_budget(
                        client.fetch_futures_usdt_wallet(), len(active_positions)
                    )

                if opened_this_round == 0 and client.valid_watchlist:
                    ref_df = client.fetch_ohlcv_df(client.valid_watchlist[0], cfg.timeframe, limit=3)
                    closed_ts = int(ref_df.iloc[-2]["timestamp"])
                    if closed_ts != last_logged_candle_ts:
                        top3 = ", ".join(
                            f"{p.symbol.split('/')[0]}({p.market_regime}: {p.reason})"
                            if p.strategy != SWING
                            else f"{p.symbol.split('/')[0]}({p.market_regime}:{p.score})"
                            for p in plans[:6]
                        )
                        logger.info(
                            f"[QUÉT v4] Slot: {len(active_positions)}/{cfg.max_concurrent_positions} | "
                            f"Ví rảnh: {budget['free_usdt']:.2f}$ | {top3}"
                        )
                        last_logged_candle_ts = closed_ts

        except KeyboardInterrupt:
            logger.info("Đã dừng Multi-Asset Bot v3 theo yêu cầu người dùng (Ctrl+C).")
            break
        except Exception as exc:
            logger.error(f"Lỗi trong vòng lặp (thử lại sau {cfg.poll_interval_seconds}s): {exc}")

        time.sleep(cfg.poll_interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Asset Trading Bot v4 (Binance Futures)"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Xem bảng điều khiển: ví Futures, phân công chiến lược, tín hiệu và vị thế",
    )
    parser.add_argument(
        "--test-order",
        nargs=2,
        metavar=("SYMBOL", "SIDE"),
        help="Đặt thử 1 lệnh trên DEMO với cơ chế đi vốn đều tay + Vol-Scaling, vd: --test-order ETH long",
    )
    parser.add_argument(
        "--close",
        metavar="SYMBOL",
        help="Đóng ngay vị thế của 1 mã, vd: --close ETH",
    )
    parser.add_argument(
        "--close-all",
        action="store_true",
        help="Đóng toàn bộ vị thế đang mở và hủy sạch lệnh SL/TP chờ",
    )
    parser.add_argument(
        "--reset-streak",
        action="store_true",
        help="Xóa thời gian chờ 'Nghỉ lấy nhịp' và đưa khối lượng về lại 100%% chuẩn",
    )
    parser.add_argument(
        "--discover",
        nargs="?",
        const="",
        metavar="TỪ_KHÓA",
        help="Tra cứu danh sách mã TradFi / Hàng hóa / Crypto đang có trên Binance (vd: --discover hoặc --discover tradfi)",
    )
    args = parser.parse_args()

    if args.discover is not None:
        cfg = MultiBotV3Config.from_env(require_credentials=False)
        discover_binance_futures_assets(cfg, args.discover)
        return

    cfg = MultiBotV3Config.from_env()
    logger = setup_logging(Path(__file__).resolve().parent / "bot.log")
    client = MultiAssetFuturesClientV3(cfg)

    if args.reset_streak:
        st = client.load_full_state()
        st["streak_guard"] = dict(DEFAULT_STREAK_GUARD)
        client.save_full_state(st)
        logger.info("Đã reset bộ đếm chuỗi thua & khôi phục 100% khối lượng giao dịch chuẩn.")
    elif args.status:
        print_portfolio_status(client, cfg, logger)
    elif args.test_order:
        sym_arg, side_arg = args.test_order
        if side_arg.lower() not in ("long", "short"):
            logger.error("SIDE phải là 'long' hoặc 'short' (vd: --test-order XAU long)")
            sys.exit(1)
        run_demo_test_order(sym_arg, side_arg, client, cfg, logger)
    elif args.close:
        client.initialize()
        target_sym = normalize_symbol_input(args.close, client.valid_watchlist)
        res = client.close_symbol_position(target_sym)
        if res:
            logger.info(f"Đã đóng vị thế {target_sym} thành công (Order ID: {res.get('id')}).")
        else:
            logger.info(f"Không có vị thế mở tại {target_sym} (đã dọn lệnh chờ nếu có).")
    elif args.close_all:
        client.initialize()
        closed = client.close_all_portfolio_positions()
        logger.info(
            f"Đã đóng toàn bộ vị thế: {', '.join(closed) if closed else 'Không có vị thế mở'}."
        )
    else:
        run_portfolio_loop(client, cfg, logger)


if __name__ == "__main__":
    main()
