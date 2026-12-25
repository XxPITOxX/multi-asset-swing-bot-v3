"""Nối Telegram với phần giao dịch: lệnh, nút bấm, xác nhận, báo cáo."""
import html
import logging
import queue
import secrets
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone

from hybrid import brief, journal, risk
from hybrid.alerts import Monitor, session_start
from hybrid.client import Event, HybridClient, short
from hybrid.config import ALERTS_FILE, HybridConfig
from hybrid.levels import MAX_STOP_ATR, auto_stop, compute_levels, fetch_bars
from hybrid.risk import OrderError, OrderRequest
from hybrid.telegram import Incoming, Telegram

logger = logging.getLogger("hybrid")
STATUS, PNL, PAUSE, RESUME = "📊 Trạng thái", "💰 PnL", "⏸ Tạm dừng", "▶️ Mở lại"
CLOSE_ALL, HELP, BRIEF = "🧯 Đóng hết", "❓ Trợ giúp", "📰 Bản tin"
WATCH, JOURNAL = "🔔 Cảnh báo", "📒 Nhật ký"
JOURNAL_DAYS, JOURNAL_MAX_DAYS = 7, 30
MAX_DRIFT_R = 0.25  # giá chạy quá 1/4 R từ lúc xem kế hoạch thì phải xác nhận lại
FEE_WARNING_R = 0.25
STALE_ALERT_SECONDS = 15 * 60  # nút LONG/SHORT của cảnh báo cũ hơn mức này bị từ chối: setup thường đã chạy xong
MIN_HINT_ATR = 0.5  # giá đã sát SL của cảnh báo thì SL đó quá ngắn, tính lại
OUTAGE_ALERT_SECONDS = 30
BRIEF_RETRY_SECONDS = 60


class App:
    def __init__(self, cfg: HybridConfig, client: HybridClient, tg: Telegram):
        self.cfg, self.client, self.tg = cfg, client, tg
        self._pending: dict[str, tuple[float, str, object]] = {}  # mã dùng một lần -> (hết hạn, việc, dữ liệu)
        self._failing_since = 0.0
        self._failure_told = False
        self._brief_thread: threading.Thread | None = None
        self._journal_thread: threading.Thread | None = None
        self._brief_done: queue.Queue = queue.Queue()  # (ngày, mã gợi ý) do luồng bản tin báo về
        self._brief_retry_at = 0.0
        symbols = {short(s): s for s in client.valid_watchlist}
        alerts_file = cfg.base.state_file.with_name(ALERTS_FILE)
        self.monitor = Monitor(client.kinds(), lambda base, x: client.fmt(symbols[base], x), tg.send, alerts_file)

    # ---------------------------------------------------------------- vòng chính
    def run(self) -> None:
        mode = "DEMO" if self.cfg.base.demo_mode else "⚠️ TIỀN THẬT"
        names = ", ".join(short(s) for s in self.client.valid_watchlist)
        self.tg.send(
            f"🤖 <b>Bot hybrid đã bật</b> ({mode})\nMã: {names}\n"
            f"Rủi ro {self.cfg.risk_pct:.2%}/lệnh, khóa lỗ ngày {self.cfg.daily_loss_pct:.0%}.",
            keyboard=self.keyboard(),
        )
        self.sync_focus()
        self.monitor.start()
        next_cycle = 0.0
        while not self.tg.conflict:
            try:
                self.handle(self.tg.inbox.get(timeout=max(0.05, next_cycle - time.time())))
            except queue.Empty:
                pass
            if time.time() >= next_cycle:
                self.tick()
                self.check_brief()
                next_cycle = time.time() + self.cfg.cycle_seconds
        raise SystemExit("Một bản bot khác đang dùng cùng token Telegram. Dừng bản này để hai bot không cùng quản lý lệnh.")

    def tick(self) -> None:
        try:
            for event in self.client.cycle():
                self.emit(event)
        except Exception as exc:
            logger.exception("Lỗi vòng giám sát")
            self._failing_since = self._failing_since or time.time()
            if not self._failure_told and time.time() - self._failing_since > OUTAGE_ALERT_SECONDS:
                self._failure_told = True
                self.tg.send(
                    f"🚨 Bot mất kết nối Binance hơn {OUTAGE_ALERT_SECONDS} giây ({type(exc).__name__}). "
                    "SL/TP đã đặt vẫn nằm trên sàn, nhưng lệnh tay mới sẽ chưa được gắn SL."
                )
            return
        if self._failure_told:
            self.tg.send("✅ Đã kết nối lại Binance.")
        self._failing_since, self._failure_told = 0.0, False

    def emit(self, e: Event) -> None:
        logger.info(e.text.replace("\n", " | "))
        self.tg.send(e.text, buttons=self.position_buttons(e.symbol) if e.symbol else None, silent=e.silent)

    # ---------------------------------------------------------------- bản tin đầu phiên
    def check_brief(self) -> None:
        while not self._brief_done.empty():
            day, top = self._brief_done.get()
            if day:
                self.client.mark_brief_sent(day)
            today = self.today()
            if self.client.focus(today) is None:
                self.client.set_focus(today, top)
            self.show_watch()
        self.sync_focus()
        day = brief.due_day(datetime.now(timezone.utc), self.client.brief_day)
        if day and time.time() >= self._brief_retry_at and self.start_brief(day):
            self._brief_retry_at = time.time() + BRIEF_RETRY_SECONDS

    def start_brief(self, day: str = "") -> bool:
        """Tải nến ở luồng riêng để việc giữ SL không phải chờ. Luồng này không đụng tới trạng thái giao dịch."""
        if self._brief_thread and self._brief_thread.is_alive():
            return False
        symbols = {short(s): s for s in self.client.valid_watchlist}
        kinds = self.client.kinds()

        def work() -> None:
            try:
                parts, top = brief.build_brief(
                    kinds, lambda base, x: self.client.fmt(symbols[base], x), self.cfg.fee_rate, datetime.now(timezone.utc)
                )
            except Exception as exc:
                logger.exception("Không tạo được bản tin")
                if not day:
                    self.tg.send(f"Chưa tạo được bản tin ({type(exc).__name__}). Hãy thử lại sau ít phút.")
                return
            for part in parts:
                self.tg.send(part)
            self._brief_done.put((day, top))

        self._brief_thread = threading.Thread(target=work, daemon=True)
        self._brief_thread.start()
        return True

    def start_journal(self, days: int) -> None:
        """Nhật ký tải nến 1 phút nên chạy ở luồng riêng. Luồng này chỉ đọc file log và nến công khai."""
        if self._journal_thread and self._journal_thread.is_alive():
            self.tg.send("Nhật ký đang được tổng hợp, chờ chút.", silent=True)
            return
        self.tg.send(f"Đang chấm nhật ký {days} ngày, mất khoảng một phút...", silent=True)

        def work() -> None:
            try:
                parts = journal.build_report(self.cfg.base.state_file.parent, self.cfg, days, datetime.now(timezone.utc))
            except Exception as exc:
                logger.exception("Không tạo được nhật ký")
                self.tg.send(f"Chưa tạo được nhật ký ({type(exc).__name__}). Thử lại sau ít phút.")
                return
            for part in parts:
                self.tg.send(part)

        self._journal_thread = threading.Thread(target=work, daemon=True)
        self._journal_thread.start()

    # ---------------------------------------------------------------- mã được canh
    @staticmethod
    def today() -> str:
        return datetime.now(brief.VN).date().isoformat()

    def sync_focus(self) -> None:
        self.monitor.focus = tuple(self.client.focus(self.today()) or ())

    def watch_buttons(self) -> list:
        chosen = self.client.focus(self.today()) or []
        items = [(f"{'✅ ' if short(s) in chosen else ''}{short(s)}", f"watch:{short(s)}") for s in self.client.valid_watchlist]
        return [items[i : i + 4] for i in range(0, len(items), 4)]

    def show_watch(self) -> None:
        active = session_start(datetime.now(timezone.utc)) is not None
        when = "Đang canh tới 0h." if active else "Bot chỉ canh từ giờ bản tin tới 0h, các ngày Mỹ giao dịch."
        self.tg.send(
            f"🔔 <b>Mã được cảnh báo hôm nay</b> (bấm để bật/tắt, nên chọn 2-3 mã)\n{when}\n"
            "🔕 im lặng: Push. 🔊 có chuông: chạm High/Low, Liquidity Sweep, Balance.",
            buttons=self.watch_buttons(),
        )

    def toggle_watch(self, base: str, message_id: int) -> None:
        names = [short(s) for s in self.client.valid_watchlist]
        if base not in names:
            raise OrderError("Mã này không có trong danh sách.")
        chosen = set(self.client.focus(self.today()) or [])
        self.client.set_focus(self.today(), [n for n in names if n in chosen ^ {base}])
        self.sync_focus()
        self.tg.edit_buttons(message_id, self.watch_buttons())

    # ---------------------------------------------------------------- nhận lệnh
    def handle(self, msg: Incoming) -> None:
        try:
            if msg.is_button:
                self.on_button(msg)
            else:
                self.on_text(msg.text.strip())
        except OrderError as exc:
            self.tg.send(str(exc))
        except Exception as exc:
            logger.exception("Lỗi khi xử lý lệnh Telegram")
            detail = "Tài khoản chưa ký điều khoản TradFi-Perps trên web Binance." if "-4411" in str(exc) else html.escape(str(exc)[:300])
            self.tg.send(f"🚨 {type(exc).__name__}: {detail}\nBấm {STATUS} xem vị thế thật trên sàn trước khi thử lại.")

    def on_text(self, text: str) -> None:
        words = text.lstrip("/").lower().split()
        word = words[0] if words else ""
        if word in ("long", "short"):
            self.propose(risk.parse_order(text))
        elif text == STATUS or word == "status":
            self.show_status()
        elif text == PNL or word == "pnl":
            self.show_pnl()
        elif text == BRIEF or word == "brief":
            self.tg.send("Đang tổng hợp bản tin...", silent=True)
            self.start_brief()
        elif text == WATCH or word == "watch":
            self.show_watch()
        elif text == JOURNAL or word == "journal":
            days = int(words[1]) if len(words) > 1 and words[1].isdigit() else JOURNAL_DAYS
            self.start_journal(min(max(days, 1), JOURNAL_MAX_DAYS))
        elif text == PAUSE or word == "pause":
            self.client.set_paused(True)
            self.tg.send("⏸ Đã dừng nhận lệnh mở mới. Vị thế đang có và lệnh tay vẫn được giữ SL/TP.", keyboard=self.keyboard())
        elif text == RESUME or word == "resume":
            self.client.set_paused(False)
            self.tg.send("▶️ Đã nhận lệnh trở lại.", keyboard=self.keyboard())
        elif text == CLOSE_ALL or word == "closeall":
            self.ask("Đóng <b>TẤT CẢ</b> vị thế theo giá thị trường?", "closeall", None, CLOSE_ALL)
        else:
            self.tg.send(self.help_text(), keyboard=self.keyboard())

    def on_button(self, msg: Incoming) -> None:
        action, _, arg = msg.text.partition(":")
        if action in ("ok", "no"):
            self.tg.edit_buttons(msg.message_id, [])
            expires, job, data = self._pending.pop(arg, (0.0, "", None))
            if action == "no":
                self.tg.send("Đã hủy.", silent=True)
            elif time.time() > expires:
                self.tg.send("Xác nhận đã hết hạn. Hãy gửi lại lệnh.")
            else:
                self.execute(job, data)
        elif action == "trade":
            side, base, sl, *when = arg.split(":")
            born = float(when[0]) if when else msg.sent
            age = time.time() - born
            if born and age > STALE_ALERT_SECONDS:
                self.tg.edit_buttons(msg.message_id, [])
                self.tg.send(
                    f"Cảnh báo {html.escape(base)} này đã {int(age // 60)} phút, setup có thể đã chạy xong. "
                    f"Mở chart xem lại; vẫn muốn vào thì gõ <code>/{side} {html.escape(base)}</code>."
                )
                return
            self.propose(OrderRequest(side.upper(), base), float(sl) if sl else None)
        elif action == "watch":
            self.toggle_watch(arg, msg.message_id)
        elif action in ("close", "be"):
            symbol = next((s for s in self.client.positions() if short(s) == arg), None)
            if not symbol:
                raise OrderError(f"{html.escape(arg)} không còn vị thế.")
            if action == "close":
                self.ask(f"Đóng toàn bộ vị thế <b>{arg}</b>?", "close", symbol, f"Đóng {arg}")
            else:
                self.emit(self.client.move_to_breakeven(symbol))

    def ask(self, text: str, job: str, data, yes: str) -> None:
        now, key = time.time(), secrets.token_hex(6)
        self._pending = {k: v for k, v in self._pending.items() if v[0] > now}
        self._pending[key] = (now + self.cfg.confirm_seconds, job, data)
        self.tg.send(
            f"{text}\n<i>Hết hạn sau {self.cfg.confirm_seconds} giây.</i>",
            buttons=[[(yes, f"ok:{key}"), ("Hủy", f"no:{key}")]],
        )

    def execute(self, job: str, data) -> None:
        if job == "open":
            req, seen = data
            plan = self.client.make_plan(req)  # tính lại theo giá lúc bấm để rủi ro vẫn đúng mức đã chọn
            if abs(plan.entry - seen.entry) > MAX_DRIFT_R * abs(seen.entry - seen.sl):
                self.tg.send("Giá đã chạy xa so với lúc xem kế hoạch, hãy xem và xác nhận lại:")
                self.propose(req)
                return
            self.emit(self.client.open_plan(plan))
        elif job == "close":
            self.emit(self.client.close(data))
        elif job == "closeall":
            open_pos = self.client.positions()
            if not open_pos:
                self.tg.send("Không có vị thế nào.")
            for symbol in open_pos:
                try:
                    self.emit(self.client.close(symbol))
                except Exception as exc:  # một mã lỗi không được cản các mã còn lại
                    logger.exception(f"[{symbol}] Lỗi khi đóng hết")
                    self.tg.send(f"🚨 Chưa đóng được {short(symbol)} ({type(exc).__name__}). Kiểm tra trên Binance.")

    # ---------------------------------------------------------------- nội dung
    def fill_stop(self, req: OrderRequest, hint: float | None) -> tuple[OrderRequest, str]:
        """Điền SL cho lệnh chưa có: ưu tiên SL của cảnh báo (`hint`), không hợp thì sau đáy/đỉnh gần nhất."""
        symbol = next((s for s in self.client.valid_watchlist if short(s) == req.base), None)
        if symbol is None:
            return replace(req, sl=0.0), ""  # make_plan sẽ báo mã không có trong danh sách
        bars = fetch_bars(req.base)
        unit = compute_levels(self.client.kinds()[req.base], bars).atr_us
        price = self.client.price(symbol)
        if hint:
            dist = risk.side_sign(req.side) * (price - hint)
            if dist <= 0:
                raise OrderError(
                    f"Giá {self.client.fmt(symbol, price)} đã vượt mức SL {self.client.fmt(symbol, hint)} của cảnh báo này, "
                    f"setup không còn hiệu lực. Vẫn muốn vào thì gõ <code>/{req.side.lower()} {req.base}</code>."
                )
            if MIN_HINT_ATR * unit <= dist <= MAX_STOP_ATR * unit:
                return replace(req, sl=hint), "SL theo cảnh báo"
        sl = auto_stop(req.side, price, bars, unit)
        return replace(req, sl=sl), f"SL tự tính theo {'đáy' if req.side == 'LONG' else 'đỉnh'} 2 giờ gần nhất, cách {abs(price - sl) / unit:.1f} ATR"

    def propose(self, req: OrderRequest, hint: float | None = None) -> None:
        note = ""
        if req.sl is None and req.sl_pct is None:
            req, note = self.fill_stop(req, hint)
        p = self.client.make_plan(req)
        f = lambda x: self.client.fmt(p.symbol, x)  # noqa: E731
        lines = [
            f"<b>{p.side} {short(p.symbol)}</b> @ ~{f(p.entry)}",
            f"SL <b>{f(p.sl)}</b> ({abs(p.entry - p.sl) / p.entry:.2%})",
            f"Khối lượng {p.qty:g} ≈ {p.notional:,.0f} USDT, ký quỹ {p.margin:,.0f}",
            f"Chạm SL lỗ ≈ <b>{p.risk_usdt:,.2f} USDT ({p.risk_pct:.2%})</b>, gồm phí {p.fee_r:.2f}R",
        ]
        if note:
            lines.insert(2, f"<i>{note}</i>")
        q1, q2, rest = p.legs
        if q1:
            lines.append(f"TP1 {f(p.tp1)} ({q1:g}), khớp xong SL còn {self.cfg.tp1_stop_r:g}R, tới {self.cfg.breakeven_r:g}R thì hòa vốn")
        if q2 and not self.cfg.split_tp:
            lines.append(f"TP {f(p.tp2)} cho cả lệnh. Giá tới {self.cfg.tp1_r:g}R thì SL còn {self.cfg.tp1_stop_r:g}R, "
                         f"tới {self.cfg.breakeven_r:g}R thì hòa vốn")  # fmt: skip
        elif q2:
            lines.append(f"TP2 {f(p.tp2)} ({q2:g})")
        if rest:
            lines.append(f"Còn lại {rest:g}: SL đuổi theo {self.cfg.trail_bars} nến 15m")
        if self.cfg.split_tp and p.custom_tp2 and not (q1 and q2):
            lines.append("⚠️ Khối lượng quá nhỏ để chia ba phần như thường lệ.")
        if p.fee_r > FEE_WARNING_R:
            lines.append(f"⚠️ SL quá ngắn: riêng phí đã mất {p.fee_r:.2f}R mỗi lệnh.")
        if p.capped:
            lines.append("⚠️ Không đủ ký quỹ cho mức rủi ro đã chọn, khối lượng đã bị giảm.")
        self.ask("\n".join(lines), "open", (req, p), f"✅ {p.side} {short(p.symbol)}")

    def show_status(self) -> None:
        c = self.client
        w, positions = c.wallet(), c.positions()
        start = float(c.guard.get("start_equity") or w["equity"])
        lines = [
            f"<b>Tài sản {w['equity']:,.2f} USDT</b>, hôm nay {w['equity'] / start - 1:+.2%} (khóa ở -{self.cfg.daily_loss_pct:.0%})",
            f"Vị thế: {len(positions)}/{self.cfg.max_positions}",
        ]
        if c.locked:
            lines.append("⛔ Đang khóa lỗ ngày tới 7h sáng VN")
        if c.paused:
            lines.append("⏸ Đang dừng nhận lệnh mở mới")
        self.tg.send("\n".join(lines), keyboard=self.keyboard())
        for symbol, p in positions.items():
            st = c.tracked.get(symbol)
            r = f" ({p['pnl'] / st['risk_usdt']:+.2f}R)" if st else ""
            body = c.describe(st) if st else "Bot đang nhận vị thế này..."
            self.tg.send(f"<b>{p['side']} {short(symbol)}</b>: đang {p['pnl']:+,.2f} USDT{r}\n{body}", buttons=self.position_buttons(symbol))

    def show_pnl(self) -> None:
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        lines = ["<b>PnL đã chốt</b> (ngày tính từ 7h sáng VN)"]
        for name, days_back in (("Hôm nay", 0), ("7 ngày", 6), ("30 ngày", 29)):
            x = self.client.income(midnight - days_back * 86400)
            lines.append(
                f"{name}: <b>{sum(x.values()):+,.2f}</b> (lệnh {x['REALIZED_PNL']:+,.2f}, "
                f"phí {x['COMMISSION']:+,.2f}, funding {x['FUNDING_FEE']:+,.2f})"
            )
        lines.append(f"Đang treo: {sum(p['pnl'] for p in self.client.positions().values()):+,.2f}")
        self.tg.send("\n".join(lines), keyboard=self.keyboard())

    def keyboard(self) -> list:
        return [[STATUS, PNL], [RESUME if self.client.paused else PAUSE, CLOSE_ALL], [BRIEF, WATCH], [JOURNAL, HELP]]

    @staticmethod
    def position_buttons(symbol: str) -> list:
        return [[("🛡 SL hòa vốn", f"be:{short(symbol)}"), ("✖️ Đóng", f"close:{short(symbol)}")]]

    def help_text(self) -> str:
        return (
            f"{risk.USAGE}\n\nBot tính khối lượng theo rủi ro {self.cfg.risk_pct:.2%} vốn rồi hiện kế hoạch. "
            "Bạn bấm xác nhận thì lệnh mới được đặt, kèm SL và TP.\n"
            "Cảnh báo có nút LONG/SHORT: bấm là hiện luôn kế hoạch, không cần gõ.\n"
            "Lệnh bạn vào thẳng trên Binance cũng được gắn SL/TP sau vài giây.\n"
            "Bản tin đầu phiên tự gửi lúc 20h30 các ngày trong tuần (20h00 khi Mỹ vào giờ mùa hè).\n"
            f"{JOURNAL} (hoặc <code>/journal 30</code>): chấm điểm các lệnh đã đóng và so với việc vào mọi cảnh báo theo luật."
        )
