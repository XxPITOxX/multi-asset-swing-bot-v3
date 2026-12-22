"""
Giao tiếp Telegram. Nhận và gửi chạy ở hai luồng riêng để mạng Telegram chậm không làm chậm việc giữ SL.
Chỉ nhận lệnh từ đúng một người dùng, trong chat riêng. Không bao giờ ghi token ra log.
"""
import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger("hybrid")
LATE_SECONDS = 60  # tin gửi trễ hơn mức này thì ghi kèm giờ gốc
MAX_AGE_SECONDS = 60  # tin gõ lúc bot đang tắt hoặc mất mạng thì bỏ, không thực hiện muộn


@dataclass(frozen=True)
class Incoming:
    text: str
    is_button: bool = False
    message_id: int = 0
    sent: float = 0.0  # giờ tin có nút được gửi (giây), để biết cảnh báo đã cũ chưa


class Telegram:
    def __init__(self, token: str, user_id: int):
        self._url, self.user_id = f"https://api.telegram.org/bot{token}", user_id
        self.inbox: queue.Queue = queue.Queue()
        self._outbox: queue.Queue = queue.Queue(maxsize=500)
        self.conflict = False  # có bản bot khác đang dùng cùng token

    def call(self, method: str, params: dict, timeout: float = 10) -> dict:
        try:
            return requests.post(f"{self._url}/{method}", json=params, timeout=timeout).json()
        except (requests.RequestException, ValueError) as exc:
            # `from None`: thông báo gốc của requests chứa URL có token
            raise ConnectionError(f"Telegram {method}: {type(exc).__name__}") from None

    def get_updates(self, offset: int, wait: int = 25) -> dict:
        params = {"offset": offset, "timeout": wait, "allowed_updates": ["message", "callback_query"]}
        return self.call("getUpdates", params, timeout=wait + 10)

    def start(self) -> None:
        if not self.call("getMe", {}).get("ok"):
            raise SystemExit("Telegram từ chối token. Kiểm tra TELEGRAM_BOT_TOKEN.")
        threading.Thread(target=self._receive_loop, daemon=True).start()
        threading.Thread(target=self._send_loop, daemon=True).start()

    # ---------------------------------------------------------------- gửi
    def send(self, text: str, buttons: Optional[list] = None, keyboard: Optional[list] = None, silent: bool = False,
             ttl: float = float("inf")) -> None:  # fmt: skip
        """`ttl`: mất mạng quá số giây này thì bỏ tin. Mặc định gửi lại cho tới khi được."""
        msg = {"chat_id": self.user_id, "text": text[:4000], "parse_mode": "HTML", "disable_notification": silent}
        if buttons:
            msg["reply_markup"] = self._inline(buttons)
        elif keyboard:
            rows = [[{"text": label} for label in row] for row in keyboard]
            msg["reply_markup"] = {"keyboard": rows, "resize_keyboard": True, "is_persistent": True}
        self._put("sendMessage", msg, ttl)

    def edit_buttons(self, message_id: int, buttons: list) -> None:
        params = {"chat_id": self.user_id, "message_id": message_id, "reply_markup": self._inline(buttons)}
        self._put("editMessageReplyMarkup", params, 60)

    @staticmethod
    def _inline(buttons: list) -> dict:
        return {"inline_keyboard": [[{"text": label, "callback_data": data} for label, data in row] for row in buttons]}

    def _put(self, method: str, params: dict, ttl: float) -> None:
        try:
            self._outbox.put_nowait((method, params, time.time(), ttl))
        except queue.Full:
            logger.error("Hàng đợi Telegram đầy, bỏ một tin.")

    def _send_loop(self) -> None:
        while True:
            self._deliver(*self._outbox.get())

    def _deliver(self, method: str, params: dict, created: float, ttl: float) -> None:
        wait = 1.0
        while time.time() - created <= ttl:
            if "text" in params and time.time() - created > LATE_SECONDS:
                at = datetime.fromtimestamp(created, timezone(timedelta(hours=7)))
                body = {**params, "text": f"{params['text']}\n<i>(tin gửi trễ, lúc {at:%H:%M})</i>"}
            else:
                body = params
            try:
                data = self.call(method, body)
            except ConnectionError as exc:
                logger.warning(str(exc))
                data = {"error_code": 503}
            code = int(data.get("error_code") or 0)
            if code == 429:
                time.sleep(float((data.get("parameters") or {}).get("retry_after", 3)))
            elif code >= 500:
                time.sleep(wait)
                wait = min(wait * 2, 30.0)
            else:
                if not data.get("ok"):
                    logger.warning(f"Telegram {method} bị từ chối: {data.get('description')}")
                return
        logger.warning(f"Telegram {method}: quá hạn nên bỏ tin.")

    # ---------------------------------------------------------------- nhận
    def _receive_loop(self) -> None:
        offset = 0
        while True:
            try:
                data = self.get_updates(offset)
            except ConnectionError as exc:
                logger.warning(str(exc))
                time.sleep(3)
                continue
            if not data.get("ok"):
                self.conflict = self.conflict or data.get("error_code") == 409
                logger.warning(f"Telegram getUpdates bị từ chối: {data.get('description')}")
                time.sleep(3)
                continue
            for update in data["result"]:
                offset = update["update_id"] + 1
                msg = self.parse(update, time.time())
                if msg:
                    self.inbox.put(msg)

    def parse(self, update: dict, now: float) -> Optional[Incoming]:
        button = update.get("callback_query")
        message = (button or {}).get("message") or update.get("message") or {}
        sender = ((button or message).get("from") or {}).get("id")
        if not self.user_id or sender != self.user_id or (message.get("chat") or {}).get("type") != "private":
            logger.warning(f"Bỏ qua tin không phải từ chủ bot (Telegram ID {sender}).")
            return None
        if button:
            self._put("answerCallbackQuery", {"callback_query_id": button["id"]}, 30)
            return Incoming(str(button.get("data") or ""), True, int(message.get("message_id") or 0), float(message.get("date") or 0))
        if now - float(message.get("date") or 0) > MAX_AGE_SECONDS:
            logger.info("Bỏ qua tin Telegram cũ.")
            return None
        return Incoming(str(message.get("text") or ""))


def print_sender_ids(token: str, seconds: int = 120) -> None:
    """Hỗ trợ cài đặt: in Telegram ID của người nhắn cho bot để điền vào TELEGRAM_USER_ID."""
    tg, end = Telegram(token, 0), time.time() + seconds
    print(f"Mở bot của bạn trên Telegram và nhắn một tin bất kỳ trong {seconds} giây...")
    while time.time() < end:
        data = tg.get_updates(0, wait=10)
        if not data.get("ok"):
            print("Telegram từ chối:", data.get("description"))
            return
        for update in data["result"]:
            who = (update.get("message") or {}).get("from")
            if who:
                print(f"TELEGRAM_USER_ID={who['id']}   ({who.get('first_name', '')})")
                return
    print("Không nhận được tin nào.")
