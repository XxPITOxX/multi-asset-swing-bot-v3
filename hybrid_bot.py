"""
Bot hybrid: bạn quyết định vào lệnh, bot lo khối lượng, SL/TP, khóa lỗ ngày và báo qua Telegram.

  python hybrid_bot.py                 chạy bot
  python hybrid_bot.py --telegram-id   lấy Telegram ID để điền vào .env
  python hybrid_bot.py --check         kiểm tra cấu hình và kết nối, không đặt lệnh

KHÔNG chạy cùng lúc với bot.py (v4) trên một tài khoản.
"""
import argparse
import logging
from logging.handlers import RotatingFileHandler

from config import BASE_DIR
from hybrid.app import App
from hybrid.client import HybridClient
from hybrid.config import HybridConfig
from hybrid.telegram import Telegram, print_sender_ids


def setup_logging() -> None:
    log_file = RotatingFileHandler(BASE_DIR / "hybrid.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s | %(levelname)s | %(message)s", handlers=[log_file, logging.StreamHandler()]
    )
    logging.getLogger("hybrid").setLevel(logging.INFO)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--telegram-id", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    setup_logging()
    cfg = HybridConfig.from_env()

    if args.check:
        client = HybridClient(cfg)
        wallet, count = client.wallet(), len(client.positions())
        print(f"Binance OK ({'DEMO' if cfg.base.demo_mode else 'TIỀN THẬT'}): tài sản {wallet['equity']:,.2f} USDT, {count} vị thế.")
        print("Telegram:", "đã điền token và ID" if cfg.telegram_token and cfg.telegram_user_id else "CHƯA cấu hình")
        return
    if not cfg.telegram_token:
        raise SystemExit("Thiếu TELEGRAM_BOT_TOKEN trong .env (tạo bot bằng @BotFather trên Telegram).")
    if args.telegram_id:
        print_sender_ids(cfg.telegram_token)
        return
    if not cfg.telegram_user_id:
        raise SystemExit("Thiếu TELEGRAM_USER_ID trong .env. Chạy: python hybrid_bot.py --telegram-id")

    client = HybridClient(cfg)
    if client.initialize()["hedged_mode"]:
        raise SystemExit("Tài khoản đang ở Hedge Mode. Bot hybrid chỉ hỗ trợ One-way Mode, hãy đổi trong Binance Futures.")
    tg = Telegram(cfg.telegram_token, cfg.telegram_user_id)
    tg.start()
    App(cfg, client, tg).run()


if __name__ == "__main__":
    main()
