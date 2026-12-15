"""
Bộ canh bàn giao v2 -> v3 trên VPS (chỉ ĐỌC trạng thái ví, không đặt/hủy lệnh nào).

Quy trình:
  1. Mỗi 60 giây kiểm tra số vị thế đang mở trên tài khoản Futures.
  2. Khi số vị thế = 0 (xác nhận 3 lần liên tiếp để tránh đọc nhầm) -> dừng service v2, bật service v3.
  3. Nếu có bất kỳ vị thế nào còn mở -> giữ nguyên v2 (v2 vẫn tự dời SL hòa vốn / dọn lệnh chờ).

An toàn: script KHÔNG gọi initialize(), KHÔNG set leverage/margin, KHÔNG đóng lệnh.
"""
import subprocess
import sys
import time

from config import MultiBotV3Config
from exchange_client import MultiAssetFuturesClientV3

V2_SERVICE = "multi-asset-bot"
V3_SERVICE = "multi-asset-bot-v3"
POLL_SECONDS = 60
CONFIRMATIONS_REQUIRED = 3


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}", flush=True)


def main() -> None:
    cfg = MultiBotV3Config.from_env()
    client = MultiAssetFuturesClientV3(cfg)
    zero_streak = 0
    log(f"Bộ canh bàn giao khởi động (demo_mode={cfg.demo_mode}). Đang chờ v2 đóng hết lệnh...")

    while True:
        try:
            active = client.get_all_open_positions()
        except Exception as exc:
            log(f"Không đọc được vị thế ({exc}) -> thử lại sau {POLL_SECONDS}s (không chuyển bot).")
            zero_streak = 0
            time.sleep(POLL_SECONDS)
            continue

        if active:
            zero_streak = 0
            desc = ", ".join(f"{s.split('/')[0]}({p['side']} {p['unrealized_pnl']:+.2f}$)" for s, p in active.items())
            log(f"Còn {len(active)} vị thế đang mở: {desc} -> giữ nguyên v2.")
        else:
            zero_streak += 1
            log(f"Không còn vị thế nào ({zero_streak}/{CONFIRMATIONS_REQUIRED} lần xác nhận).")
            if zero_streak >= CONFIRMATIONS_REQUIRED:
                log("Đã xác nhận toàn bộ lệnh đóng -> dừng v2 và bật v3.")
                subprocess.run(["sudo", "systemctl", "stop", V2_SERVICE], check=False)
                subprocess.run(["sudo", "systemctl", "disable", V2_SERVICE], check=False)
                subprocess.run(["sudo", "systemctl", "enable", V3_SERVICE], check=False)
                subprocess.run(["sudo", "systemctl", "start", V3_SERVICE], check=False)
                subprocess.run(["sudo", "systemctl", "disable", "v3-handover"], check=False)
                log("HOÀN TẤT: v3 đang chạy. Bộ canh tự thoát.")
                sys.exit(0)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
