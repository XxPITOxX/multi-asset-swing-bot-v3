"""
Cầu dao lỗ trong ngày, dùng chung cho mọi chiến lược.

So tài sản hiện tại (gồm lãi/lỗ chưa chốt) với đầu ngày UTC (7h sáng Việt Nam). Chạm trần lỗ thì ngừng MỞ lệnh mới
tới ngày UTC kế tiếp, kể cả khi bot khởi động lại. Vị thế đang mở vẫn giữ SL như thường.
Rút tiền giữa ngày cũng làm tài sản giảm nên có thể kích hoạt cầu dao (sai về phía an toàn).
"""
from datetime import datetime, timezone


def update_daily_guard(guard: dict, equity: float, now_ts: float, max_loss_pct: float) -> dict:
    """Trả về trạng thái mới. `max_loss_pct` <= 0 nghĩa là tắt."""
    day = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    if guard.get("day") != day:
        guard = {"day": day, "start_equity": float(equity), "tripped": False}
    start = float(guard["start_equity"])
    if max_loss_pct > 0 and start > 0 and equity <= start * (1.0 - max_loss_pct):
        guard = {**guard, "tripped": True}
    return guard


def is_blocked(guard: dict, max_loss_pct: float) -> bool:
    return max_loss_pct > 0 and bool(guard.get("tripped"))
