# Multi-Asset Swing Trading Bot v3 (Quant & Patrick Nill PBD Edition)

Phiên bản **v3** độc lập hoàn toàn với bản **v2**, giữ trọn triết lý **cô lập 100% vốn trong ví USD-M Futures** và bổ sung 4 mảnh ghép định lượng giúp hoạt động ổn định, bảo toàn vốn dài hạn:

## 4 Cải tiến cốt lõi trên Version 3

1. **Định cỡ lệnh 1% Risk + Co giãn Biến động EWMA/GARCH (`Volatility-Scaled Risk Sizing`)**
   - Khối lượng lệnh được tính ngược từ khoảng cách SL (cộng `0.12%` đệm phí 2 chiều) sao cho nếu chạm SL, tài khoản chỉ mất tối đa **`RISK_PER_TRADE_PCT = 1.0%`** tổng ngân sách ví Futures (thay vì cố định `26.67%` margin/slot như v2).
   - Ước lượng biến động có điều kiện **EWMA ($\lambda = 0.94$)** kết hợp `ATR Spike`: khi biến động vượt `1.25x` mức nền, khối lượng lệnh tự động thu nhỏ mượt mà về tối thiểu `35%` trước khi Chốt 5 ngắt mạch ở `2.2x`.

2. **Bộ lọc Chế độ Thị trường (`3-State Market Regime Filter`)**
   - Kết hợp `ADX(14)` và `Choppiness Index CHOP(14)` trên khung `1H` để phân loại:
     - `TRENDING`: Xu hướng rõ (`ADX >= 20`, `CHOP <= 58.5`) -> Cho phép giao dịch bình thường.
     - `TRANSITION`: Chuyển pha / Sóng nhẹ -> **Cấm hoàn toàn tín hiệu `EMA Crossover`**, chỉ cho phép `Pullback` chuẩn cấu trúc.
     - `SIDEWAYS`: Đi ngang nhiễu (`CHOP > 60.5` hoặc `ADX < 17.5` & EMA phẳng) -> **Đứng ngoài 100%** để chống bị "tát hai đầu" (whipsaw).
     - `HIGH_VOL_SHOCK`: Chốt 5 ngắt mạch bảo vệ vốn khi bão tin tức.

3. **Rolling Volume Profile (`POC, VAH, VAL`) & Luật PBD của Patrick Nill**
   - Tự động dựng biểu đồ phân bổ khối lượng 480 nến `15m` (~5 ngày giao dịch = 1 tuần cấu trúc) để tìm `POC`, `VAH` và `VAL` (70% Value Area).
   - **Chống mua/bán đuổi cú giật đầu (`Anti-Impulse`)**: Chặn vào lệnh nếu giá vừa giật quá xa `EMA20` (`> 1.65 ATR`) hoặc chạy thốc 3 nến (`> 2.60 ATR`), buộc chờ nhịp tích lũy P/B.
   - **Kiểm tra dư địa kháng cự/hỗ trợ (`Room-to-Boundary`)**: Chặn `LONG` ngay sát dưới trần `VAH` hoặc `SHORT` ngay sát trên sàn `VAL` nếu khoảng trống lợi nhuận chưa đạt tối thiểu `0.85R`.

4. **Cơ chế "Nghỉ lấy nhịp" (`Loss-Streak Cooldown & Recovery Sizing`)**
   - Khi ghi nhận **2 lệnh cắt lỗ liên tiếp trong vòng 24h**, bot tự động tạm nghỉ mở lệnh mới **180 phút (3 giờ)** (vẫn tiếp tục canh dời SL Hòa Vốn cho các vị thế đang mở).
   - Khi hết giờ nghỉ, bot vào chế độ **Phục hồi thận trọng** (giảm khối lượng lệnh về **`55%`**) cho đến khi có **1 lệnh thắng** xác nhận nhịp thị trường đã khớp trở lại mới nâng về `100%`.

## Lệnh sử dụng nhanh

```powershell
# Xem bảng điều khiển danh mục v3 (Regime, Volume Profile POC/VAH/VAL, VolScale, Nghỉ lấy nhịp)
.\.venv\Scripts\python.exe bot.py --status

# Chạy vòng lặp tự động
.\.venv\Scripts\python.exe bot.py

# Reset thủ công trạng thái Nghỉ lấy nhịp (nếu cần khi test)
.\.venv\Scripts\python.exe bot.py --reset-streak

# Chạy Backtest 90 ngày trên dữ liệu Binance Mainnet + 10,000 kịch bản Monte Carlo (so sánh v2 vs v3)
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 90 --capital 500

# Thử nghiệm với mức vốn và mức % rủi ro mỗi lệnh khác nhau (đọc từ cache chỉ mất ~7 giây)
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 90 --capital 200 --risk-pct 0.008
```
