# Multi-Asset Swing Trading Bot v3 (Quant & Patrick Nill PBD Edition)

Phiên bản **v3** độc lập hoàn toàn với bản **v2**, giữ trọn triết lý **cô lập 100% vốn trong ví USD-M Futures** và bổ sung 4 mảnh ghép định lượng giúp hoạt động ổn định, bảo toàn vốn dài hạn:

## 4 Cải tiến cốt lõi trên Version 3

1. **Cơ chế `2+1 Slot` thông minh & Đi vốn đều tay kiểu Patrick Nill (`0.80% Risk + EWMA Vol-Scaling`)**
   - **Cơ chế `2+1 Slot`**: Mặc định chỉ giữ tối đa **2 vị thế mở cùng lúc** (`BASE_CONCURRENT_POSITIONS = 2`) để giảm nhiệt độ rủi ro danh mục. **Slot thứ 3** chỉ được mở khóa khi và chỉ khi thị trường đạt pha **`TRENDING`** rõ nét và chất lượng tín hiệu đạt **`Score >= 84/100`**.
   - **Đi vốn đều tay `0.80%` ví/lệnh**: Khối lượng lệnh được tính ngược từ khoảng cách SL (cộng `0.12%` đệm phí 2 chiều) sao cho nếu chạm SL chỉ mất tối đa **`RISK_PER_TRADE_PCT = 0.80%`** ngân sách ví Futures, kết hợp tự thu nhỏ mượt mà theo biến động **EWMA/GARCH ($\lambda = 0.94$)**.

2. **Bộ lọc Chế độ Thị trường & Đồng thuận Vĩ mô 1H (`EMA200 + DI + ADX/CHOP`)**
   - Bắt buộc đồng thuận xu hướng lớn `1H` (`Close > EMA200`, `+DI > -DI`, `EMA50` dốc lên cho lệnh `LONG` và ngược lại cho `SHORT`).
   - Kết hợp `ADX(14)` và `Choppiness Index CHOP(14)` trên cả `1H` và `15m` để đứng ngoài `100%` khi thị trường đi ngang (`SIDEWAYS`) và cấm tín hiệu `EMA Crossover` trong vùng chuyển pha (`TRANSITION`).

3. **Rolling Volume Profile (`POC, VAH, VAL`) & Luật PBD của Patrick Nill**
   - Tự động dựng biểu đồ phân bổ khối lượng 480 nến `15m` (~5 ngày giao dịch = 1 tuần cấu trúc) để tìm `POC`, `VAH` và `VAL` (70% Value Area).
   - **Chống mua/bán đuổi cú giật đầu (`Anti-Impulse`)** và chặn vào lệnh sát dưới trần kháng cự `VAH` / sát trên sàn hỗ trợ `VAL` (`< 0.85R`).

4. **Cơ chế "Nghỉ lấy nhịp" chuẩn Patrick Nill (`Time Cooldown` + Khóa chống phục thù 4h sau SL)**
   - Khi ghi nhận **2 lệnh cắt lỗ liên tiếp trong vòng 24h**, bot tự động tạm nghỉ mở lệnh mới **180 phút (3 giờ)**; khi quay lại vẫn **đánh đều tay 100% mức risk chuẩn** để lệnh thắng gỡ lại sòng phẳng.
   - Đồng thời khóa riêng mã vừa dính SL trong **240 phút (4 giờ)** để không vào lại ngay vùng nhiễu vừa quét cắt lỗ.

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
