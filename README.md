# Multi-Asset Swing Trading Bot v3 (Quant & Patrick Nill PBD Edition)

Phiên bản **v3** độc lập hoàn toàn với bản **v2**, giữ trọn triết lý **cô lập 100% vốn trong ví USD-M Futures** và bổ sung 4 mảnh ghép định lượng giúp hoạt động ổn định, bảo toàn vốn dài hạn:

## 4 Cải tiến cốt lõi trên Version 3 (Kiến trúc Swing `1H + 4H`)

1. **Dịch chuyển lên Khung Swing `1H + 4H`, Cơ chế `2+1 Slot` & Đi vốn đều tay `0.70%` kiểu Patrick Nill**
   - **Khung `1H` vào lệnh + `4H` lọc chu kỳ vĩ mô**: Loại bỏ râu nến quét thanh khoản của khung `15m`, cắt giảm **>60% tổng phí giao dịch Taker** nộp cho sàn và không mở `LONG` ngược chu kỳ giảm lớn của `4H EMA200`.
   - **Xóa bỏ thiên vị `BTC/ETH`**: Chấm điểm ưu tiên công bằng theo độ mượt cấu trúc thực tế (`XAU` 9.5đ, `TradFi` 9.0đ, `SOL` 7.5đ, `BTC/ETH` 7.0đ).
   - **Cơ chế `2+1 Slot` & Đi vốn đều tay `0.70%` ví/lệnh**: Mặc định tối đa 2 vị thế; chỉ mở Slot thứ 3 khi `Regime = TRENDING` & `Score >= 84`. Tự co nhỏ thêm theo **EWMA/GARCH ($\lambda = 0.94$)** khi biến động tăng.

2. **Bộ lọc Chế độ Thị trường & Đồng thuận Chu kỳ Vĩ mô 4H (`4H EMA200 + DI + ADX/CHOP`)**
   - Bắt buộc đồng thuận xu hướng lớn `4H` (`Close > EMA200`, `+DI > -DI`, `EMA50` hướng lên cho `LONG` và ngược lại cho `SHORT`).
   - Kết hợp `ADX(14)` và `Choppiness Index CHOP(14)` trên cả `4H` và `1H` để đứng ngoài `100%` khi thị trường đi ngang (`SIDEWAYS`) và cấm tín hiệu `EMA Crossover` trong vùng chuyển pha (`TRANSITION`).

3. **Weekly Rolling Volume Profile (`168 nến 1H = 7 ngày: POC, VAH, VAL`) & Luật PBD của Patrick Nill**
   - Tự động dựng biểu đồ phân bổ khối lượng đúng 1 tuần (168 giờ) để tìm `POC`, `VAH` và `VAL` (70% Value Area).
   - **Chống mua/bán đuổi cú giật đầu (`Anti-Impulse`)** và chặn vào lệnh sát dưới trần kháng cự `VAH` / sát trên sàn hỗ trợ `VAL` (`< 0.85R`).
   - Chốt lời `45%` ở `TP1 (>= 2.0%)`, dời SL về Hòa Vốn `+0.15%` và gồng `55%` còn lại tới `TP2 (>= 4.2%)`.

4. **Cơ chế "Nghỉ lấy nhịp" khung Swing `1H/4H`**
   - Khi ghi nhận **2 lệnh cắt lỗ liên tiếp trong vòng 24h**, bot tạm nghỉ mở lệnh mới **480 phút (8 giờ)** và giữ nguyên `100%` khối lượng đều tay khi quay lại.
   - Đồng thời khóa riêng mã vừa dính SL trong **720 phút (12 giờ)** để chờ cấu trúc nến giờ ổn định lại.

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
