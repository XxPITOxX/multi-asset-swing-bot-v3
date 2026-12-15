# Multi-Asset Swing Trading Bot v3 (Quant & Patrick Nill PBD Edition)

Phiên bản **v3** độc lập hoàn toàn với bản **v2**, giữ trọn triết lý **cô lập 100% vốn trong ví USD-M Futures** và bổ sung 4 mảnh ghép định lượng giúp hoạt động ổn định, bảo toàn vốn dài hạn:

## 4 Cải tiến cốt lõi trên Version 3 (Kiến trúc Swing `1H + 4H`)

1. **Dịch chuyển lên Khung Swing `1H + 4H`, Cơ chế `2+1 Slot` & Đi vốn đều tay `0.70%` kiểu Patrick Nill**
   - **Khung `1H` vào lệnh + `4H` lọc chu kỳ vĩ mô**: Loại bỏ râu nến quét thanh khoản của khung `15m`, cắt giảm **>60% tổng phí giao dịch Taker** nộp cho sàn và không mở `LONG` ngược chu kỳ giảm lớn của `4H EMA200`.
   - **Xóa bỏ thiên vị tĩnh theo tên mã (`Kaufman KER` Động)**: Thay vì gán điểm cứng theo quá khứ, bot đo trực tiếp **Độ mượt đường đi giá động (`Kaufman Efficiency Ratio + Candle Cleanliness`)** theo thời gian thực (`2.0 – 10.0đ`). Tài sản nào đang đi sóng mượt, ít râu quét SL sẽ tự động được ưu tiên; tài sản nào đang co giật nhiễu sẽ tự động hạ điểm.
   - **Quản lý rổ tài sản tại 1 file duy nhất (`watchlist.txt`)**: Muốn thêm/bớt mã chỉ cần gõ mã ngắn gọn (`BTC`, `XAU`, `NVDA`, `AAPL`...) hoặc thêm dấu `#` để tắt tạm thời trong `watchlist.txt`, không cần chạm vào bất kỳ file code nào.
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

# Tra cứu nhanh danh sách mã Hàng hóa / Cổ phiếu TradFi / Crypto đang có trên Binance Futures
.\.venv\Scripts\python.exe bot.py --discover
.\.venv\Scripts\python.exe bot.py --discover tradfi

# Chạy Backtest 300 ngày, 2 năm (730 ngày) hoặc 3 năm (1095 ngày) + 10,000 kịch bản Monte Carlo
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 300 --capital 500
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 730 --capital 500
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 1095 --capital 500
```
