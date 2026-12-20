# Multi-Asset Trading Bot v4

Bot giao dịch Binance USD-M Futures, chia theo module chiến lược. Chỉ dùng ví USD-M Futures.

## Chiến lược đang chạy

| Nhóm | Chiến lược | Trạng thái |
|---|---|---|
| BTC, ETH | `CryptoTrend` 4H | Đang bật |
| SPY, QQQ, NVDA, MU | `DipBuy` khung ngày | Đang thử trên demo |
| Vàng và cổ phiếu khác | chưa có chiến lược đủ tốt | Tạm ngừng mở lệnh mới |
| `Swing` 1H (luật v3) | giữ lại trong code | Tắt, bật bằng `SWING_SYMBOLS` |

**CryptoTrend** (`strategies/crypto_trend.py`), đánh cả LONG và SHORT:
- Vào: nến 4H đóng ngoài biên 20 nến trước, khối lượng > trung bình 20 nến, ADX(14) > 20.
- SL ban đầu 2 x ATR(14). Không có TP: SL bám theo đáy/đỉnh 10 nến, chỉ dời theo chiều có lợi.

**DipBuy** (`strategies/dip_buy.py`), chỉ LONG, tắt bằng cách để trống `DIP_BUY_SYMBOLS`:
- Vào: phiên trước có IBS < 0.25, RSI(5) < 25, đóng cửa trên SMA(200). Mua lúc 10:00-10:30 New York phiên kế tiếp.
- SL cố định 2 x ATR(14) ngày; SL xa hơn 10% giá thì bỏ qua. Không TP.
- Ra (đầu phiên kế tiếp): đóng cửa trên đỉnh phiên trước, IBS > 0.8, hoặc đã giữ 7 phiên.
- Nến ngày gộp từ nến 30 phút Binance Futures, chỉ tính giờ mở cửa Mỹ (`daily_bars.py`). Binance lỗi thì không mở lệnh mới, SL vẫn nằm trên sàn.
- Hợp đồng mới niêm yết từ 03-04/2026 nên các phiên trước đó đọc từ file cố định `daily_seed.csv`. Thêm mã mới: chạy lại `make_daily_seed.py` với đủ danh sách mã. Cổ phiếu chia tách: bot tự ngừng vào lệnh mã đó, phải xử lý lại dữ liệu bằng tay.

**Quản lý rủi ro chung**
- 0.7% ví mỗi lệnh, tối đa 4 vị thế (2 dành cho CryptoTrend, 2 cho DipBuy).
- Cầu dao ngày (`risk_guard.py`): tài sản giảm 3% so với đầu ngày UTC (7h sáng VN) thì ngừng mở lệnh mới tới hết ngày. Vị thế đang mở vẫn giữ SL.
- Nghỉ sau 2 lệnh thua chỉ áp dụng cho Swing.
- Mỗi mã chỉ thuộc một chiến lược, vì sàn chỉ có một vị thế cho mỗi mã.

## Kết quả kiểm chứng CryptoTrend (12/2026)

BTC + ETH, vốn giả định 10,000 USDT, đã trừ phí, trượt giá và funding thật:

| Giai đoạn | Số lệnh | Lợi nhuận | Profit Factor | Sụt vốn lớn nhất | t-stat |
|---|---|---|---|---|---|
| 02/2020 - 12/2026 | 716 | +81% | 1.24 | 17.3% | 1.93 |
| 03/2020 - 12/2023 | 395 | +40% | 1.25 | 15.9% | 1.42 |
| 01/2024 - 12/2026 | 315 | +29% | 1.23 | 17.3% | 1.30 |

Chỉ khoảng 1/3 số lệnh thắng, từng có 22 lệnh thua liên tiếp. Lợi thế **chưa được chứng minh** (cần t-stat >= 2): chỉ nên chạy demo.

Đã thử và loại: ORB vàng/cổ phiếu, RSI(2) H1, PBD 15m, Swing 1H (PF 0.94 - 0.97 trên dữ liệu chưa từng dùng).

## Cấu trúc code

- `strategies/`: phân công mã (`__init__.py`) và luật CryptoTrend. Module chiến lược chỉ trả về tín hiệu, không gửi lệnh.
- `strategy.py`: luật Swing 1H cũ.
- `risk_guard.py`: cầu dao lỗ ngày.
- `exchange_client.py`: nơi DUY NHẤT gửi lệnh; tự đối chiếu, đặt bù SL/TP và dời SL bám.
- `market_calendar.py`, `earnings_calendar.py`: bộ lọc phiên và báo cáo.
- `tests/`: chạy `pip install -r requirements-dev.txt` rồi `pytest` trước mỗi lần đổi code.

## Lệnh sử dụng nhanh

```powershell
# Xem bảng điều khiển danh mục (phân công, tín hiệu, vị thế)
.\.venv\Scripts\python.exe bot.py --status

# Chạy vòng lặp tự động
.\.venv\Scripts\python.exe bot.py

# Reset thủ công trạng thái Nghỉ lấy nhịp (nếu cần khi test)
.\.venv\Scripts\python.exe bot.py --reset-streak

# Tra cứu nhanh danh sách mã Hàng hóa / Cổ phiếu TradFi / Crypto đang có trên Binance Futures
.\.venv\Scripts\python.exe bot.py --discover
.\.venv\Scripts\python.exe bot.py --discover tradfi

# Backtest CryptoTrend + 10,000 kịch bản Monte Carlo
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 2500 --capital 10000
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 1400 --end 2023-12-31 --capital 10000

# Backtest luật Swing 1H cũ / PBD (chỉ nghiên cứu)
.\.venv\Scripts\python.exe backtest_montecarlo.py --strategy swing --v3-only --days 1095
.\.venv\Scripts\python.exe backtest_montecarlo.py --strategy pbd --days 365
```

## Chạy trên VPS

```bash
bash deploy_oracle_vps.sh <nhánh>                 # cài hoặc cập nhật, không tự bật bot
sudo systemctl enable --now multi-asset-bot-v4    # bật
sudo systemctl stop multi-asset-bot-v4            # dừng
tail -f ~/multi-asset-swing-bot-v4/bot.log        # xem log
```

Không chạy v3 và v4 cùng lúc trên một tài khoản. `handover_watcher.py` là công cụ cũ chuyển v2 sang v3.
