# Multi-Asset Trading Bot v4

Bot giao dịch Binance USD-M Futures, chia theo module chiến lược. Chỉ dùng ví USD-M Futures.

## Chiến lược đang chạy

| Nhóm | Chiến lược | Trạng thái |
|---|---|---|
| BTC, ETH | `CryptoTrend` 4H | Đang bật |
| SPY, QQQ, NVDA, MU | `DipBuy` khung ngày | Đang thử trên demo |
| Vàng và cổ phiếu khác | chưa có chiến lược đủ tốt | Tạm ngừng mở lệnh mới |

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

Luật Swing 1H (v3) nằm ở nhánh `main`, đã gỡ khỏi nhánh này.

## Cấu trúc code

- `strategies/`: phân công mã (`__init__.py`), phần dùng chung (`base.py`), luật CryptoTrend và DipBuy. Module chiến lược chỉ trả về tín hiệu, không gửi lệnh.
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

# Tra cứu nhanh danh sách mã Hàng hóa / Cổ phiếu TradFi / Crypto đang có trên Binance Futures
.\.venv\Scripts\python.exe bot.py --discover
.\.venv\Scripts\python.exe bot.py --discover tradfi

# Backtest CryptoTrend + 10,000 kịch bản Monte Carlo
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 2500 --capital 10000
.\.venv\Scripts\python.exe backtest_montecarlo.py --days 1400 --end 2023-12-31 --capital 10000

# Backtest PBD (chỉ nghiên cứu)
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

## Bot hybrid (đang phát triển, `hybrid_bot.py`)
Người đọc chart và quyết định, bot lo khối lượng, SL/TP, khóa lỗ ngày và báo qua Telegram. Không chạy cùng lúc với `bot.py` trên một tài khoản.

- Nút LONG/SHORT trong cảnh báo, hoặc `/long BTC [sl 98500 | sl 1.5%] [tp 101000] [risk 1]`: bot tự tính SL nếu không ghi (`sl 1.5%` là SL cách giá vào 1.5%, tính lại theo giá lúc xác nhận). Khối lượng tính để chạm SL mất 1.5% vốn (`HYBRID_RISK_PCT`, đã gồm phí), rồi hiện kế hoạch, bấm xác nhận mới đặt lệnh.
- TP là lệnh LIMIT reduce-only (khớp đúng giá, không trượt). Mặc định một TP cho cả lệnh ở 2R hoặc mốc tự chọn. Giá tới 1R thì SL dời lên còn 0.5R rủi ro, tới 1.5R thì SL về hòa vốn (gồm phí).
- `HYBRID_SPLIT_TP=1`: chia ba, gồm 1/3 ở 1R, 1/3 ở 2R, phần còn lại theo SL đuổi 10 nến 15m. Chỉ hợp với tài khoản đủ lớn để mỗi phần vượt mức tối thiểu của sàn.
- Lệnh nhỏ hơn mức tối thiểu của sàn bị từ chối, kèm số tiền sẽ lỗ nếu vào lệnh nhỏ nhất có thể.
- Nút LONG/SHORT của cảnh báo cũ hơn 15 phút bị từ chối (setup thường đã chạy xong), muốn vào thì gõ lệnh.
- Bản tin gửi sau giờ Mỹ mở cửa dùng đúng mốc đã chốt lúc mở cửa, giống mốc của cảnh báo.
- Lệnh vào tay trên Binance được gắn SL (1,5 × ATR 15m, bóp lại nếu rủi ro quá 1.5%) và TP sau khoảng 3-6 giây.
- Lỗ 3% trong ngày: đóng hết và đóng mọi lệnh mới tới 7h sáng VN, kể cả sau khi khởi động lại.
- Bản tin đầu phiên lúc 20h30 VN các ngày trong tuần (20h00 khi Mỹ vào giờ mùa hè), hoặc gõ `/brief`: hộp High/Low, Previous Day High/Low, Asian/European Session High/Low, VAH/POC/VAL, VWAP, ATR. Mốc tính từ nến Binance thật, kể cả khi chạy demo.
- Cảnh báo từ giờ bản tin tới 0h cho các mã đang chọn (nút 🔔, mặc định là 3 mã gợi ý trong bản tin). Im lặng: Push. Có chuông: chạm High/Low của hộp (chỉ khi giá đã chạm, mỗi vùng một lần mỗi buổi), Liquidity Sweep, Balance. Chạy lại trên 155 buổi tối: khoảng 14 tin/tối với 3 mã, 5 tin có chuông. Cảnh báo chỉ nhắc mở chart, chưa chứng minh được lợi thế.
- Nhật ký (nút 📒 hoặc `/journal [ngày]`, tối đa 30; trên VPS: `python -m hybrid.journal 7`), mục đích là kiểm chứng tiếp ý trên. Chỉ đọc `hybrid_trades.jsonl`, `hybrid_alerts.jsonl` và nến công khai, nên chạy song song với bot vẫn an toàn.
  - Từng lệnh: R thật, giá đã chạy bao nhiêu ATR trong 1 giờ trước khi vào (≥1.5 là đuổi giá), cảnh báo đã bao nhiêu phút, có đảo chiều ngay sau lệnh trước không.
  - Thói quen: giữ lệnh lỗ / lệnh lời bao lâu, ngày nhiều lệnh so với ngày ít lệnh.
  - Quản lý lệnh: cùng điểm vào, nếu để bot giữ tới cuối thì được bao nhiêu R.
  - Shadow: vào mọi cảnh báo theo luật cố định (Sweep đánh đảo chiều, Balance vào khi nến đóng ngoài hộp, chạm vùng đánh ngược hoặc theo hướng), cùng cách quản lý lệnh, giả lập trên nến 1 phút. Nến chạm cả SL lẫn TP thì tính SL. Chưa tính funding.

Cài đặt: điền `TELEGRAM_BOT_TOKEN`, chạy `python hybrid_bot.py --telegram-id`, điền `TELEGRAM_USER_ID`, rồi `python hybrid_bot.py`.
