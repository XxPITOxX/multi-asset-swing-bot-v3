#!/usr/bin/env bash
set -e

echo "============================================================"
echo " CÀI ĐẶT MULTI-ASSET SWING BOT v3 TRÊN ORACLE UBUNTU VPS"
echo "============================================================"

if [ ! -f /swapfile ]; then
    echo "[1/5] Đang tạo bộ nhớ đệm Swap 1GB cho VPS..."
    sudo fallocate -l 1G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=1024
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    if ! grep -q '/swapfile' /etc/fstab; then
        echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
    fi
else
    echo "[1/5] Đã có sẵn Swapfile."
fi

echo "[2/5] Đang cài đặt Python3, venv và Git..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip git curl

APP_DIR="$HOME/multi-asset-swing-bot-v3"
if [ ! -d "$APP_DIR/.git" ]; then
    echo "[3/5] Đang tải mã nguồn v3 từ GitHub..."
    git clone https://github.com/XxPITOxX/multi-asset-swing-bot-v3.git "$APP_DIR"
else
    echo "[3/5] Đang cập nhật mã nguồn v3 mới nhất từ GitHub..."
    git -C "$APP_DIR" pull origin main
fi
cd "$APP_DIR"

echo "[4/5] Đang cài đặt thư viện Python (ccxt, pandas, numpy, python-dotenv)..."
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt

if [ ! -f "$APP_DIR/.env" ]; then
    cp "$APP_DIR/.env.example" "$APP_DIR/.env"
    chmod 600 "$APP_DIR/.env"
fi

echo "[5/5] Đang cấu hình dịch vụ systemd (multi-asset-bot-v3)..."
SERVICE_FILE="/etc/systemd/system/multi-asset-bot-v3.service"
CURRENT_USER="$(whoami)"

sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=Multi-Asset Swing Trading Bot v3 (Quant & PBD - Binance Futures)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$CURRENT_USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python $APP_DIR/bot.py
Restart=always
RestartSec=15
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
echo "Đã tạo dịch vụ multi-asset-bot-v3 (CHƯA tự khởi động để không đụng độ bản v2 đang chạy)."
echo "Dùng handover_watcher.py để tự chuyển v2 -> v3 khi v2 đã đóng hết lệnh."
