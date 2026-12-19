#!/usr/bin/env bash
# Cài hoặc cập nhật bot v4 trên Ubuntu VPS. Script KHÔNG tự dừng bot cũ và KHÔNG tự bật bot mới.
#   bash deploy_oracle_vps.sh [nhánh]     (mặc định: main)
set -euo pipefail

BRANCH="${1:-main}"
REPO="https://github.com/XxPITOxX/multi-asset-swing-bot-v3.git"
APP_DIR="$HOME/multi-asset-swing-bot-v4"
OLD_ENV="$HOME/multi-asset-swing-bot-v3/.env"
SERVICE="multi-asset-bot-v4"

if systemctl is-active --quiet "$SERVICE"; then
    echo "Bot v4 đang chạy. Hãy dừng trước khi cập nhật: sudo systemctl stop $SERVICE"
    exit 1
fi

echo "[1/4] Tải mã nguồn (nhánh $BRANCH)..."
if [ ! -d "$APP_DIR/.git" ]; then
    git clone --branch "$BRANCH" "$REPO" "$APP_DIR"
else
    git -C "$APP_DIR" fetch origin "$BRANCH"
    git -C "$APP_DIR" checkout "$BRANCH"
    git -C "$APP_DIR" merge --ff-only FETCH_HEAD
fi
cd "$APP_DIR"

echo "[2/4] Cài thư viện Python..."
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/pip install --quiet -r requirements.txt

echo "[3/4] Kiểm tra file .env..."
if [ ! -f .env ]; then
    if [ -f "$OLD_ENV" ]; then
        install -m 600 "$OLD_ENV" .env
        echo "      Đã dùng lại .env của v3."
    else
        install -m 600 .env.example .env
        echo "      Hãy điền khóa Binance vào $APP_DIR/.env"
    fi
fi

echo "[4/4] Tạo dịch vụ $SERVICE..."
# Conflicts: hai bot chung một tài khoản sẽ hủy lệnh của nhau, nên systemd không cho chạy cùng lúc
sudo tee "/etc/systemd/system/$SERVICE.service" >/dev/null <<UNIT
[Unit]
Description=Multi-Asset Trading Bot v4 (Binance Futures)
After=network-online.target
Wants=network-online.target
Conflicts=multi-asset-bot.service multi-asset-bot-v3.service v3-handover.service

[Service]
Type=simple
User=$(whoami)
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python $APP_DIR/bot.py
Restart=always
RestartSec=15
Environment=PYTHONUNBUFFERED=1 PYTHONUTF8=1

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload

echo "Xong. Khi bot cũ không còn vị thế nào:"
echo "  sudo systemctl disable --now multi-asset-bot-v3"
echo "  sudo systemctl enable --now $SERVICE"
