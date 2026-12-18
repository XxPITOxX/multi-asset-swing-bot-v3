import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import MultiBotV3Config  # noqa: E402


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Cấu hình mặc định của code, không phụ thuộc file .env và không đụng file trạng thái thật."""
    for key in list(__import__("os").environ):
        if key in ENV_KEYS:
            monkeypatch.delenv(key)
    c = MultiBotV3Config.from_env(require_credentials=False)
    c.api_key = c.api_secret = "test"
    c.state_file = tmp_path / "portfolio_state.json"
    c.earnings_cache_file = tmp_path / "earnings_cache.json"
    c.earnings_manual_file = tmp_path / "earnings_dates.txt"
    return c


ENV_KEYS = {
    line.split("=", 1)[0].strip()
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    if "=" in line and not line.startswith("#")
}
