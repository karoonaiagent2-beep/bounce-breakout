import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("BB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BB_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("BB_MAIL_OUTBOX", str(tmp_path / "outbox"))
    (tmp_path / "data" / "batches").mkdir(parents=True)
    for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN", "FB_PAGE_ID", "FB_PAGE_TOKEN",
              "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    yield tmp_path
