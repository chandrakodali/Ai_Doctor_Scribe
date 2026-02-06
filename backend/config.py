from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
ENV_PATH = BACKEND_DIR / ".env"

# Load environment variables from backend/.env regardless of where the server is started.
load_dotenv(dotenv_path=ENV_PATH)

TEMP_UPLOAD_DIR = BACKEND_DIR / "temp_uploads"


def cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS")
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    # Default dev origins (Vite)
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


def cors_origin_regex() -> Optional[str]:
    raw = os.getenv("CORS_ORIGIN_REGEX")
    if raw == "":
        return None
    if raw:
        return raw

    return r"http://(localhost|127\.0\.0\.1):\d+"
