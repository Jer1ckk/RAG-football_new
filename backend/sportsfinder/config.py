"""Project settings read from the root .env file (shell variables take precedence)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"
INDEX_DIR = PROJECT_ROOT / "indexes"


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    name: str
    user: str
    password: str


def database_settings() -> DatabaseSettings:
    load_dotenv(ENV_PATH, interpolate=False)
    missing = [k for k in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER") if not os.getenv(k, "").strip()]
    if "DB_PASSWORD" not in os.environ:
        missing.append("DB_PASSWORD")
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in .env or the environment (see .env.example).")
    return DatabaseSettings(
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        name=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    )
