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
    ssl: bool = False  # DB_SSL=on: encrypted, verified connection (required by TiDB Cloud)


def ssl_enabled() -> bool:
    load_dotenv(ENV_PATH, interpolate=False)
    return os.getenv("DB_SSL", "").strip().lower() in {"on", "1", "true", "yes"}


def ssl_options() -> dict:
    """Extra pymysql.connect() arguments for DB_SSL=on: verify the server against certifi's CA bundle."""
    if not ssl_enabled():
        return {}
    import certifi

    return {"ssl": {"ca": certifi.where()}}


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
        ssl=ssl_enabled(),
    )
