'''
src/config.py

Load and validate environment settings
'''

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env located at the repo root
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _get_required_env(name: str) -> str:
    """Get a required environment variable or returns an error"""
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Required environment variable missing: {name}")
    return value


@dataclass(frozen=True)
class DBConfig:
    host: str
    port: int
    name: str
    user: str
    password: str
    schema: str


@dataclass(frozen=True)
class Settings:
    db: DBConfig
    data_lake_dir: Path
    default_interval: str
    default_start_date: str


def get_settings() -> Settings:
    """
    Builds and validate the project settings
    """
    db_config = DBConfig(
        host=_get_required_env("DB_HOST"),
        port=int(os.getenv("DB_PORT", "5432")),
        name=_get_required_env("DB_NAME"),
        user=_get_required_env("DB_USER"),
        password=_get_required_env("DB_PASSWORD"),
        schema=os.getenv("DB_SCHEMA", "byma_options"),
    )

    data_lake_dir = Path(_get_required_env("DATA_LAKE_DIR")).expanduser().resolve()
    if not data_lake_dir.exists():
        raise FileNotFoundError(
            f"Route to datalake dir does not exist: {data_lake_dir}"
        )

    default_interval = _get_required_env("DEFAULT_INTERVAL")
    default_start_date = _get_required_env("DEFAULT_START_DATE")

    return Settings(
        db=db_config, 
        data_lake_dir=data_lake_dir,
        default_interval=default_interval,
        default_start_date=default_start_date
        )