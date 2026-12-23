'''
src/etl.py

ETL pipeline for market price ingestion, technical cleaning, and PostgreSQL loading
'''
from typing import Optional

import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text

from src.config import DBConfig, get_settings

settings = get_settings()
DEFAULT_INTERVAL = settings.default_interval
DEFAULT_START_DATE = settings.default_start_date


def extract_prices(
    symbol: str = "GGAL",
    interval: str = DEFAULT_INTERVAL,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None,
    byma_prices: bool = False,
) -> pd.DataFrame:
    """Extract adjusted OHLCV prices from yfinance."""
    ticker_symbol = f"{symbol}.BA" if byma_prices and not symbol.upper().endswith(".BA") else symbol
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,
    )

    unnecessary_cols = ["Dividends", "Stock Splits", "Capital Gains"]
    drop_cols = [col for col in unnecessary_cols if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def clean_prices(
    df: pd.DataFrame,
    symbol: str,
    interval: str = DEFAULT_INTERVAL,
) -> pd.DataFrame:
    """Apply technical cleaning and schema normalization before loading to SQL."""
    if df.empty:
        return df.copy()

    cleaned = df.copy()

    # Flatten MultiIndex columns if present and clear column index name
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
    cleaned.columns.name = None

    # Move Date/Datetime index to column and normalize to UTC date
    cleaned = cleaned.reset_index()
    date_col = "Date" if "Date" in cleaned.columns else "Datetime"
    cleaned = cleaned.rename(columns={date_col: "date"})
    cleaned["date"] = pd.to_datetime(cleaned["date"], utc=True).dt.date

    # Normalize column names to snake_case
    cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]

    # Add identifying metadata columns
    cleaned["symbol"] = symbol.upper()
    cleaned["interval"] = interval

    # Enforce explicit numeric types
    price_cols = [col for col in ["open", "high", "low", "close"] if col in cleaned.columns]
    for col in price_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    if "volume" in cleaned.columns:
        cleaned["volume"] = (
            pd.to_numeric(cleaned["volume"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .astype("int64")
        )

    # Drop rows with missing critical price values or non-positive close prices
    cleaned = cleaned.dropna(subset=["date", "close"])
    cleaned = cleaned[cleaned["close"] > 0]

    # Remove duplicates and sort chronologically
    cleaned = cleaned.drop_duplicates(subset=["symbol", "interval", "date"], keep="last")
    cleaned = cleaned.sort_values(by=["symbol", "interval", "date"]).reset_index(drop=True)

    # Enforce consistent column order
    ordered_cols = ["symbol", "interval", "date", "open", "high", "low", "close", "volume"]
    existing_cols = [col for col in ordered_cols if col in cleaned.columns]
    return cleaned[existing_cols]


def _get_engine(db_config: DBConfig):
    """Build SQLAlchemy engine for PostgreSQL using DBConfig."""
    url = (
        f"postgresql+psycopg2://{db_config.user}:{db_config.password}"
        f"@{db_config.host}:{db_config.port}/{db_config.name}"
    )
    return create_engine(url)


def _ensure_database_exists(db_config: DBConfig) -> None:
    """Create the target PostgreSQL database if it does not exist yet."""
    admin_url = (
        f"postgresql+psycopg2://{db_config.user}:{db_config.password}"
        f"@{db_config.host}:{db_config.port}/postgres"
    )
    # CREATE DATABASE cannot run inside a transaction block
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")

    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
            {"db_name": db_config.name},
        ).scalar()

        if not exists:
            conn.execute(text(f'CREATE DATABASE "{db_config.name}"'))

    admin_engine.dispose()


def load_prices(
    df: pd.DataFrame,
    table_name: str = "prices",
    db_config: Optional[DBConfig] = None,
) -> int:
    """
    Ensure the target table exists with its primary key and constraints, then
    replace existing rows for the same (symbol, interval) to avoid
    discontinuities from retroactive adjustments.
    """
    if df.empty:
        return 0

    cfg = db_config or settings.db
    _ensure_database_exists(cfg)
    engine = _get_engine(cfg)
    schema = cfg.schema

    symbols = df["symbol"].unique().tolist()
    intervals = df["interval"].unique().tolist()

    create_table_sql = text(
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}"."{table_name}" (
            symbol   VARCHAR(20)      NOT NULL,
            interval VARCHAR(10)      NOT NULL,
            date     DATE             NOT NULL,
            open     DOUBLE PRECISION,
            high     DOUBLE PRECISION,
            low      DOUBLE PRECISION,
            close    DOUBLE PRECISION NOT NULL CHECK (close > 0),
            volume   BIGINT           NOT NULL DEFAULT 0 CHECK (volume >= 0),
            PRIMARY KEY (symbol, interval, date)
        )
        """
    )

    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        conn.execute(create_table_sql)

        conn.execute(
            text(
                f"""
                DELETE FROM "{schema}"."{table_name}"
                WHERE symbol = ANY(:symbols) AND interval = ANY(:intervals)
                """
            ),
            {"symbols": symbols, "intervals": intervals},
        )

        df.to_sql(
            name=table_name,
            con=conn,
            schema=schema,
            if_exists="append",
            index=False,
            method="multi",
        )

    return len(df)


def run_etl(
    symbol: str = "GGAL",
    interval: str = DEFAULT_INTERVAL,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None,
    byma_prices: bool = False,
    table_name: str = "prices",
) -> int:
    """Execute the full Extract -> Clean -> Load pipeline."""
    ticker_symbol = f"{symbol}.BA" if byma_prices and not symbol.upper().endswith(".BA") else symbol
    raw_df = extract_prices(
        symbol=ticker_symbol,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        byma_prices=False,  # suffix already applied above
    )
    cleaned_df = clean_prices(raw_df, symbol=ticker_symbol, interval=interval)
    return load_prices(cleaned_df, table_name=table_name)