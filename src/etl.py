'''
src/etl.py

ETL pipeline for market price ingestion, technical cleaning, and PostgreSQL loading
'''
from typing import Optional
from datetime import date, timedelta
import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError, OperationalError

from src.config import DBConfig, get_settings

settings = get_settings()
DEFAULT_INTERVAL = settings.default_interval
DEFAULT_START_DATE = settings.default_start_date


def _get_last_loaded_date(
    symbol: str,
    interval: str,
    prices_table: str = "prices_raw",
    db_config: Optional[DBConfig] = None,
) -> Optional[date]:
    """
    Return the latest stored date in prices_raw for a given (symbol, interval),
    or None if the database, table, or symbol does not exist yet.
    """
    cfg = db_config or settings.db
    schema = cfg.schema

    try:
        engine = get_engine(cfg)
        with engine.connect() as conn:
            last_date = conn.execute(
                text(
                    f"""
                    SELECT MAX(date)
                    FROM "{schema}"."{prices_table}"
                    WHERE symbol = :symbol AND interval = :interval
                    """
                ),
                {"symbol": symbol.upper(), "interval": interval},
            ).scalar()
        engine.dispose()
        return last_date
    except (ProgrammingError, OperationalError):
        # Database or table does not exist yet (first run)
        return None


def extract_prices(
    symbol: str = "SPY",
    interval: str = DEFAULT_INTERVAL,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """Extract raw OHLCV data from yfinance."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
    )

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
    price_cols = [col for col in ["open", "high", "low", "close", "dividends", "stock_splits", "capital_gains"] if col in cleaned.columns]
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
    ordered_cols = ["symbol", "interval", "date", "open", "high", "low", "close", "volume", "dividends", "stock_splits", "capital_gains"]
    existing_cols = [col for col in ordered_cols if col in cleaned.columns]
    return cleaned[existing_cols]


def get_engine(db_config: DBConfig):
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


def _ensure_adjusted_prices_view(
    conn,
    schema: str,
    prices_table: str = "prices_raw",
    actions_table: str = "corporate_actions",
    view_name: str = "prices_adjusted",
) -> None:
    """Create or replace the prices_adjusted view using the configured schema."""
    create_view_sql = text(
        f"""
        CREATE OR REPLACE VIEW "{schema}"."{view_name}" AS
        WITH joined_data AS (
            SELECT
                p.symbol,
                p.interval,
                p.date,
                p.open,
                p.high,
                p.low,
                p.close,
                p.volume,
                COALESCE(ca.dividends, 0)     AS dividends,
                COALESCE(ca.stock_splits, 0)  AS stock_splits,
                COALESCE(ca.capital_gains, 0) AS capital_gains,
                LAG(p.close) OVER (
                    PARTITION BY p.symbol, p.interval
                    ORDER BY p.date
                ) AS prev_close
            FROM "{schema}"."{prices_table}" p
            LEFT JOIN "{schema}"."{actions_table}" ca
                ON p.symbol = ca.symbol
               AND p.date = ca.date
        ),
        event_factors AS (
            SELECT
                *,
                CASE
                    WHEN stock_splits > 0 THEN 1.0 / stock_splits
                    ELSE 1.0
                END AS split_factor_t,
                CASE
                    WHEN (dividends + capital_gains) > 0
                         AND prev_close IS NOT NULL
                         AND prev_close > (dividends + capital_gains)
                    THEN (prev_close - (dividends + capital_gains)) / prev_close
                    ELSE 1.0
                END AS div_factor_t
            FROM joined_data
        ),
        cumulative_factors AS (
            SELECT
                *,
                COALESCE(
                    EXP(
                        SUM(LN(split_factor_t)) OVER (
                            PARTITION BY symbol, interval
                            ORDER BY date
                            ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
                        )
                    ),
                    1.0
                ) AS cum_split_factor,
                COALESCE(
                    EXP(
                        SUM(LN(split_factor_t * div_factor_t)) OVER (
                            PARTITION BY symbol, interval
                            ORDER BY date
                            ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
                        )
                    ),
                    1.0
                ) AS cum_price_factor
            FROM event_factors
        )
        SELECT
            symbol,
            interval,
            date,
            open   * cum_price_factor AS open,
            high   * cum_price_factor AS high,
            low    * cum_price_factor AS low,
            close  * cum_price_factor AS close,
            ROUND(volume / cum_split_factor)::BIGINT AS volume,
            close  AS close_raw,
            volume AS volume_raw,
            dividends,
            stock_splits,
            capital_gains
        FROM cumulative_factors
        ORDER BY symbol, interval, date;
        """
    )
    conn.execute(create_view_sql)


def load_prices(
    df: pd.DataFrame,
    prices_table: str = "prices_raw",
    actions_table: str = "corporate_actions",
    db_config: Optional[DBConfig] = None,
) -> dict[str, int]:
    """
    Ensure prices_raw and corporate_actions tables exist, then perform an
    incremental insert of only new rows (date > MAX(date)) per (symbol, interval)
    without deleting historical data.
    """
    if df.empty:
        return {prices_table: 0, actions_table: 0}

    cfg = db_config or settings.db
    _ensure_database_exists(cfg)
    engine = get_engine(cfg)
    schema = cfg.schema

    # --- 1. Split DataFrame into prices_raw and corporate_actions ---
    price_cols = ["symbol", "interval", "date", "open", "high", "low", "close", "volume"]
    existing_price_cols = [c for c in price_cols if c in df.columns]
    prices_df = df[existing_price_cols].copy()

    action_cols = ["dividends", "stock_splits", "capital_gains"]
    existing_action_cols = [c for c in action_cols if c in df.columns]

    if existing_action_cols:
        actions_df = df[["symbol", "date"] + existing_action_cols].copy()
        # Fill NaN with 0.0 and keep only rows with at least one real corporate action
        for col in existing_action_cols:
            actions_df[col] = actions_df[col].fillna(0.0)
        has_action = (actions_df[existing_action_cols] != 0).any(axis=1)
        actions_df = (
            actions_df.loc[has_action]
            .drop_duplicates(subset=["symbol", "date"], keep="last")
            .copy()
        )
    else:
        actions_df = pd.DataFrame()

    # --- 2. DDL statements ---
    create_prices_sql = text(
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}"."{prices_table}" (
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

    create_actions_sql = text(
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}"."{actions_table}" (
            symbol        VARCHAR(20)      NOT NULL,
            date          DATE             NOT NULL,
            dividends     DOUBLE PRECISION NOT NULL DEFAULT 0,
            stock_splits  DOUBLE PRECISION NOT NULL DEFAULT 0,
            capital_gains DOUBLE PRECISION NOT NULL DEFAULT 0,
            PRIMARY KEY (symbol, date)
        )
        """
    )

    inserted_prices = 0
    inserted_actions = 0

    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        conn.execute(create_prices_sql)
        conn.execute(create_actions_sql)

        # Create view "prices_adjusted" if it doesn't exist yet
        _ensure_adjusted_prices_view(
                    conn=conn,
                    schema=schema,
                    prices_table=prices_table,
                    actions_table=actions_table,
                    view_name="prices_adjusted",
                )        

        # --- 3. Incremental filter & insert for prices_raw ---
        new_prices_chunks = []
        for (sym, itv), group in prices_df.groupby(["symbol", "interval"]):
            last_date = conn.execute(
                text(
                    f"""
                    SELECT MAX(date)
                    FROM "{schema}"."{prices_table}"
                    WHERE symbol = :symbol AND interval = :interval
                    """
                ),
                {"symbol": sym, "interval": itv},
            ).scalar()

            if last_date is not None:
                group = group[group["date"] > last_date]

            if not group.empty:
                new_prices_chunks.append(group)

        if new_prices_chunks:
            to_insert_prices = pd.concat(new_prices_chunks, ignore_index=True)
            to_insert_prices.to_sql(
                name=prices_table,
                con=conn,
                schema=schema,
                if_exists="append",
                index=False,
                method="multi",
            )
            inserted_prices = len(to_insert_prices)

        # --- 4. Incremental filter & insert for corporate_actions ---
        if not actions_df.empty:
            new_actions_chunks = []
            for sym, group in actions_df.groupby("symbol"):
                last_action_date = conn.execute(
                    text(
                        f"""
                        SELECT MAX(date)
                        FROM "{schema}"."{actions_table}"
                        WHERE symbol = :symbol
                        """
                    ),
                    {"symbol": sym},
                ).scalar()

                if last_action_date is not None:
                    group = group[group["date"] > last_action_date]

                if not group.empty:
                    new_actions_chunks.append(group)

            if new_actions_chunks:
                to_insert_actions = pd.concat(new_actions_chunks, ignore_index=True)
                to_insert_actions.to_sql(
                    name=actions_table,
                    con=conn,
                    schema=schema,
                    if_exists="append",
                    index=False,
                    method="multi",
                )
                inserted_actions = len(to_insert_actions)

    return {prices_table: inserted_prices, actions_table: inserted_actions}


def run_etl(
    symbol: str = "SPY",
    interval: str = DEFAULT_INTERVAL,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None,
    prices_table: str = "prices_raw",
    actions_table: str = "corporate_actions",
    db_config: Optional[DBConfig] = None,
) -> dict[str, int]:
    """Execute an incremental Extract -> Clean -> Load pipeline."""
    ticker_symbol = symbol.upper()

    last_date = _get_last_loaded_date(
        symbol=ticker_symbol,
        interval=interval,
        prices_table=prices_table,
        db_config=db_config,
    )

    if last_date is not None:
        effective_start = (last_date + timedelta(days=1)).isoformat()
        # If the next day is already in the future, there is nothing new to fetch
        if effective_start > date.today().isoformat():
            return {prices_table: 0, actions_table: 0}
        if end_date is not None and effective_start > end_date:
            return {prices_table: 0, actions_table: 0}
    else:
        effective_start = start_date

    raw_df = extract_prices(
        symbol=ticker_symbol,
        interval=interval,
        start_date=effective_start,
        end_date=end_date,
    )
    cleaned_df = clean_prices(raw_df, symbol=ticker_symbol, interval=interval)
    return load_prices(
        cleaned_df,
        prices_table=prices_table,
        actions_table=actions_table,
        db_config=db_config,
    )

if __name__ == "__main__":
    run_etl()