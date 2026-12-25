'''
src/etl.py

ETL pipeline for market price ingestion, technical cleaning, and PostgreSQL loading
'''
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import OperationalError, ProgrammingError

from src.config import DBConfig, ROOT_DIR, Settings, get_settings

PRICE_TABLE_COLS = ("symbol", "interval", "date", "open", "high", "low", "close", "volume")
ACTION_VALUE_COLS = ("dividends", "stock_splits", "capital_gains")
INFO_TABLE_COLS = ("symbol", "country", "industry", "sector", "long_name", "currency", "exchange")
FINANCIAL_STATEMENTS = ("income_stmt", "balance_sheet", "cashflow")
NUMERIC_FLOAT_COLS = ("open", "high", "low", "close", *ACTION_VALUE_COLS)
ORDERED_COLS = (*PRICE_TABLE_COLS, *ACTION_VALUE_COLS)
INSERT_CHUNKSIZE = 1000
PG_MAX_IDENTIFIER_LEN = 63
ETF_METADATA_PATH = ROOT_DIR / "data" / "etf_metadata.csv"

_INITIALIZED_TARGETS: set[tuple[DBConfig, str, str, str, str, str, str, str]] = set()


@lru_cache(maxsize=1)
def _get_settings() -> Settings:
    """Lazily load and cache project settings."""
    return get_settings()


def _build_url(db_config: DBConfig, database: Optional[str] = None) -> URL:
    """Build a SQLAlchemy PostgreSQL URL safely escaping credentials."""
    return URL.create(
        drivername="postgresql+psycopg2",
        username=db_config.user,
        password=db_config.password,
        host=db_config.host,
        port=db_config.port,
        database=database or db_config.name,
    )


@lru_cache(maxsize=None)
def get_engine(db_config: DBConfig) -> Engine:
    """Build and cache a SQLAlchemy engine for PostgreSQL using DBConfig."""
    return create_engine(_build_url(db_config))


def _normalize_symbols(symbols: Union[str, Sequence[str]]) -> list[str]:
    """Normalize a single symbol or sequence of symbols into unique uppercase tickers."""
    raw = [symbols] if isinstance(symbols, str) else symbols
    return list(dict.fromkeys(s.strip().upper() for s in raw if s and s.strip()))


def _get_last_loaded_dates(
    symbols: Sequence[str],
    interval: str,
    prices_table: str = "prices_raw",
    db_config: Optional[DBConfig] = None,
) -> dict[str, date]:
    """
    Return the latest stored date in prices_raw for each symbol at a given interval,
    or an empty dict if the database, table, or symbols do not exist yet.
    """
    if not symbols:
        return {}

    cfg = db_config or _get_settings().db

    try:
        engine = get_engine(cfg)
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT symbol, MAX(date)
                    FROM "{cfg.schema}"."{prices_table}"
                    WHERE symbol = ANY(:symbols) AND interval = :interval
                    GROUP BY symbol
                    """
                ),
                {"symbols": list(symbols), "interval": interval},
            ).fetchall()
        return {row[0]: row[1] for row in rows if row[1] is not None}
    except (ProgrammingError, OperationalError):
        # Database or table does not exist yet (first run)
        return {}


def _get_existing_info_symbols(
    symbols: Sequence[str],
    info_table: str = "info",
    db_config: Optional[DBConfig] = None,
) -> set[str]:
    """
    Return the subset of symbols already present in the info table,
    or an empty set if the database or table does not exist yet.
    """
    if not symbols:
        return set()

    cfg = db_config or _get_settings().db

    try:
        engine = get_engine(cfg)
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT symbol
                    FROM "{cfg.schema}"."{info_table}"
                    WHERE symbol = ANY(:symbols)
                    """
                ),
                {"symbols": list(symbols)},
            ).fetchall()
        return {row[0] for row in rows}
    except (ProgrammingError, OperationalError):
        # Database or table does not exist yet (first run)
        return set()


def _clean_optional_str(value: object) -> Optional[str]:
    """Return a stripped non-empty string, or None for missing/blank values."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _load_etf_metadata(
    etf_metadata_path: Optional[Union[str, Path]] = None,
) -> dict[str, dict[str, Optional[str]]]:
    """
    Load ETF metadata from CSV into a mapping of uppercase symbol -> metadata fields.
    Returns an empty dict if the CSV file does not exist or has no valid rows.
    """
    path = Path(etf_metadata_path) if etf_metadata_path is not None else ETF_METADATA_PATH
    if not path.is_file():
        return {}

    df = pd.read_csv(path, dtype=str)
    df.columns = [str(col).strip().lower() for col in df.columns]
    if df.empty or "symbol" not in df.columns:
        return {}

    metadata_by_symbol: dict[str, dict[str, Optional[str]]] = {}
    value_cols = [col for col in INFO_TABLE_COLS if col != "symbol"]
    for row in df.to_dict(orient="records"):
        symbol = _clean_optional_str(row.get("symbol"))
        if not symbol:
            continue
        symbol = symbol.upper()
        metadata_by_symbol[symbol] = {
            "symbol": symbol,
            **{col: _clean_optional_str(row.get(col)) for col in value_cols},
        }

    return metadata_by_symbol


def extract_info(
    symbols: Union[str, Sequence[str]],
    etf_metadata_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Extract ticker metadata fields (symbol, country, industry, sector, long_name, currency, exchange).
    Symbols present in the local ETF metadata CSV are loaded from file instead of yfinance.
    """
    ticker_symbols = _normalize_symbols(symbols)
    if not ticker_symbols:
        return pd.DataFrame(columns=INFO_TABLE_COLS)

    etf_metadata = _load_etf_metadata(etf_metadata_path)
    etf_symbols = [s for s in ticker_symbols if s in etf_metadata]
    yf_symbols = [s for s in ticker_symbols if s not in etf_metadata]

    if etf_symbols:
        print(f"Loading ETF metadata from CSV ({len(etf_symbols)} symbol(s))...")
    if yf_symbols:
        print(f"Extracting metadata from yfinance ({len(yf_symbols)} symbol(s))...")

    records = []
    for ticker_symbol in ticker_symbols:
        if ticker_symbol in etf_metadata:
            records.append(etf_metadata[ticker_symbol])
            continue

        raw_info = yf.Ticker(ticker_symbol).info or {}
        records.append(
            {
                "symbol": ticker_symbol,
                "country": raw_info.get("country"),
                "industry": raw_info.get("industry"),
                "sector": raw_info.get("sector"),
                "long_name": raw_info.get("longName"),
                "currency": raw_info.get("currency"),
                "exchange": raw_info.get("fullExchangeName"),
            }
        )

    return pd.DataFrame(records, columns=INFO_TABLE_COLS)


def clean_financials(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Transpose a yfinance annual financial statement DataFrame and normalize its schema."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()

    # Transpose so fiscal period dates become rows and line items become columns
    cleaned = df.T

    # Flatten MultiIndex columns if present and normalize names to snake_case
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
    cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]
    cleaned.columns.name = None
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated(keep="last")]

    # Parse fiscal period dates from the transposed index
    parsed_dates = pd.to_datetime(cleaned.index, errors="coerce", utc=True)
    valid_dates = parsed_dates.notna()
    cleaned = cleaned.loc[valid_dates].reset_index(drop=True)
    if cleaned.empty:
        return pd.DataFrame()

    # Enforce float64 on all financial line item columns
    metric_cols = [col for col in cleaned.columns if col not in ("symbol", "date")]
    if not metric_cols:
        return pd.DataFrame()

    cleaned = cleaned[metric_cols].apply(pd.to_numeric, errors="coerce").astype("float64")

    # Drop rows with no financial data at all (e.g., empty ETF or placeholder periods)
    has_data = cleaned.notna().any(axis=1)
    cleaned = cleaned.loc[has_data].reset_index(drop=True)
    if cleaned.empty:
        return pd.DataFrame()

    # Drop columns that are completely empty for this symbol
    cleaned = cleaned.dropna(axis=1, how="all")

    meta = pd.DataFrame(
        {
            "symbol": symbol.strip().upper(),
            "date": parsed_dates[valid_dates][has_data.to_numpy()].date,
        }
    )
    cleaned = pd.concat([meta, cleaned], axis=1)

    return (
        cleaned.drop_duplicates(subset=["symbol", "date"], keep="last")
        .sort_values(by=["symbol", "date"])
        .reset_index(drop=True)
    )


def extract_financials(
    symbols: Union[str, Sequence[str]],
) -> dict[str, pd.DataFrame]:
    """
    Extract annual financial statements (.income_stmt, .balance_sheet, .cashflow)
    from yfinance for one or more symbols.

    Returns a dict mapping each statement name to its transposed, normalized DataFrame.
    Symbols with no data (e.g., ETFs) are excluded from the returned DataFrames.
    """
    ticker_symbols = _normalize_symbols(symbols)
    if not ticker_symbols:
        return {statement: pd.DataFrame() for statement in FINANCIAL_STATEMENTS}

    print(f"Extracting annual financials from yfinance ({len(ticker_symbols)} symbol(s))...")

    statement_frames: dict[str, list[pd.DataFrame]] = {
        statement: [] for statement in FINANCIAL_STATEMENTS
    }

    for ticker_symbol in ticker_symbols:
        ticker = yf.Ticker(ticker_symbol)
        for statement in FINANCIAL_STATEMENTS:
            raw_df = getattr(ticker, statement)
            cleaned_df = clean_financials(raw_df, symbol=ticker_symbol)
            if not cleaned_df.empty:
                statement_frames[statement].append(cleaned_df)

    result: dict[str, pd.DataFrame] = {}
    for statement, frames in statement_frames.items():
        if not frames:
            result[statement] = pd.DataFrame()
        else:
            combined = pd.concat(frames, ignore_index=True, sort=False)
            metric_cols = [col for col in combined.columns if col not in ("symbol", "date")]
            result[statement] = combined[["symbol", "date", *metric_cols]]

    return result


def extract_prices(
    symbol: str = "SPY",
    interval: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Extract raw OHLCV data from yfinance."""
    ticker = yf.Ticker(symbol)
    return ticker.history(
        start=start_date or _get_settings().default_start_date,
        end=end_date,
        interval=interval or _get_settings().default_interval,
        auto_adjust=False,
    )


def clean_prices(
    df: pd.DataFrame,
    symbol: str,
    interval: Optional[str] = None,
) -> pd.DataFrame:
    """Apply technical cleaning and schema normalization before loading to SQL."""
    if df.empty:
        return df.copy()

    effective_interval = interval or _get_settings().default_interval

    # Reset Date/Datetime index into a column (also produces a fresh DataFrame)
    cleaned = df.reset_index()

    # Flatten MultiIndex columns if present and normalize names to snake_case
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
    cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]
    cleaned.columns.name = None

    if "date" not in cleaned.columns and "datetime" in cleaned.columns:
        cleaned = cleaned.rename(columns={"datetime": "date"})
    cleaned["date"] = pd.to_datetime(cleaned["date"], utc=True).dt.date

    # Add identifying metadata columns
    cleaned["symbol"] = symbol.upper()
    cleaned["interval"] = effective_interval

    # Enforce explicit numeric types
    for col in NUMERIC_FLOAT_COLS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    if "volume" in cleaned.columns:
        cleaned["volume"] = (
            pd.to_numeric(cleaned["volume"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .astype("int64")
        )

    # Drop rows with missing critical values or non-positive close prices
    cleaned = cleaned[cleaned["date"].notna() & (cleaned["close"] > 0)]

    # Remove duplicates and sort chronologically
    cleaned = (
        cleaned.drop_duplicates(subset=["symbol", "interval", "date"], keep="last")
        .sort_values(by=["symbol", "interval", "date"])
        .reset_index(drop=True)
    )

    # Enforce consistent column order
    existing_cols = [col for col in ORDERED_COLS if col in cleaned.columns]
    return cleaned[existing_cols]


def _ensure_database_exists(db_config: DBConfig) -> None:
    """Create the target PostgreSQL database if it does not exist yet."""
    # CREATE DATABASE cannot run inside a transaction block
    admin_engine = create_engine(
        _build_url(db_config, database="postgres"),
        isolation_level="AUTOCOMMIT",
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": db_config.name},
            ).scalar()

            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_config.name}"'))
    finally:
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
        FROM cumulative_factors;
        """
    )
    conn.execute(create_view_sql)


def _quote_ident(identifier: str) -> str:
    """Safely double-quote a PostgreSQL identifier."""
    return '"' + identifier.replace('"', '""') + '"'


def _pg_ident_key(identifier: str) -> str:
    """Return the PostgreSQL-truncated identifier name (63-byte NAMEDATALEN limit)."""
    return identifier.encode("utf-8")[:PG_MAX_IDENTIFIER_LEN].decode("utf-8", errors="ignore")


def _ensure_schema_objects(
    conn,
    schema: str,
    prices_table: str,
    actions_table: str,
    info_table: str,
    income_stmt_table: str = "income_stmt",
    balance_sheet_table: str = "balance_sheet",
    cashflow_table: str = "cashflow",
) -> None:
    """Create the schema, raw tables, info table, financials tables, and adjusted prices view if needed."""
    conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    conn.execute(
        text(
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
    )
    conn.execute(
        text(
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
    )
    conn.execute(
        text(
            f"""
            CREATE TABLE IF NOT EXISTS "{schema}"."{info_table}" (
                symbol    VARCHAR(20) PRIMARY KEY,
                country   TEXT,
                industry  TEXT,
                sector    TEXT,
                long_name TEXT,
                currency  TEXT,
                exchange  TEXT
            )
            """
        )
    )
    for financials_table in (income_stmt_table, balance_sheet_table, cashflow_table):
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {_quote_ident(schema)}.{_quote_ident(financials_table)} (
                    symbol VARCHAR(20) NOT NULL,
                    date   DATE        NOT NULL,
                    PRIMARY KEY (symbol, date)
                )
                """
            )
        )
    _ensure_adjusted_prices_view(
        conn=conn,
        schema=schema,
        prices_table=prices_table,
        actions_table=actions_table,
        view_name="prices_adjusted",
    )


def _ensure_target_initialized(
    db_config: DBConfig,
    prices_table: str = "prices_raw",
    actions_table: str = "corporate_actions",
    info_table: str = "info",
    income_stmt_table: str = "income_stmt",
    balance_sheet_table: str = "balance_sheet",
    cashflow_table: str = "cashflow",
) -> Engine:
    """Ensure database, schema, tables, and view exist once per target per process."""
    target_key = (
        db_config,
        db_config.schema,
        prices_table,
        actions_table,
        info_table,
        income_stmt_table,
        balance_sheet_table,
        cashflow_table,
    )
    engine = get_engine(db_config)
    if target_key in _INITIALIZED_TARGETS:
        return engine

    _ensure_database_exists(db_config)
    with engine.begin() as conn:
        _ensure_schema_objects(
            conn,
            db_config.schema,
            prices_table,
            actions_table,
            info_table,
            income_stmt_table=income_stmt_table,
            balance_sheet_table=balance_sheet_table,
            cashflow_table=cashflow_table,
        )

    _INITIALIZED_TARGETS.add(target_key)
    return engine


def _split_prices_and_actions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a cleaned DataFrame into prices_raw and non-zero corporate_actions DataFrames."""
    existing_price_cols = [c for c in PRICE_TABLE_COLS if c in df.columns]
    prices_df = df[existing_price_cols].copy()

    existing_action_cols = [c for c in ACTION_VALUE_COLS if c in df.columns]
    if not existing_action_cols:
        return prices_df, pd.DataFrame()

    actions_df = df[["symbol", "date", *existing_action_cols]].copy()
    actions_df[existing_action_cols] = actions_df[existing_action_cols].fillna(0.0)
    has_action = (actions_df[existing_action_cols] != 0).any(axis=1)
    actions_df = actions_df.loc[has_action].drop_duplicates(
        subset=["symbol", "date"], keep="last"
    )
    return prices_df, actions_df


def _insert_incremental(
    conn,
    df: pd.DataFrame,
    schema: str,
    table: str,
    key_cols: Sequence[str],
) -> int:
    """Insert only rows strictly newer than MAX(date) per key group."""
    if df.empty:
        return 0

    symbols = df["symbol"].unique().tolist()
    key_select = ", ".join(key_cols)
    rows = conn.execute(
        text(
            f"""
            SELECT {key_select}, MAX(date)
            FROM "{schema}"."{table}"
            WHERE symbol = ANY(:symbols)
            GROUP BY {key_select}
            """
        ),
        {"symbols": symbols},
    ).fetchall()
    last_dates = {tuple(row[:-1]): row[-1] for row in rows}

    new_chunks = []
    for key, group in df.groupby(list(key_cols), sort=False):
        group_key = key if isinstance(key, tuple) else (key,)
        last_date = last_dates.get(group_key)
        if last_date is not None:
            group = group[group["date"] > last_date]
        if not group.empty:
            new_chunks.append(group)

    if not new_chunks:
        return 0

    to_insert = pd.concat(new_chunks, ignore_index=True)
    to_insert.to_sql(
        name=table,
        con=conn,
        schema=schema,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=INSERT_CHUNKSIZE,
    )
    return len(to_insert)


def load_info(
    df: pd.DataFrame,
    info_table: str = "info",
    db_config: Optional[DBConfig] = None,
) -> int:
    """
    Ensure the info table exists and insert metadata rows for symbols
    not yet stored in PostgreSQL.
    """
    if df.empty:
        return 0

    cfg = db_config or _get_settings().db
    engine = _ensure_target_initialized(cfg, info_table=info_table)

    info_df = df[[c for c in INFO_TABLE_COLS if c in df.columns]].copy()
    info_df["symbol"] = info_df["symbol"].astype(str).str.strip().str.upper()
    info_df = info_df.drop_duplicates(subset=["symbol"], keep="last")

    with engine.begin() as conn:
        rows = conn.execute(
            text(
                f"""
                SELECT symbol
                FROM "{cfg.schema}"."{info_table}"
                WHERE symbol = ANY(:symbols)
                """
            ),
            {"symbols": info_df["symbol"].tolist()},
        ).fetchall()
        existing = {row[0] for row in rows}

        to_insert = info_df[~info_df["symbol"].isin(existing)]
        if to_insert.empty:
            return 0

        to_insert.to_sql(
            name=info_table,
            con=conn,
            schema=cfg.schema,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=INSERT_CHUNKSIZE,
        )
        return len(to_insert)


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

    cfg = db_config or _get_settings().db
    engine = _ensure_target_initialized(
        cfg, prices_table=prices_table, actions_table=actions_table
    )
    prices_df, actions_df = _split_prices_and_actions(df)

    with engine.begin() as conn:
        inserted_prices = _insert_incremental(
            conn, prices_df, cfg.schema, prices_table, key_cols=("symbol", "interval")
        )
        inserted_actions = _insert_incremental(
            conn, actions_df, cfg.schema, actions_table, key_cols=("symbol",)
        )

    return {prices_table: inserted_prices, actions_table: inserted_actions}


def _sync_financials_columns(
    conn,
    schema: str,
    table: str,
    columns: Sequence[str],
) -> None:
    """Ensure all normalized financial metric columns exist on the target table."""
    rows = conn.execute(
        text(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = :schema
              AND table_name = :table
            """
        ),
        {"schema": schema, "table": table},
    ).fetchall()
    existing_cols = {row[0] for row in rows}

    for col in columns:
        if col in ("symbol", "date"):
            continue
        pg_col = _pg_ident_key(col)
        if pg_col not in existing_cols:
            conn.execute(
                text(
                    f"ALTER TABLE {_quote_ident(schema)}.{_quote_ident(table)} "
                    f"ADD COLUMN IF NOT EXISTS {_quote_ident(col)} DOUBLE PRECISION"
                )
            )
            existing_cols.add(pg_col)


def _insert_new_financial_rows(
    conn,
    df: pd.DataFrame,
    schema: str,
    table: str,
) -> int:
    """Sync missing metric columns and insert only (symbol, date) rows not yet stored."""
    if df.empty:
        return 0

    work_df = df.copy()
    work_df["symbol"] = work_df["symbol"].astype(str).str.strip().str.upper()
    work_df["date"] = pd.to_datetime(work_df["date"]).dt.date
    work_df = work_df.drop_duplicates(subset=["symbol", "date"], keep="last")

    symbols = work_df["symbol"].unique().tolist()
    rows = conn.execute(
        text(
            f"""
            SELECT symbol, date
            FROM {_quote_ident(schema)}.{_quote_ident(table)}
            WHERE symbol = ANY(:symbols)
            """
        ),
        {"symbols": symbols},
    ).fetchall()
    existing_keys = {(row[0], row[1]) for row in rows}

    is_new = [
        (sym, dt) not in existing_keys
        for sym, dt in zip(work_df["symbol"], work_df["date"])
    ]
    to_insert = work_df.loc[is_new]
    if to_insert.empty:
        return 0

    _sync_financials_columns(conn, schema, table, to_insert.columns)

    safe_chunksize = min(INSERT_CHUNKSIZE, max(1, 30000 // max(len(to_insert.columns), 1)))
    to_insert.to_sql(
        name=table,
        con=conn,
        schema=schema,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=safe_chunksize,
    )
    return len(to_insert)


def load_financials(
    financials: dict[str, pd.DataFrame],
    income_stmt_table: str = "income_stmt",
    balance_sheet_table: str = "balance_sheet",
    cashflow_table: str = "cashflow",
    db_config: Optional[DBConfig] = None,
) -> dict[str, int]:
    """
    Ensure annual financial statement tables exist, dynamically add any new
    metric columns, and incrementally insert new (symbol, date) rows.
    """
    table_map = {
        "income_stmt": income_stmt_table,
        "balance_sheet": balance_sheet_table,
        "cashflow": cashflow_table,
    }
    counts = {table_name: 0 for table_name in table_map.values()}

    non_empty = {
        statement: df
        for statement, df in financials.items()
        if statement in table_map and df is not None and not df.empty
    }
    if not non_empty:
        return counts

    cfg = db_config or _get_settings().db
    engine = _ensure_target_initialized(
        cfg,
        income_stmt_table=income_stmt_table,
        balance_sheet_table=balance_sheet_table,
        cashflow_table=cashflow_table,
    )

    with engine.begin() as conn:
        for statement, df in non_empty.items():
            table_name = table_map[statement]
            counts[table_name] = _insert_new_financial_rows(
                conn=conn,
                df=df,
                schema=cfg.schema,
                table=table_name,
            )

    return counts


def run_etl(
    symbols: Union[str, Sequence[str]] = ("SPY",),
    interval: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    prices_table: str = "prices_raw",
    actions_table: str = "corporate_actions",
    info_table: str = "info",
    db_config: Optional[DBConfig] = None,
    etf_metadata_path: Optional[Union[str, Path]] = None,
    income_stmt_table: str = "income_stmt",
    balance_sheet_table: str = "balance_sheet",
    cashflow_table: str = "cashflow",
) -> dict[str, int]:
    """Execute an incremental Extract -> Clean -> Load pipeline for one or more symbols."""
    ticker_symbols = _normalize_symbols(symbols)
    if not ticker_symbols:
        return {
            prices_table: 0,
            actions_table: 0,
            info_table: 0,
            income_stmt_table: 0,
            balance_sheet_table: 0,
            cashflow_table: 0,
        }

    effective_interval = interval or _get_settings().default_interval

    # --- 1. Ticker metadata (info) ---
    existing_info_symbols = _get_existing_info_symbols(
        symbols=ticker_symbols,
        info_table=info_table,
        db_config=db_config,
    )
    missing_info_symbols = [s for s in ticker_symbols if s not in existing_info_symbols]
    if missing_info_symbols:
        info_df = extract_info(
            missing_info_symbols,
            etf_metadata_path=etf_metadata_path,
        )
        inserted_info = load_info(info_df, info_table=info_table, db_config=db_config)
    else:
        inserted_info = 0

    # --- 2. Historical prices & corporate actions ---
    last_dates = _get_last_loaded_dates(
        symbols=ticker_symbols,
        interval=effective_interval,
        prices_table=prices_table,
        db_config=db_config,
    )

    today = date.today()
    parsed_end_date = date.fromisoformat(end_date) if end_date is not None else None
    default_start: Optional[str] = None
    cleaned_dfs: list[pd.DataFrame] = []

    print("Extracting prices from yfinance...")
    for ticker_symbol in ticker_symbols:
        last_date = last_dates.get(ticker_symbol)
        if last_date is not None:
            next_date = last_date + timedelta(days=1)
            # If the next day is already in the future or past end_date, nothing to fetch
            if next_date > today:
                continue
            if parsed_end_date is not None and next_date > parsed_end_date:
                continue
            effective_start = next_date.isoformat()
        else:
            if default_start is None:
                default_start = start_date or _get_settings().default_start_date
            effective_start = default_start

        raw_df = extract_prices(
            symbol=ticker_symbol,
            interval=effective_interval,
            start_date=effective_start,
            end_date=end_date,
        )
        cleaned_df = clean_prices(raw_df, symbol=ticker_symbol, interval=effective_interval)
        if not cleaned_df.empty:
            cleaned_dfs.append(cleaned_df)

    if cleaned_dfs:
        combined_df = pd.concat(cleaned_dfs, ignore_index=True)
        price_counts = load_prices(
            combined_df,
            prices_table=prices_table,
            actions_table=actions_table,
            db_config=db_config,
        )
    else:
        price_counts = {prices_table: 0, actions_table: 0}

    # --- 3. Annual financial statements ---
    financials_dfs = extract_financials(ticker_symbols)
    financials_counts = load_financials(
        financials_dfs,
        income_stmt_table=income_stmt_table,
        balance_sheet_table=balance_sheet_table,
        cashflow_table=cashflow_table,
        db_config=db_config,
    )

    return {**price_counts, info_table: inserted_info, **financials_counts}


if __name__ == "__main__":
    inserted = run_etl()
    print("ETL completed. Rows inserted:")
    for table, count in inserted.items():
        print(f"  - {table}: {count}")
