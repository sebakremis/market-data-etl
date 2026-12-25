# Market Data ETL

A Python ETL pipeline for extracting historical market price data, corporate actions, ticker metadata, and annual financial statements from Yahoo Finance (`yfinance`), applying technical cleaning and normalization, and incrementally loading the data into a local PostgreSQL database.

## Overview & Functionality

The pipeline follows an incremental **Extract → Clean → Load** architecture:

1. **Incremental Extraction (`extract_info` / `extract_prices` / `extract_financials` / `run_etl`)**
   - Checks which requested symbols are missing from the `info` table and fetches their metadata (`symbol`, `country`, `industry`, `sector`, `long_name`, `currency`, `exchange`) via local ETF CSV metadata or `yfinance`'s `.info`, skipping symbols already stored.
   - Queries PostgreSQL in a single batch query for the most recent stored `date` of each requested symbol at the given `interval`.
   - Fetches only new price records per symbol starting from `last_date + 1 day` (or `DEFAULT_START_DATE` on the first run) using `yfinance` with `auto_adjust=False` so raw prices and corporate actions are captured separately.
   - Skips price API requests for symbols that are already up to date.
   - Extracts annual financial statements (`.income_stmt`, `.balance_sheet`, `.cashflow`) from `yfinance` for the requested symbols, excluding symbols with no financial data (such as ETFs).

2. **Technical Cleaning & Normalization (`clean_prices` / `clean_financials`)**
   - Flattens MultiIndex columns (if present) and normalizes column names to `snake_case`.
   - Converts `Date`/`Datetime` indexes to UTC calendar `date` values.
   - Adds `symbol` (uppercase) and `interval` metadata columns (for prices).
   - Enforces explicit numeric types (`float64` for prices, corporate actions, and financial metrics; non-negative `int64` for `volume`).
   - Drops rows with missing `date`/`close` or non-positive `close` prices, removes duplicates on `(symbol, interval, date)`, and sorts chronologically.
   - Transposes annual financial statement DataFrames so fiscal period dates become rows and normalized line items become columns, dropping empty periods and removing duplicates on `(symbol, date)`.

3. **PostgreSQL Loading & Auto-Bootstrapping (`load_info` / `load_prices` / `load_financials`)**
   - Reuses a cached SQLAlchemy connection pool and initializes the target database, schema, tables, and analytical view once per target per process.
   - Inserts metadata for newly seen symbols into `info` without overwriting existing records.
   - Combines cleaned records across all fetched symbols, splits them into raw OHLCV prices (`prices_raw`) and non-zero corporate action events (`corporate_actions`), and loads them in a single transaction.
   - Appends only strictly newer rows (`date > MAX(date)`) in chunks (`chunksize=1000`) without deleting or overwriting historical data.
   - Dynamically adds any newly encountered normalized metric columns (`DOUBLE PRECISION`) to `income_stmt`, `balance_sheet`, and `cashflow`, and incrementally inserts only new `(symbol, date)` rows.

## Project Structure

```text
market-data-etl/
├── main.py              # Entry point that runs the ETL pipeline across the ticker watchlist
├── requirements.txt     # Python dependencies
├── .env.example         # Template for required environment variables
├── .gitignore           # Git ignore rules (env files, caches, etc.)
└── src/
    ├── __init__.py      # Marks src as a Python package
    ├── config.py        # Loads and validates environment variables into typed dataclasses
    └── etl.py           # Extract, clean, database bootstrap, incremental load, and view DDL
└── data/
    └── etf_metadata.csv # Metadata for some ETFs to fill missing data from yfinance.
```

## Database Schema

All objects are created inside the schema configured by `DB_SCHEMA`.

### Tables

- **`prices_raw`** — Raw OHLCV market data
  - **Primary Key:** `(symbol, interval, date)`
  - **Columns:** `symbol`, `interval`, `date`, `open`, `high`, `low`, `close` (`> 0`), `volume` (`>= 0`)

- **`corporate_actions`** — Non-zero dividends, stock splits, and capital gains
  - **Primary Key:** `(symbol, date)`
  - **Columns:** `symbol`, `date`, `dividends`, `stock_splits`, `capital_gains`

- **`info`** — Ticker metadata sourced from `yfinance` `.info`
  - **Primary Key:** `symbol`
  - **Columns:** `symbol`, `country`, `industry`, `sector`, `long_name`, `currency`, `exchange`

- **`income_stmt`** — Annual income statement data sourced from `yfinance` `.income_stmt`
  - **Primary Key:** `(symbol, date)`
  - **Columns:** `symbol`, `date`, plus normalized (`snake_case`) `DOUBLE PRECISION` line item columns added dynamically as new symbols or metrics are loaded. Symbols without financial statements (e.g., ETFs) are excluded.

- **`balance_sheet`** — Annual balance sheet data sourced from `yfinance` `.balance_sheet`
  - **Primary Key:** `(symbol, date)`
  - **Columns:** `symbol`, `date`, plus normalized (`snake_case`) `DOUBLE PRECISION` line item columns added dynamically.

- **`cashflow`** — Annual cash flow statement data sourced from `yfinance` `.cashflow`
  - **Primary Key:** `(symbol, date)`
  - **Columns:** `symbol`, `date`, plus normalized (`snake_case`) `DOUBLE PRECISION` line item columns added dynamically.

### Views

- **`prices_adjusted`** — Dynamically adjusted historical OHLCV view
  - Joins `prices_raw` with `corporate_actions` and computes backward cumulative split and dividend/capital-gain adjustment factors using SQL window functions.
  - Exposes adjusted `open`, `high`, `low`, `close`, and `volume` alongside `close_raw`, `volume_raw`, `dividends`, `stock_splits`, and `capital_gains`.
  - Does not enforce an embedded `ORDER BY` for query efficiency; add `ORDER BY symbol, interval, date` in downstream `SELECT` queries when sorted output is needed.

## Setup

### Prerequisites

- Python 3.9+
- A running PostgreSQL server (with a user permitted to create databases/schemas if bootstrapping from scratch)

### Installation

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux / macOS
   # venv\Scripts\activate       # Windows
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables by copying `.env.example` to `.env`:

   ```bash
   cp .env.example .env
   ```

   Update `.env` with your local settings:

   | Variable | Description | Example |
   | --- | --- | --- |
   | `DB_HOST` | PostgreSQL host | `localhost` |
   | `DB_PORT` | PostgreSQL port | `5432` |
   | `DB_NAME` | Target database name | `finance` |
   | `DB_USER` | PostgreSQL username | `your_user` |
   | `DB_PASSWORD` | PostgreSQL password | `your_password` |
   | `DB_SCHEMA` | Target database schema | `market_data` |
   | `DEFAULT_INTERVAL` | Default `yfinance` bar interval | `1d` |
   | `DEFAULT_START_DATE` | Default start date (`YYYY-MM-DD`) for initial loads | `2006-01-03` |

## Usage

### Run the Watchlist Pipeline

Execute `main.py` from the repository root to incrementally update all symbols defined in `tickers_watchlist` and print the number of rows inserted per table:

```bash
python main.py
```

To add or remove tickers, edit `tickers_watchlist` in `main.py`.

### Run for Custom Symbols

You can also invoke `run_etl` directly from Python with a list of symbols (or a single symbol string) and custom parameters:

```python
from src.etl import run_etl

inserted = run_etl(
    symbols=["AAPL", "MSFT"],
    interval="1d",
    start_date="2020-01-01",
    end_date=None,
)
print(inserted)  # e.g. {'prices_raw': 2500, 'corporate_actions': 40, 'info': 2, 'income_stmt': 8, 'balance_sheet': 8, 'cashflow': 8}
```

Or run the default symbol (`SPY`) via:

```bash
python -m src.etl
```
