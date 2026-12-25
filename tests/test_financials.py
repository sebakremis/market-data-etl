"""Unit tests for annual financial statement extraction and loading in src.etl."""

import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src import etl
from src.config import DBConfig


def _make_raw_statement(data: dict, dates: list[str]) -> pd.DataFrame:
    """Build a yfinance-like statement DataFrame (rows=line items, cols=dates)."""
    return pd.DataFrame(data, index=pd.to_datetime(dates)).T


class TestCleanFinancials(unittest.TestCase):
    def test_transposes_and_normalizes_columns(self):
        raw = _make_raw_statement(
            {
                "Total Revenue": [200.0, 150.0, np.nan],
                "Net Income": [50.0, 30.0, np.nan],
                "All Empty Metric": [np.nan, np.nan, np.nan],
                "  Basic EPS  ": [3.5, 2.1, np.nan],
            },
            dates=["2025-06-30", "2024-06-30", "2023-06-30"],
        )

        cleaned = etl.clean_financials(raw, symbol=" msft ")

        self.assertEqual(
            list(cleaned.columns),
            ["symbol", "date", "total_revenue", "net_income", "basic_eps"],
        )
        self.assertEqual(list(cleaned["symbol"]), ["MSFT", "MSFT"])
        self.assertEqual(list(cleaned["date"]), [date(2024, 6, 30), date(2025, 6, 30)])
        self.assertEqual(cleaned["total_revenue"].dtype, "float64")
        self.assertEqual(cleaned["net_income"].dtype, "float64")
        self.assertEqual(cleaned["basic_eps"].dtype, "float64")
        self.assertEqual(cleaned.loc[0, "total_revenue"], 150.0)
        self.assertEqual(cleaned.loc[1, "total_revenue"], 200.0)

    def test_returns_empty_for_missing_or_all_nan_data(self):
        self.assertTrue(etl.clean_financials(pd.DataFrame(), symbol="SPY").empty)
        self.assertTrue(etl.clean_financials(None, symbol="SPY").empty)

        all_nan = _make_raw_statement(
            {"Total Revenue": [np.nan, np.nan]},
            dates=["2025-06-30", "2024-06-30"],
        )
        self.assertTrue(etl.clean_financials(all_nan, symbol="EWZ").empty)

    def test_deduplicates_same_fiscal_date(self):
        raw = _make_raw_statement(
            {"Total Revenue": [100.0, 120.0]},
            dates=["2024-06-30", "2024-06-30"],
        )

        cleaned = etl.clean_financials(raw, symbol="MSFT")

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "total_revenue"], 120.0)


class TestExtractFinancials(unittest.TestCase):
    def test_extracts_equities_and_excludes_etfs(self):
        msft_ticker = MagicMock()
        msft_ticker.income_stmt = _make_raw_statement(
            {"Total Revenue": [245.0, 211.0], "Research And Development": [29.0, 27.0]},
            ["2025-06-30", "2024-06-30"],
        )
        msft_ticker.balance_sheet = _make_raw_statement(
            {"Total Assets": [512.0, 411.0]},
            ["2025-06-30", "2024-06-30"],
        )
        msft_ticker.cashflow = _make_raw_statement(
            {"Operating Cash Flow": [118.0, 87.0]},
            ["2025-06-30", "2024-06-30"],
        )

        vist_ticker = MagicMock()
        vist_ticker.income_stmt = _make_raw_statement(
            {"Total Revenue": [1.6], "Depletion": [0.3]},
            ["2024-12-31"],
        )
        vist_ticker.balance_sheet = _make_raw_statement(
            {
                "Total Assets": [3.2],
                "Financial Assets Designatedas Fair Value Through Profitor Loss Total": [0.1],
            },
            ["2024-12-31"],
        )
        vist_ticker.cashflow = pd.DataFrame()

        spy_ticker = MagicMock()
        spy_ticker.income_stmt = pd.DataFrame()
        spy_ticker.balance_sheet = pd.DataFrame()
        spy_ticker.cashflow = pd.DataFrame()

        tickers = {"MSFT": msft_ticker, "VIST": vist_ticker, "SPY": spy_ticker}

        with patch("src.etl.yf.Ticker", side_effect=lambda sym: tickers[sym]):
            result = etl.extract_financials(["spy", "msft", "VIST", "SPY"])

        self.assertEqual(set(result.keys()), {"income_stmt", "balance_sheet", "cashflow"})

        for stmt, df in result.items():
            self.assertNotIn("SPY", set(df["symbol"]), f"ETF SPY should not appear in {stmt}")

        inc = result["income_stmt"]
        self.assertEqual(set(inc["symbol"]), {"MSFT", "VIST"})
        self.assertEqual(list(inc.columns[:2]), ["symbol", "date"])
        self.assertEqual(
            set(inc.columns),
            {"symbol", "date", "total_revenue", "research_and_development", "depletion"},
        )
        self.assertEqual(len(inc), 3)

        bs = result["balance_sheet"]
        self.assertEqual(set(bs["symbol"]), {"MSFT", "VIST"})
        self.assertIn(
            "financial_assets_designatedas_fair_value_through_profitor_loss_total",
            bs.columns,
        )
        self.assertEqual(len(bs), 3)

        cf = result["cashflow"]
        self.assertEqual(set(cf["symbol"]), {"MSFT"})
        self.assertEqual(len(cf), 2)

    def test_empty_symbols_returns_empty_dataframes(self):
        result = etl.extract_financials([])
        self.assertEqual(set(result.keys()), {"income_stmt", "balance_sheet", "cashflow"})
        self.assertTrue(all(df.empty for df in result.values()))


class TestLoadFinancials(unittest.TestCase):
    def test_ensure_schema_objects_creates_financial_tables(self):
        stmts: list[str] = []

        class FakeConn:
            def execute(self, stmt, params=None):
                stmts.append(str(stmt))

        etl._ensure_schema_objects(
            FakeConn(),
            schema="market_data",
            prices_table="prices_raw",
            actions_table="corporate_actions",
            info_table="info",
        )
        joined = "\n".join(stmts)
        for tbl in ("income_stmt", "balance_sheet", "cashflow"):
            self.assertIn(f'CREATE TABLE IF NOT EXISTS "market_data"."{tbl}"', joined)

    def test_syncs_new_columns_and_inserts_only_new_rows(self):
        executed_sql: list[str] = []
        to_sql_calls: list[tuple[str, pd.DataFrame]] = []

        class FakeResult:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

        class FakeConn:
            def __init__(self, existing_rows, existing_cols):
                self._existing_rows = existing_rows
                self._existing_cols = existing_cols

            def execute(self, stmt, params=None):
                sql = str(stmt)
                executed_sql.append(sql)
                if "FROM information_schema.columns" in sql:
                    return FakeResult([(c,) for c in self._existing_cols])
                if "SELECT symbol, date" in sql:
                    return FakeResult(self._existing_rows)
                return FakeResult([])

        long_col = "financial_assets_designatedas_fair_value_through_profitor_loss_total"
        truncated_col = etl._pg_ident_key(long_col)
        self.assertEqual(len(long_col), 68)
        self.assertEqual(len(truncated_col), 63)

        df = pd.DataFrame(
            {
                "symbol": ["MSFT", "MSFT", "VIST"],
                "date": [date(2024, 6, 30), date(2025, 6, 30), date(2024, 12, 31)],
                "total_assets": [411.0, 512.0, 3.2],
                "new_metric": [10.0, 20.0, np.nan],
                long_col: [np.nan, np.nan, 0.1],
            }
        )

        conn = FakeConn(
            existing_rows=[("MSFT", date(2024, 6, 30))],
            existing_cols=["symbol", "date", "total_assets", truncated_col],
        )

        def fake_to_sql(self, name, con, schema, if_exists, index, method, chunksize):
            to_sql_calls.append((name, self.copy()))

        with patch.object(pd.DataFrame, "to_sql", fake_to_sql):
            inserted = etl._insert_new_financial_rows(conn, df, "market_data", "balance_sheet")

        self.assertEqual(inserted, 2)
        self.assertEqual(len(to_sql_calls), 1)
        inserted_df = to_sql_calls[0][1]
        self.assertEqual(
            set(zip(inserted_df["symbol"], inserted_df["date"])),
            {("MSFT", date(2025, 6, 30)), ("VIST", date(2024, 12, 31))},
        )

        alter_stmts = [s for s in executed_sql if s.startswith("ALTER TABLE")]
        self.assertEqual(len(alter_stmts), 1)
        self.assertIn('"new_metric" DOUBLE PRECISION', alter_stmts[0])

    def test_load_financials_returns_zeros_for_empty_data(self):
        counts = etl.load_financials(
            {
                "income_stmt": pd.DataFrame(),
                "balance_sheet": pd.DataFrame(),
                "cashflow": pd.DataFrame(),
            }
        )
        self.assertEqual(counts, {"income_stmt": 0, "balance_sheet": 0, "cashflow": 0})


class TestRunEtlFinancialsIntegration(unittest.TestCase):
    def test_run_etl_extracts_and_loads_financials_when_prices_up_to_date(self):
        db_cfg = DBConfig(
            host="localhost",
            port=5432,
            name="finance",
            user="u",
            password="p",
            schema="market_data",
        )
        fake_financials = {
            "income_stmt": pd.DataFrame(
                {"symbol": ["MSFT"], "date": [date(2025, 6, 30)], "total_revenue": [245.0]}
            ),
            "balance_sheet": pd.DataFrame(
                {"symbol": ["MSFT"], "date": [date(2025, 6, 30)], "total_assets": [512.0]}
            ),
            "cashflow": pd.DataFrame(
                {"symbol": ["MSFT"], "date": [date(2025, 6, 30)], "operating_cash_flow": [118.0]}
            ),
        }

        with (
            patch("src.etl._get_existing_info_symbols", return_value={"MSFT", "SPY"}),
            patch(
                "src.etl._get_last_loaded_dates",
                return_value={"MSFT": date.today(), "SPY": date.today()},
            ),
            patch("src.etl.extract_financials", return_value=fake_financials) as mock_ext_fin,
            patch(
                "src.etl.load_financials",
                return_value={"income_stmt": 1, "balance_sheet": 1, "cashflow": 1},
            ) as mock_load_fin,
        ):
            counts = etl.run_etl(symbols=["MSFT", "SPY"], interval="1d", db_config=db_cfg)

        mock_ext_fin.assert_called_once_with(["MSFT", "SPY"])
        mock_load_fin.assert_called_once()
        self.assertEqual(
            counts,
            {
                "prices_raw": 0,
                "corporate_actions": 0,
                "info": 0,
                "income_stmt": 1,
                "balance_sheet": 1,
                "cashflow": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
