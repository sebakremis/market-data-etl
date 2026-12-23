'''
src/extract.py

Module for the data ingestion
'''
import yfinance as yf
import pandas as pd
from typing import Optional


from src.config import get_settings
settings = get_settings()
DEFAULT_INTERVAL = settings.default_interval
DEFAULT_START_DATE = settings.default_start_date

def extract_prices(
        symbol:str='SPY',
        interval:str=DEFAULT_INTERVAL,
        start_date: str = DEFAULT_START_DATE,
        end_date: Optional[str] = None,
        byma_prices: bool = False
)->pd.DataFrame:
    if byma_prices:
        symbol+=('.ba')
    ticker = yf.Ticker(symbol)
    df = ticker.history(
        start=start_date,
        end=end_date,
        interval= interval,
        auto_adjust= True
    )
    unnecessary_cols = ['Dividends', 'Stock Splits', 'Capital Gains']
    drop_cols = [col for col in unnecessary_cols if col in df.columns]
    df.drop(drop_cols, axis=1, inplace=True)

    return df