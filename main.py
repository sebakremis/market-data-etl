'''
main.py

Main app for executing the ETL pipeline.
'''

from src.etl import run_etl


tickers_watchlist = [
    'EWZ',
    'GOOG',
    'MELI',
    'MSFT',
    'MU',
    'NVDA',
    'ORCL',
    'SPY',
    'VIST'
]

def main():
    for ticker in tickers_watchlist:
        run_etl(symbol=ticker)


if __name__ == "__main__":
    main()