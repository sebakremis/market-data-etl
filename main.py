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
    inserted = run_etl(symbols=tickers_watchlist)
    print("ETL completed. Rows inserted:")
    for table, count in inserted.items():
        print(f"  - {table}: {count}")


if __name__ == "__main__":
    main()