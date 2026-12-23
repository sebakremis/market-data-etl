'''
main.py

Main app for executing the complete pipe.
'''
import argparse

from etl import main as extraer
from preprocessing import main as transformar
from src.cat_modeling import main as modelar, get_parser as parser_modelado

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

def parse_cli():
    # Se reutiliza el parser de modelado que cubre todos los flags
    parser = argparse.ArgumentParser(
        parents=[parser_modelado()],
        description="Pipeline completo",
    )
    return parser.parse_args()

def main():
    args = parse_cli()

    # Cada fase recibe lo que necesita
    extraer(simbolo=args.simbolo, intervalo=args.intervalo)
    transformar(simbolo=args.simbolo, intervalo=args.intervalo)
    modelar(simbolo=args.simbolo,intervalo=args.intervalo, evaluar=args.evaluar)

if __name__ == "__main__":
    main()