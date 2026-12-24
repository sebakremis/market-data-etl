'''
src/preprocessing.py

Module for the preprocessing phase. 
Includes statistical transformations and feature engineering.

'''
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Sequence
from sqlalchemy import text

from sklearn.preprocessing import PowerTransformer

from src.etl import get_engine
from src.config import DBConfig, get_settings
settings = get_settings()
DATA_LAKE_DIR = settings.data_lake_dir
DEFAULT_INTERVAL = settings.default_interval

# File management

def retrieve_prices(
    symbol: str,
    interval: str = DEFAULT_INTERVAL,
    view_name: str = "prices_adjusted",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_raw_cols: bool = False,
    db_config: Optional[DBConfig] = None,
) -> pd.DataFrame:
    """Retrieve adjusted OHLCV prices for a symbol from the prices_adjusted view."""
    cfg = db_config or settings.db
    engine = get_engine(cfg)
    schema = cfg.schema

    if include_raw_cols:
        cols = "date, open, high, low, close, volume, close_raw, volume_raw, dividends, stock_splits, capital_gains"
    else:
        cols = "date, open, high, low, close, volume"

    conditions = ["symbol = :symbol", "interval = :interval"]
    params = {"symbol": symbol.upper(), "interval": interval}

    if start_date is not None:
        conditions.append("date >= :start_date")
        params["start_date"] = start_date
    if end_date is not None:
        conditions.append("date <= :end_date")
        params["end_date"] = end_date

    where_clause = " AND ".join(conditions)

    query = text(
        f"""
        SELECT {cols}
        FROM "{schema}"."{view_name}"
        WHERE {where_clause}
        ORDER BY date ASC
        """
    )

    with engine.connect() as conn:
        df = pd.read_sql_query(
            query,
            conn,
            params=params,
            parse_dates=["date"],
        )

    engine.dispose()
    return df


def save_clean_data(
        df:pd.DataFrame,
        symbol:str,
        interval:str
        ):
    file = Path(DATA_LAKE_DIR) / f'{symbol} /{symbol}_{interval}_clean.parquet'
    file.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(file)
    print(f'Clean data file saved in {Path(file)}')


# Feature Engineering

def calcular_medias_moviles(
        df:pd.DataFrame,
        columna: str,
        periodos: List[int],
        min_periodos: int | None = None
)->pd.DataFrame:
    '''
    Calcula la media movil simple (SMA) de una columna para multiples ventanas
    '''
    serie_origen = df[columna]

    # Genera todas las series en un diccionario en memoria
    nuevas_columnas = {
        f"{columna}_sma{p}": serie_origen.rolling(
            window=p, min_periods=min_periodos
        ).mean()
        for p in periodos
    }

    # Concatena el bloque completo al DataFrame original de una sola vez
    return pd.concat([df, pd.DataFrame(nuevas_columnas, index=df.index)], axis=1)

def calcular_extremos(
        df:pd.DataFrame,
        columna:str,
        periodo:int=20,
        min_periodos: int | None = None
)-> pd.DataFrame:
    '''
    Calcula los valores maximos y minimos en el periodo especificado.
    '''
    serie_origen = df[columna]
    nuevas_columnas = {
        f"{columna}_max{periodo}": serie_origen.rolling(
            window=periodo, min_periods=min_periodos
        ).max(),
        f"{columna}_min{periodo}": serie_origen.rolling(
                    window=periodo, min_periods=min_periodos
                ).min()
    }
    return pd.concat([df, pd.DataFrame(nuevas_columnas, index=df.index)], axis=1)


def aplicar_lag(
        df:pd.DataFrame,
        columnas:List[str],
        lag: int=1,
        quitar_original:bool=False
) ->pd.DataFrame:
    '''
    Aplica un desfase temporal (.shift) sobre las columnas indicadas.
    Opcionalmente elimina las versiones sin lag.
    '''
    bloque_lag = df[columnas].shift(lag)
    bloque_lag.columns = [f"{col}_lag{lag}" for col in columnas]

    # Si se descartan las columnas originales, se quitan antes de concatenar
    df_base = df.drop(columns=columnas) if quitar_original else df

    return pd.concat([df_base, bloque_lag], axis=1)


def calcular_variaciones_pct(
    df: pd.DataFrame,
    col_base: str,
    cols_target: List[str],
    lag_base: int = 0,
) -> pd.DataFrame:
    '''
    Calcula la diferencia porcentual de múltiples columnas target
    respecto a una única columna base mediante broadcasting vectorial.
    '''
    # Desplazar la serie base
    base = df[col_base].shift(lag_base)

    # Operación matricial: targets - base / base
    sub_df = df[cols_target]

    pct_diffs = (
        sub_df.sub(base, axis=0)
        .div(base, axis=0)
        .replace([np.inf, -np.inf], np.nan) # reemplaza inf/-inf generados por eventuales ceros en la base
    )

    # Renombrar columnas
    pct_diffs.columns = [f"{col}_pct_diff_{col_base}" for col in cols_target]

    # Concatenar nuevas columnas
    return pd.concat([df, pct_diffs], axis=1)


def calcular_varianza(
        df:pd.DataFrame,
        col:str,
        periodo:int=20,
        min_periodos: int | None = None
)->pd.DataFrame:
    serie_origen = df[col]
    nueva_columna = {
        f"{col}_var{periodo}": serie_origen.rolling(
            window= periodo, min_periods= min_periodos
        ).var()
    }
    return pd.concat([df, pd.DataFrame(nueva_columna, index=df.index)], axis=1)


# Transformaciones

def transformar_log(df: pd.DataFrame, cols: list, calculation_1p: bool = False) -> pd.DataFrame:
    """
    Aplica la transformación logarítmica a las columnas especificadas del DataFrame.
    Se crea una nueva columna con el sufijo '_log' o '_log1p' y se elimina la columna original.
    """
    # Creamos una copia para no alterar el DataFrame original accidentalmente
    df_out = df.copy()
    
    # Se define la función y el sufijo
    if calculation_1p:
        funcion_log = np.log1p
        sufijo = '_log1p'
    else:
        funcion_log = np.log
        sufijo = '_log'
        
    # Se aplica la función y elimina la columna original
    for col in cols:
        df_out[f'{col}{sufijo}'] = funcion_log(df_out[col])
        df_out.drop(col, axis=1, inplace=True)
        
    return df_out


def transformar_yeo(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Aplica la transformación de Yeo-Johnson a las columnas especificadas del DataFrame.
    Se crea una nueva columna con el sufijo '_yeo' y se elimina la columna original.
    """
    df_out = df.copy()

    # Inicializar el PowerTransformer
    pt = PowerTransformer(method='yeo-johnson', standardize=True)

    # Se aplica la función y elimina la columna original
    for col in cols:
        df_out[f'{col}_yeo'] = pt.fit_transform(df_out[[col]])
        df_out.drop(col, axis=1, inplace=True)
        
    return df_out


def categorizar_en_cuantiles(
    df: pd.DataFrame,
    columna: str,
    num_cuantiles: int = 5,
    quitar_original: bool = True,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Transforma una columna continua en cuantiles globales.

    Parámetros:
    - df: DataFrame con los datos.
    - columna: Nombre de la columna continua a transformar.
    - num_cuantiles: Cantidad de cuantiles solicitados.
    - quitar_original: Si se elimina la columna original tras crear los cuantiles.

    Retorna:
    - (df_out, df_bins): Tupla con el nuevo DataFrame y un DataFrame con los
      límites inferiores y superiores de cada cuantil generado. Si no fue posible
      calcular los cuantiles, df_bins será None.
    """
    df_out = df.copy()
    nueva_columna = f"{columna}_cat"

    serie = df_out[columna]
    valid_count = serie.count()
    df_bins = None

    # Verificación de datos suficientes y varianza
    if valid_count < num_cuantiles or serie.nunique() < 2:
        df_out[nueva_columna] = np.nan
    else:
        try:
            # retbins=True devuelve la serie categórica y el array con los bordes
            cuantiles, bins = pd.qcut(
                serie,
                q=num_cuantiles,
                labels=False,
                duplicates="drop",
                retbins=True,
            )

            # Sumar 1 para etiquetar de 1 a N
            df_out[nueva_columna] = cuantiles + 1

            # Construir tabla de límites por categoría
            # len(bins) - 1 corresponde al número real de cuantiles formados
            num_categorias_creadas = len(bins) - 1
            df_bins = pd.DataFrame(
                {
                    "categoria": range(1, num_categorias_creadas + 1),
                    "lim_inferior": bins[:-1],
                    "lim_superior": bins[1:],
                }
            )

        except ValueError:
            df_out[nueva_columna] = np.nan

    # Convertir a tipo 'category'
    df_out[nueva_columna] = df_out[nueva_columna].astype("category")

    # Eliminar columna original si corresponde
    if quitar_original:
        df_out = df_out.drop(columns=[columna])

    return df_out, df_bins

# Execute the preprocess phase

def run_preprocess(
        symbol:str,
        interval:str="1d"
):
    # Cargar fichero de precios    
    df = retrieve_prices(symbol=symbol, interval=interval)

    # Feature Engineering

    # Columnas lag1 para evitar lookahead bias
    columnas_lag = ['Close', 'Volume', 'High', 'Low']

    df = df.pipe(
        lambda d: aplicar_lag(
            d,
            columnas=columnas_lag,
            lag=1,
            quitar_original=False
        )
    )

    # Calcular medias moviles [Media Corta, Media Larga]
    periodos_ma = [20,50]
    columna_sma = 'Close_lag1' # Precios Close lag1 para evitar Lookahead Bias
    col_sma_corta = f"{columna_sma}_sma{periodos_ma[0]}"
    col_sma_larga = f"{columna_sma}_sma{periodos_ma[1]}"
    
    df = df.pipe(
            lambda d: calcular_medias_moviles(
                d, columna= columna_sma, periodos=periodos_ma
            )
    )

    # Volumen promedio
    periodo_volumen = 20
    col_volumen = "Volume_lag1"
    col_volumen_sma = f"{col_volumen}_sma{periodo_volumen}"

    df = df.pipe(
            lambda d: calcular_medias_moviles(
                d, columna=col_volumen, periodos=[periodo_volumen]
            )
        )

    # Calcular cierres maximos y minimos con lag de 1 dia
    columna = 'Close_lag1'
    periodo = 20
    columnas_extremos = [f"{columna}_max{periodo}", f"{columna}_min{periodo}"]
    df = df.pipe(
            lambda d: calcular_extremos(
                d,
                columna= columna,
                periodo=periodo
            )
        )

    # Capturar columnas absolutas
    cols_absolutas = [col for col in df.columns]

    # Calcular columnas relativas: variaciones porcentuales

    # Diferencia entre medias
    df = df.pipe(
                lambda d: calcular_variaciones_pct(
                    d,
                    col_base=col_sma_larga,
                    cols_target=[col_sma_corta],
                    lag_base=0, 
                )
            )

    # Spread: diferencia entre H y L con lag1
    df = df.pipe(
                lambda d: calcular_variaciones_pct(
                    d,
                    col_base= 'Low_lag1',
                    cols_target=['High_lag1'],
                    lag_base=0, 
                )
            )


    # Volumen: tasa de cambio porcentual respecto a su promedio
    df = df.pipe(
            lambda d: calcular_variaciones_pct(
                d,
                col_base=col_volumen_sma,
                cols_target=[col_volumen],
                lag_base=1,  # Base: SMA calculada hasta t-2
            )
        )


    # Transformar columnas a diferencias porcentuales con respecto a Open del mismo dia
    columnas_diff_open = columnas_extremos + [
        'High', 'Low', 'Close', 'High_lag1', 'Close_lag1', col_sma_larga
        ] # High, Low y Close sin lag para posibles labels / con lag para predictores

    df = df.pipe(
        lambda d: calcular_variaciones_pct(
            d,
            col_base='Open',
            cols_target=columnas_diff_open,
            lag_base=0,
        )
    )

    # Obtener rendimiento y varianza diaria con lag: Cierre en t-1 vs Cierre en t-2
    df = df.pipe(
                lambda d: calcular_variaciones_pct(
                    d,
                    col_base='Close',
                    cols_target=['Close_lag1'],
                    lag_base=2,
                )
            )

    df = df.pipe(
        lambda d: calcular_varianza(
            d,
            col='Close_lag1_pct_diff_Close',
            periodo=20,
        )
    )

    # Renombrar columnas: Nombre viejo => Nombre nuevo
    renombrar_columnas = {
        'Close_lag1_pct_diff_Close' : 'Daily_return_lag1',
        'Close_lag1_pct_diff_Close_var20' : 'Daily_return_lag1_var20',
        'High_lag1_pct_diff_Low_lag1' : 'HL_spread_lag1',
        f'{col_sma_corta}_pct_diff_{col_sma_larga}' : f'{col_sma_corta}_pct_diff_sma{periodos_ma[1]}',
        f'Volume_lag1_pct_diff_Volume_lag1_sma{periodo_volumen}' : f'Volume_lag1_pct_diff_sma{periodo_volumen}'
    } 
    df = df.rename(columns=renombrar_columnas)



    # Transformar variables asimetricas
    columnas_log = ['Daily_return_lag1_var20', 'HL_spread_lag1']
    columnas_yeo = ['Close_lag1_max20_pct_diff_Open', 'High_lag1_pct_diff_Open']
    df = transformar_log(df, cols=columnas_log)
    df = transformar_yeo(df, cols=columnas_yeo)

    # Eliminar valores missings iniciales
    df = df.dropna()

    # Drop absolute columns
    df = df.drop(columns=cols_absolutas)

    df.info()
    save_clean_data(
        df=df, 
        symbol=symbol, 
        interval=interval
        )