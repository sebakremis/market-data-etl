'''
src/cat_modeling.py

Entrenamiento de modelo de Clasificacion
'''
import pandas as pd
import numpy as np
import datetime as dt
from pathlib import Path
import argparse
from typing import Sequence

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.transform import categorizar_en_cuantiles
from src.config import carpeta_datos, intervalo_defecto
from src.cli import get_base_parser


def cargar_datos(
        simbolo:str,
        intervalo:str='1d',
        leer_cols_exclude:bool=False
)->tuple[pd.DataFrame, list[str]]:
    fichero_precios = Path(carpeta_datos) / f"{simbolo}/datos_depurados_{simbolo}_{intervalo}.parquet"
    try:
        df = pd.read_parquet(fichero_precios)
        if leer_cols_exclude:
            fichero_cols_exclude = Path(carpeta_datos) / "cols_exclude.csv"
            try:                
                df_cols_exclude = pd.read_csv(fichero_cols_exclude, header=None)
                cols_exclude = df_cols_exclude[0].to_list()
                return df, cols_exclude
            except Exception as e:
                print(f"Ocurrio un error al leer el fichero de columnas: {e}")

        return df, []
    except FileNotFoundError:
        print(f"Error: El archivo '{fichero_precios}' no existe en la ruta especificada.")
        return pd.DataFrame(), []
    
    except Exception as e:
        print(f"Ocurrió un error al leer el archivo Parquet: {e}")
        return pd.DataFrame(), []


def split_ultimo(
    df: pd.DataFrame, 
    label: str, 
    cols_excluded: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    '''
    Divide el DataFrame en conjuntos de entrenamiento y prueba basándose en la fecha más reciente.
    '''
    
    # Identificamos cuál es la fecha máxima en todo el dataset
    ultima_fecha = df.index.max()
    
    # Separamos mediante máscaras booleanas
    df_train = df[df.index < ultima_fecha]
    df_test = df[df.index == ultima_fecha]

    # Se descartan las columnas excluidas
    columnas_a_descartar = set(cols_excluded)
    cols_drop = [c for c in columnas_a_descartar if c in df.columns]

    X_train = df_train.drop(columns=cols_drop)
    y_train = df_train[label]
    
    X_test = df_test.drop(columns=cols_drop)
    y_test = df_test[label]
    
    return X_train, X_test, y_train, y_test


def evaluar_modelo_cat(
    model,
    X,
    y,
    cv_splits=5,
    random_state=42,
    run_permutation_importance=False,
    class_names=None,
):
    """Evalúa exhaustivamente un RandomForest multiclase mediante validación cruzada estratificada,

    desglose de métricas por clase, matrices de confusión y análisis de
    importancia de variables.

    Parámetros:
    -----------
    model : estimator
        Modelo RandomForestClassifier ya instanciado o preentrenado.
    X : pd.DataFrame o np.ndarray
        Matriz de características (features).
    y : pd.Series o np.ndarray
        Etiquetas de clase categóricas o multiclase.
    cv_splits : int, default=5
        Número de folds para la validación cruzada estratificada.
    random_state : int, default=42
        Semilla para reproducibilidad del particionado.
    run_permutation_importance : bool, default=True
        Calcula importancia por permutación sobre el conjunto completo.
    class_names : list, optional
        Nombres o etiquetas de las clases para reportes legibles.

    Retorna:
    --------
    dict
        Diccionario con métricas agregadas de CV, reporte por clase,
        matriz de confusión y DataFrames de importancia de variables.
    """
    feature_names = (
        X.columns.tolist()
        if hasattr(X, "columns")
        else [f"feature_{i}" for i in range(X.shape[1])]
    )
    if class_names is None:
        class_names = (
            [str(cls) for cls in np.unique(y)]
            if hasattr(model, "classes_") is False
            else [str(cls) for cls in model.classes_]
        )

    # 1. Validación Cruzada Estratificada Multimétrica
    skf = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=random_state
    )

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "log_loss": "neg_log_loss",
    }

    cv_results = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=skf,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    # Resumen de métricas de CV (media ± desviación estándar)
    cv_summary = {
        "CV Accuracy": f"{cv_results['test_accuracy'].mean():.4f} (± {cv_results['test_accuracy'].std():.4f})",
        "CV Balanced Accuracy": f"{cv_results['test_balanced_accuracy'].mean():.4f} (± {cv_results['test_balanced_accuracy'].std():.4f})",
        "CV F1 (Macro)": f"{cv_results['test_f1_macro'].mean():.4f} (± {cv_results['test_f1_macro'].std():.4f})",
        "CV F1 (Weighted)": f"{cv_results['test_f1_weighted'].mean():.4f} (± {cv_results['test_f1_weighted'].std():.4f})",
        "CV Log Loss": f"{-cv_results['test_log_loss'].mean():.4f} (± {cv_results['test_log_loss'].std():.4f})",
        "Train vs Test Accuracy Gap": f"{(cv_results['train_accuracy'].mean() - cv_results['test_accuracy'].mean()):.4f}",
    }

    # 2. Desempeño detallado y Matriz de Confusión
    # Asegura ajuste sobre los datos pasados si el estimador requiere cómputos directos
    #model.fit(X, y)
    y_pred = model.predict(X)

    # Reporte de clasificación estructurado por clase
    cls_report_dict = classification_report(
        y, y_pred, target_names=class_names, output_dict=True
    )
    df_cls_report = pd.DataFrame(cls_report_dict).transpose()

    # Matriz de confusión normalizada (por filas / valores verdaderos)
    cm_raw = confusion_matrix(y, y_pred)
    cm_norm = confusion_matrix(y, y_pred, normalize="true")
    df_cm = pd.DataFrame(
        cm_norm,
        index=[f"True: {c}" for c in class_names],
        columns=[f"Pred: {c}" for c in class_names],
    )

    # 3. Importancia de Variables (Feature Importance)
    # 3.1 MDI (Mean Decrease in Impurity) - nativo de RandomForest
    mdi_importances = model.feature_importances_
    df_importance = pd.DataFrame(
        {"feature": feature_names, "importance_mdi": mdi_importances}
    ).sort_values(by="importance_mdi", ascending=False)

    # 3.2 Permutation Feature Importance (más robusto frente a cardinalidad alta)
    df_perm_importance = None
    if run_permutation_importance:
        perm_result = permutation_importance(
            model,
            X,
            y,
            scoring="f1_macro",
            n_repeats=10,
            random_state=random_state,
            n_jobs=-1,
        )
        df_perm_importance = pd.DataFrame(
            {
                "feature": feature_names,
                "perm_importance_mean": perm_result.importances_mean,
                "perm_importance_std": perm_result.importances_std,
            }
        ).sort_values(by="perm_importance_mean", ascending=False)

    # 4. Salida en consola estructurada
    print("=" * 60)
    print("RESUMEN DE VALIDACIÓN CRUZADA ESTRATIFICADA")
    print("=" * 60)
    for metric, val in cv_summary.items():
        print(f"{metric:<30}: {val}")

    print("\n" + "=" * 60)
    print("REPORTE DE CLASIFICACIÓN DETALLADO (POR CLASE)")
    print("=" * 60)
    print(df_cls_report.round(4))

    print("\n" + "=" * 60)
    print("MATRIZ DE CONFUSIÓN (NORMALIZADA POR SOPORTE REAL)")
    print("=" * 60)
    print(df_cm.round(4))

    print("\n" + "=" * 60)
    print("RANKING DE VARIABLES - IMPORTANCIA POR IMPUREZA (MDI)")
    print("=" * 60)
    print(df_importance.head(20).to_string(index=False))

    if df_perm_importance is not None:
        print("\n" + "=" * 60)
        print("RANKING DE VARIABLES - IMPORTANCIA POR PERMUTACIÓN (F1-Macro)")
        print("=" * 60)
        print(df_perm_importance.head(20).to_string(index=False))

    return {
        "cv_summary": cv_summary,
        "cv_raw_results": cv_results,
        "classification_report": df_cls_report,
        "confusion_matrix_raw": cm_raw,
        "confusion_matrix_normalized": df_cm,
        "feature_importance_mdi": df_importance,
        "feature_importance_permutation": df_perm_importance,
    }

def registrar_evaluacion_excel(
    dict_evaluacion,
    nombre_modelo,
    simbolo,
    intervalo,
    ultima_fecha,
    ultimo_open,
    y_pred,
    filepath="historico_modelos_cat.xlsx",
):
    """Guarda o anexa los resultados de evaluar_modelo_cat y sus metadatos

    en un libro de Excel estructurado.
    """
    path = Path(carpeta_datos) / f"evaluacion_modelos/{filepath}"
    run_id = f"{simbolo}_{intervalo}_{nombre_modelo}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    # Asegurar que el directorio exista
    path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Aplanar métricas de validación cruzada y metadatos (Fila única)
    cv_summary = dict_evaluacion.get("cv_summary", {})
    fila_resumen = {
        "run_id": run_id,
        "timestamp_registro": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "simbolo": simbolo,
        "intervalo": intervalo,
        "nombre_modelo": nombre_modelo,
        "ultima_fecha": str(ultima_fecha),
        "ultimo_open": float(ultimo_open),
        "y_pred": str(y_pred),
        # Métricas escalares agregadas
        "cv_accuracy": cv_summary.get("CV Accuracy", np.nan),
        "cv_balanced_acc": cv_summary.get("CV Balanced Accuracy", np.nan),
        "cv_f1_macro": cv_summary.get("CV F1 (Macro)", np.nan),
        "cv_f1_weighted": cv_summary.get("CV F1 (Weighted)", np.nan),
        "cv_log_loss": cv_summary.get("CV Log Loss", np.nan),
        "train_test_gap": cv_summary.get("Train vs Test Accuracy Gap", np.nan),
    }
    df_nueva_fila = pd.DataFrame([fila_resumen])

    # 2. Preparar el DataFrame de Importancia de Features para anexar
    df_feat = dict_evaluacion.get("feature_importance_mdi")
    if df_feat is not None:
        df_feat = df_feat.copy()
        df_feat.insert(0, "run_id", run_id)
        df_feat.insert(1, "simbolo", simbolo)
        df_feat.insert(2, "nombre_modelo", nombre_modelo)

    # 3. Preparar el Classification Report para anexar
    df_report = dict_evaluacion.get("classification_report")
    if df_report is not None:
        df_report = df_report.copy().reset_index()
        df_report.rename(columns={"index": "clase_o_metrica"}, inplace=True)
        df_report.insert(0, "run_id", run_id)
        df_report.insert(1, "simbolo", simbolo)

    # 4. Escritura / Concatenación en Excel
    if not path.exists():
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df_nueva_fila.to_excel(
                writer, sheet_name="Registro_Modelos", index=False
            )
            if df_feat is not None:
                df_feat.to_excel(
                    writer, sheet_name="Log_Features", index=False
                )
            if df_report is not None:
                df_report.to_excel(
                    writer, sheet_name="Log_Clases", index=False
                )
    else:
        # Modo append conservando las hojas existentes
        with pd.ExcelWriter(
            path, engine="openpyxl", mode="a", if_sheet_exists="overlay"
        ) as writer:
            # Anexar a Hoja Principal
            try:
                hoja_existente = writer.sheets["Registro_Modelos"]
                start_row = hoja_existente.max_row
                df_nueva_fila.to_excel(
                    writer,
                    sheet_name="Registro_Modelos",
                    index=False,
                    header=False,
                    startrow=start_row,
                )
            except KeyError:
                df_nueva_fila.to_excel(
                    writer, sheet_name="Registro_Modelos", index=False
                )

            # Anexar a Log_Features
            if df_feat is not None:
                try:
                    hoja_feat = writer.sheets["Log_Features"]
                    start_row_feat = hoja_feat.max_row
                    df_feat.to_excel(
                        writer,
                        sheet_name="Log_Features",
                        index=False,
                        header=False,
                        startrow=start_row_feat,
                    )
                except KeyError:
                    df_feat.to_excel(
                        writer, sheet_name="Log_Features", index=False
                    )

            # Anexar a Log_Clases
            if df_report is not None:
                try:
                    hoja_report = writer.sheets["Log_Clases"]
                    start_row_rep = hoja_report.max_row
                    df_report.to_excel(
                        writer,
                        sheet_name="Log_Clases",
                        index=False,
                        header=False,
                        startrow=start_row_rep,
                    )
                except KeyError:
                    df_report.to_excel(
                        writer, sheet_name="Log_Clases", index=False
                    )

    print(f"Registro exitoso para run_id: {run_id} en '{path.name}'")


'''
Bloque principal

Ejecucion desde el terminal:
python -m src.cat_modeling

Para modelar un ticker diferente (Ej: NVDA):
python -m src.cat_modeling --simbolo NVDA

Para intervalo distinto a '1d' (Ej: 1wk):
python -m src.cat_modeling --intervalo 1wk

Para evaluar las metricas del modelo agregar: --evaluar
'''
def main(
        simbolo:str="SPY",
        intervalo:str=intervalo_defecto,
        evaluar:bool=False
):
    # Cargar fichero de precios
    df, cols_absolutas = cargar_datos(simbolo=simbolo, intervalo=intervalo, leer_cols_exclude=True)
    df_clean = df.drop(columns=cols_absolutas)
    posibles_labels = ['High_pct_diff_Open', 'Low_pct_diff_Open', 'Close_pct_diff_Open']

    # Modelo
    nombre_modelo = 'High'
    objetivo = f"{nombre_modelo}_pct_diff_Open"
    objetivo_cat = f"{objetivo}_cat"

    # Crear variable categorica
    df_clean, tabla_bins = categorizar_en_cuantiles(
        df_clean, 
        columna=objetivo, 
        num_cuantiles=3, 
        quitar_original=False
        )

    print(f"\n--- Rangos por Categoría para el ticker {simbolo} ---")
    print(tabla_bins)

    # Crear variable binaria: 1 si pertenece a la clase superior
    target_col_bin = 'target_bin'
    df_clean[target_col_bin] = (df_clean[objetivo_cat] ==3).astype(int)

    
    X_train, X_live, y_train, _ = split_ultimo(
        df=df_clean, 
        label=target_col_bin, 
        cols_excluded=posibles_labels+[objetivo_cat, target_col_bin]
        )

    # Inicializar y entrenar
    model = RandomForestClassifier(
        random_state=42,
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=30,
        min_samples_split= 50,
        max_samples= 0.3,
        max_features=0.25,
        class_weight='balanced'        
    )
    model.fit(X_train, y_train)

    # Realizar predicciones
    y_pred = model.predict(X_live)
    ultima_fecha = X_live.index.max()
    ultimo_open = df.loc[ultima_fecha, 'Open']

    print(f"Entrenamiento modelo {nombre_modelo} finalizado.")
    print(f"Categoria predicha para el {ultima_fecha.strftime("%Y-%m-%d")}: {y_pred[0]}")
    print(f"Ultimo Open: {ultimo_open}")

    # Evaluar modelo
    if evaluar:
        dict_evaluacion = evaluar_modelo_cat(model=model, X=X_train, y=y_train)
        registrar_evaluacion_excel(
            dict_evaluacion=dict_evaluacion,
            nombre_modelo=nombre_modelo,
            simbolo=simbolo,
            intervalo=intervalo,
            ultima_fecha=ultima_fecha,
            ultimo_open=ultimo_open,
            y_pred=y_pred
        )


def get_parser() -> argparse.ArgumentParser:
    """Parser que hereda los argumentos base y añade los propios de modelado."""
    # Se hereda con parents=[get_base_parser()]
    # add_help=False permite que este parser también pueda heredarse en main.py sin conflicto con -h
    parser = argparse.ArgumentParser(parents=[get_base_parser()], add_help=False)

    # Se añade solo el argumento propio de este módulo
    parser.add_argument(
        "--evaluar",
        action="store_true",
        help="Ejecuta la evaluación del modelo tras el entrenamiento",
    )
    return parser


def entrypoint_cat_modeling(argv: Sequence[str] | None = None):
    # Se crea un parser con ayuda (-h) habilitada usando get_parser() como padre
    parser = argparse.ArgumentParser(
        parents=[get_parser()],
        description="Módulo de Modelado Categórico",
    )

    args = parser.parse_args(argv)
    
    # Ejecutar la lógica central con los argumentos parseados
    return main(simbolo=args.simbolo, intervalo=args.intervalo, evaluar=args.evaluar)


if __name__ == '__main__':
    entrypoint_cat_modeling()
