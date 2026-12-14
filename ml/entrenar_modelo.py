"""Entrenamiento y evaluación del modelo Random Forest para detección de fraude."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ML_DIR = Path(__file__).resolve().parent

FEATURE_COLUMNS = [
    "monto",
    "hora_dia",
    "intentos_previos_1h",
    "distancia_km",
    "es_dispositivo_nuevo",
    "pais_distinto",
]
TARGET_COLUMN = "es_fraude"
MODELO_VERSION = "rf-v1.0.0"


def _obtener_umbral_default() -> float:
    valor = os.getenv("UMBRAL_FRAUDE", "0.50")
    try:
        umbral = float(valor)
    except ValueError as exc:
        raise ValueError(f"UMBRAL_FRAUDE inválido: {valor!r}") from exc
    if not 0.0 < umbral < 1.0:
        raise ValueError(f"UMBRAL_FRAUDE debe estar en (0.0, 1.0), recibido: {umbral}")
    return umbral


def entrenar_y_evaluar(
    train_path: Path = DATA_DIR / "train.csv",
    test_path: Path = DATA_DIR / "test.csv",
    output_path: Path = ML_DIR / "modelo_rf.joblib",
    umbral: float = 0.50,
) -> dict[str, float | int | str]:
    """Entrena el RandomForestClassifier, guarda el artefacto y evalúa en test."""
    if not 0.0 < umbral < 1.0:
        raise ValueError(f"El umbral debe estar estrictamente entre 0 y 1; recibido {umbral}.")

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"No se encontraron {train_path} o {test_path}. "
            "Ejecuta primero: python data/generar_datos.py"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, output_path)

    y_proba = clf.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= umbral).astype(int)

    vn, fp, fn, vp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    total_fraudes = int(vp + fn)
    total_legitimos = int(vn + fp)

    pct_fraudes_detectados = (vp / total_fraudes * 100.0) if total_fraudes > 0 else 0.0
    pct_legitimos_bloqueados = (fp / total_legitimos * 100.0) if total_legitimos > 0 else 0.0

    return {
        "modelo_version": MODELO_VERSION,
        "umbral": umbral,
        "ruta_modelo": str(output_path),
        "vp": int(vp),
        "fn": int(fn),
        "fp": int(fp),
        "vn": int(vn),
        "pct_fraudes_detectados": float(pct_fraudes_detectados),
        "pct_legitimos_bloqueados": float(pct_legitimos_bloqueados),
        "total_test": int(len(y_test)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena el modelo Random Forest de detección de fraude."
    )
    parser.add_argument(
        "--umbral",
        type=float,
        default=_obtener_umbral_default(),
        help="Umbral de probabilidad para clasificar fraude (default: 0.50 o UMBRAL_FRAUDE).",
    )
    args = parser.parse_args()

    try:
        resultados = entrenar_y_evaluar(umbral=args.umbral)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    print("=== Entrenamiento completado ===")
    print(f"Versión del modelo : {resultados['modelo_version']}")
    print(f"Modelo guardado en : {resultados['ruta_modelo']}")
    print(f"Umbral evaluado    : {resultados['umbral']:.2f}")
    print(f"Muestras en test   : {resultados['total_test']}")
    print("")
    print("=== Matriz de confusión (conjunto test) ===")
    print(f"  VP (Fraudes detectados correctamente)   : {resultados['vp']}")
    print(f"  FN (Fraudes no detectados / omitidos)   : {resultados['fn']}")
    print(f"  FP (Legítimos bloqueados / falsa alarma): {resultados['fp']}")
    print(f"  VN (Legítimos aprobados correctamente)  : {resultados['vn']}")
    print("")
    print("=== Métricas clave ===")
    print(f"  Porcentaje de fraudes detectados : {resultados['pct_fraudes_detectados']:.2f}%")
    print(f"  Porcentaje de legítimos bloqueados: {resultados['pct_legitimos_bloqueados']:.2f}%")


if __name__ == "__main__":
    main()
