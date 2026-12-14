"""Generador de dataset sintético etiquetado para detección de fraude en pagos.

Genera transacciones 100 % sintéticas (sin números de tarjeta, CVV, nombres ni
datos personales reales) con división estratificada en conjuntos de entrenamiento
y prueba.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent


def generar_dataset_sintetico(n_muestras: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético con variables de riesgo y etiqueta `es_fraude`."""
    if n_muestras < 50:
        raise ValueError("n_muestras debe ser al menos 50 para un split estratificado válido.")

    rng = np.random.default_rng(seed)

    # Mezcla de montos típicos y operaciones de ticket alto
    es_ticket_alto = rng.random(n_muestras) < 0.14
    monto = np.where(
        es_ticket_alto,
        rng.lognormal(mean=7.2, sigma=0.65, size=n_muestras),
        rng.lognormal(mean=4.2, sigma=0.85, size=n_muestras),
    )
    monto = np.clip(np.round(monto, 2), 1.50, 15000.00)

    # Distribución de hora del día (0..23) con mayor actividad comercial diurna
    pesos_hora = np.array(
        [
            0.025, 0.020, 0.018, 0.018, 0.020, 0.024,
            0.032, 0.042, 0.052, 0.058, 0.062, 0.064,
            0.065, 0.063, 0.060, 0.058, 0.056, 0.054,
            0.052, 0.048, 0.042, 0.035, 0.028, 0.024,
        ],
        dtype=float,
    )
    pesos_hora /= pesos_hora.sum()
    hora_dia = rng.choice(np.arange(24), size=n_muestras, p=pesos_hora)

    # Intentos recientes (0..25), mayoría 0-2 con cola larga
    intentos_previos_1h = np.clip(rng.poisson(lam=0.85, size=n_muestras), 0, 25)
    rafaga_mask = rng.random(n_muestras) < 0.08
    intentos_previos_1h = np.where(
        rafaga_mask,
        np.clip(rng.integers(3, 15, size=n_muestras), 0, 25),
        intentos_previos_1h,
    )

    # Distancia respecto a la ubicación habitual en km (0..10000)
    distancia_km = np.where(
        rng.random(n_muestras) < 0.80,
        rng.exponential(scale=18.0, size=n_muestras),
        rng.exponential(scale=950.0, size=n_muestras) + 120.0,
    )
    distancia_km = np.clip(np.round(distancia_km, 2), 0.0, 10000.0)

    es_dispositivo_nuevo = (rng.random(n_muestras) < 0.24).astype(int)
    pais_distinto = (
        rng.random(n_muestras) < np.where(distancia_km > 350.0, 0.55, 0.04)
    ).astype(int)

    # Señal de riesgo con interacciones no lineales y ruido para evitar separación trivial
    madrugada = np.isin(hora_dia, [0, 1, 2, 3, 4, 5, 23]).astype(float)
    logit = (
        -4.25
        + 0.00055 * monto
        + 1.05 * (monto > 1200.0).astype(float)
        + 1.15 * madrugada
        + 0.55 * intentos_previos_1h
        + 0.0014 * distancia_km
        + 1.35 * es_dispositivo_nuevo
        + 1.55 * pais_distinto
        + 1.25 * (es_dispositivo_nuevo * pais_distinto)
        + 0.90 * ((intentos_previos_1h >= 3) & (monto > 500.0)).astype(float)
        + rng.normal(loc=0.0, scale=0.65, size=n_muestras)
    )
    probabilidad_real = 1.0 / (1.0 + np.exp(-logit))
    es_fraude = (rng.random(n_muestras) < probabilidad_real).astype(int)

    return pd.DataFrame(
        {
            "monto": monto,
            "hora_dia": hora_dia.astype(int),
            "intentos_previos_1h": intentos_previos_1h.astype(int),
            "distancia_km": distancia_km,
            "es_dispositivo_nuevo": es_dispositivo_nuevo,
            "pais_distinto": pais_distinto,
            "es_fraude": es_fraude,
        }
    )


def guardar_splits(
    df: pd.DataFrame,
    output_dir: Path = DATA_DIR,
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[Path, Path, Path]:
    """Guarda el dataset completo y los splits estratificados train/test en CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["es_fraude"],
    )

    ruta_total = output_dir / "transacciones_sinteticas.csv"
    ruta_train = output_dir / "train.csv"
    ruta_test = output_dir / "test.csv"

    df.to_csv(ruta_total, index=False)
    train_df.to_csv(ruta_train, index=False)
    test_df.to_csv(ruta_test, index=False)

    return ruta_total, ruta_train, ruta_test


def _resumen_clases(nombre: str, df: pd.DataFrame) -> str:
    total = len(df)
    fraudes = int(df["es_fraude"].sum())
    legitimos = total - fraudes
    pct = (fraudes / total * 100.0) if total else 0.0
    return (
        f"  - {nombre:<6}: {total:>5} filas | "
        f"legítimos={legitimos:>5}, fraudes={fraudes:>4} ({pct:.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera un dataset sintético de pagos con split estratificado."
    )
    parser.add_argument(
        "--n-muestras",
        type=int,
        default=5000,
        help="Número total de transacciones sintéticas a generar (default: 5000).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Proporción destinada al conjunto de prueba (default: 0.20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria reproducible (default: 42).",
    )
    args = parser.parse_args()

    if not 0.05 <= args.test_size <= 0.50:
        raise ValueError("--test-size debe estar entre 0.05 y 0.50.")

    df = generar_dataset_sintetico(n_muestras=args.n_muestras, seed=args.seed)
    ruta_total, ruta_train, ruta_test = guardar_splits(
        df, output_dir=DATA_DIR, test_size=args.test_size, seed=args.seed
    )

    train_df = pd.read_csv(ruta_train)
    test_df = pd.read_csv(ruta_test)

    print("Dataset sintético generado exitosamente:")
    print(_resumen_clases("Total", df))
    print(_resumen_clases("Train", train_df))
    print(_resumen_clases("Test", test_df))
    print("Archivos guardados:")
    print(f"  - {ruta_total}")
    print(f"  - {ruta_train}")
    print(f"  - {ruta_test}")


if __name__ == "__main__":
    main()
