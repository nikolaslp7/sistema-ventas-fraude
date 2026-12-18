"""Página de demostración (/demo) para mostrar el sistema en la sustentación.

Usa los mismos endpoints protegidos de la API; las claves se escriben en la página
y no se guardan en el servidor. /demo/metricas evalúa el modelo cargado sobre
data/test.csv (datos sintéticos) y devuelve la matriz de confusión real.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Demo"])

TEST_CSV = Path(__file__).resolve().parent.parent / "data" / "test.csv"

PAGINA_HTML = Path(__file__).resolve().parent.parent / "web" / "index.html"


@router.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def pagina_demo() -> HTMLResponse:
    if not PAGINA_HTML.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No existe web/index.html.")
    return HTMLResponse(PAGINA_HTML.read_text(encoding="utf-8"))


@router.get("/demo/metricas")
def metricas_demo(request: Request) -> dict:
    """Matriz de confusión del modelo cargado sobre data/test.csv (sintético)."""
    from app.main import FEATURE_COLUMNS, get_model_service, get_umbral_fraude  # noqa: PLC0415

    if not TEST_CSV.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No existe data/test.csv.")
    servicio = get_model_service(request)
    if not servicio.esta_cargado:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modelo no disponible.")
    df = pd.read_csv(TEST_CSV)
    proba = servicio._modelo.predict_proba(df[FEATURE_COLUMNS].to_numpy(dtype=float))[:, 1]
    umbral = get_umbral_fraude()
    pred = proba >= umbral
    real = df["es_fraude"].to_numpy(dtype=int) == 1
    vp = int((pred & real).sum())
    fn = int((~pred & real).sum())
    fp = int((pred & ~real).sum())
    vn = int((~pred & ~real).sum())
    return {
        "datos": "sintéticos (data/test.csv)",
        "umbral": umbral,
        "muestras": int(len(df)),
        "vp": vp,
        "fn": fn,
        "fp": fp,
        "vn": vn,
        "pct_fraudes_detectados": round(vp / (vp + fn) * 100, 2) if vp + fn else None,
        "pct_legitimos_bloqueados": round(fp / (fp + vn) * 100, 2) if fp + vn else None,
    }
