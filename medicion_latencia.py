"""Script para medir latencia de POST /transacciones en milisegundos.

Separa explícitamente la primera petición tras inactividad de las N-1
peticiones posteriores para evitar sesgos por arranque en frío o conexiones.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import httpx


def _percentil(valores_ordenados: list[float], p: float) -> float:
    if not valores_ordenados:
        return 0.0
    if len(valores_ordenados) == 1:
        return valores_ordenados[0]
    k = (len(valores_ordenados) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(valores_ordenados) - 1)
    if f == c:
        return valores_ordenados[f]
    return valores_ordenados[f] + (valores_ordenados[c] - valores_ordenados[f]) * (k - f)


def medir_latencia(
    url: str,
    n: int,
    api_key: str,
    timeout: float,
) -> int:
    if n < 2:
        raise ValueError("--n debe ser al menos 2 para separar la primera petición del resto.")

    endpoint = f"{url.rstrip('/')}/transacciones"
    headers = {"X-API-Key": api_key}

    latencias_ms: list[float] = []
    exitos = 0
    errores = 0
    primer_status: int | None = None

    with httpx.Client(timeout=timeout) as client:
        for idx in range(n):
            es_riesgosa = idx % 4 == 0
            payload = {
                "referencia_venta": f"LAT-{idx + 1:04d}",
                "moneda": "USD",
                "monto": 3200.0 if es_riesgosa else 68.5,
                "hora_dia": 2 if es_riesgosa else 15,
                "intentos_previos_1h": 5 if es_riesgosa else 0,
                "distancia_km": 1800.0 if es_riesgosa else 4.5,
                "es_dispositivo_nuevo": 1 if es_riesgosa else 0,
                "pais_distinto": 1 if es_riesgosa else 0,
            }

            inicio = time.perf_counter()
            try:
                resp = client.post(endpoint, json=payload, headers=headers)
                transcurrido_ms = (time.perf_counter() - inicio) * 1000.0
                latencias_ms.append(transcurrido_ms)
                if idx == 0:
                    primer_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    exitos += 1
                else:
                    errores += 1
                    print(
                        f"[Petición #{idx + 1}] HTTP {resp.status_code}: {resp.text[:160]}",
                        file=sys.stderr,
                    )
            except httpx.HTTPError as exc:
                transcurrido_ms = (time.perf_counter() - inicio) * 1000.0
                latencias_ms.append(transcurrido_ms)
                errores += 1
                print(f"[Petición #{idx + 1}] Error HTTP: {exc}", file=sys.stderr)

    primera_ms = latencias_ms[0]
    siguientes = sorted(latencias_ms[1:])

    print("=== Medición de latencia POST /transacciones ===")
    print(f"Endpoint                  : {endpoint}")
    print(f"Total de peticiones       : {n} (exitosas={exitos}, errores={errores})")
    print("")
    print("--- Primera petición tras inactividad (excluida de resumen) ---")
    print(f"  Latencia #1             : {primera_ms:.2f} ms (HTTP {primer_status})")
    print("")
    print(f"--- Resumen de las {len(siguientes)} peticiones posteriores ---")
    print(f"  Mínima                  : {min(siguientes):.2f} ms")
    print(f"  Promedio                : {statistics.mean(siguientes):.2f} ms")
    print(f"  Mediana (p50)           : {statistics.median(siguientes):.2f} ms")
    print(f"  Percentil 95 (p95)      : {_percentil(siguientes, 95):.2f} ms")
    print(f"  Percentil 99 (p99)      : {_percentil(siguientes, 99):.2f} ms")
    print(f"  Máxima                  : {max(siguientes):.2f} ms")

    return 0 if errores == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mide latencia de POST /transacciones en ms."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("API_URL", "http://127.0.0.1:8000"),
        help="URL base de la API (default: http://127.0.0.1:8000 o API_URL).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=20,
        help="Número total de peticiones a enviar, mínimo 2 (default: 20).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("API_KEY_OPERADOR", "dev-local-operador"),
        help="Clave X-API-Key con rol operador.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Timeout por petición en segundos (default: 15.0).",
    )
    args = parser.parse_args()

    try:
        codigo = medir_latencia(
            url=args.url,
            n=args.n,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    sys.exit(codigo)


if __name__ == "__main__":
    main()
