#!/usr/bin/env python
"""Ejecuta los casos de prueba CP-001 a CP-019 (E08) contra la API desplegada.

Uso (desde la raíz del repositorio):
    python ejecutar_pruebas.py --url https://sistema-ventas-fraude.onrender.com \
        --key-op <clave operador> --key-rev <clave revisor> --ejecutor "Nombre Apellido"

Las claves también pueden venir de las variables API_KEY_OPERADOR y API_KEY_REVISOR.
Genera en la carpeta resultados/: resultados_pruebas.md, .json y .csv, y latencias.csv.

Reglas de honestidad del script:
- Solo registra lo que realmente observó en esta ejecución (fecha/hora incluidas).
- Donde NO existe una meta definida (CP-010 a CP-013) mide y registra el valor, pero NO
  dictamina aprobado/fallido: el estado es "EJECUTADO SIN META".
- Lo que no se puede provocar en el servicio desplegado (CP-014, CP-015) se respalda con
  las pruebas automáticas locales y así se indica.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

VALIDA = {
    "moneda": "USD", "monto": 45.5, "hora_dia": 14, "intentos_previos_1h": 0,
    "distancia_km": 3.2, "es_dispositivo_nuevo": 0, "pais_distinto": 0,
}
SOSPECHOSA = {
    "moneda": "USD", "monto": 4800, "hora_dia": 3, "intentos_previos_1h": 7,
    "distancia_km": 3500, "es_dispositivo_nuevo": 1, "pais_distinto": 1,
}
TARJETAS_DE_PRUEBA = {"4111111111111111", "4242424242424242", "5555555555554444", "378282246310005"}  # publicadas por las pasarelas
OBLIGATORIOS = ["monto", "hora_dia", "intentos_previos_1h", "distancia_km",
                "es_dispositivo_nuevo", "pais_distinto"]

APROBADO = "APROBADO"
FALLIDO = "FALLIDO"
SIN_META = "EJECUTADO SIN META"
CON_OBS = "APROBADO CON OBSERVACIONES"
NO_EJEC = "NO EJECUTABLE EN EL SERVICIO DESPLEGADO"
NO_REALIZADO = "NO EJECUTADO"


class Ctx:
    def __init__(self, url: str, key_op: str, key_rev: str, ejecutor: str, args):
        self.url = url.rstrip("/")
        self.key_op, self.key_rev, self.ejecutor = key_op, key_rev, ejecutor
        self.args = args
        self.client = httpx.Client(timeout=90.0)
        self.log: list[str] = []
        self.sello = datetime.now().strftime("%H%M%S")
        self.n = 0

    def ref(self, prefijo: str) -> str:
        self.n += 1
        return f"{prefijo}-{self.sello}-{self.n}"

    def req(self, metodo: str, ruta: str, key: str | None = None, cuerpo=None):
        h = {}
        if key is not None:
            h["X-API-Key"] = key
        t0 = time.perf_counter()
        try:
            r = self.client.request(metodo, self.url + ruta, headers=h, json=cuerpo)
        except httpx.HTTPError as exc:
            self.log.append(f"{metodo} {ruta} -> ERROR DE RED: {exc}")
            raise
        ms = (time.perf_counter() - t0) * 1000
        self.log.append(f"{metodo} {ruta} -> HTTP {r.status_code} ({ms:.0f} ms)")
        return r

    def post_tx(self, datos: dict, key: str | None = None):
        return self.req("POST", "/transacciones", key or self.key_op, datos)

    def contar_tx(self) -> int:
        total, off = 0, 0
        while True:
            r = self.req("GET", f"/transacciones?limit=500&offset={off}", self.key_op)
            lote = r.json()
            total += len(lote)
            if len(lote) < 500:
                return total
            off += 500


def pytest_k(expr: str):
    """Ejecuta pruebas automáticas locales filtradas; devuelve (ok, resumen)."""
    if not Path("tests/test_api.py").exists():
        return None, "No se encontró tests/test_api.py (ejecutar desde la raíz del repositorio)."
    cmd = [sys.executable, "-m", "pytest", "-q", "tests/test_api.py"]
    if expr:
        cmd += ["-k", expr]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception as exc:  # noqa: BLE001
        return None, f"No se pudo ejecutar pytest: {exc}"
    lineas = [x for x in p.stdout.strip().splitlines() if x.strip()]
    resumen = lineas[-1] if lineas else "sin salida"
    return p.returncode == 0, resumen


# ---------------------------------------------------------------- casos

def cp001(c: Ctx):
    ref = c.ref("CP001")
    r = c.post_tx({**VALIDA, "referencia_venta": ref})
    if r.status_code != 201:
        return FALLIDO, f"POST devolvió HTTP {r.status_code}, se esperaba 201."
    t = r.json()
    g = c.req("GET", f"/transacciones/{t['id']}", c.key_op)
    en_lista = any(x["id"] == t["id"] for x in c.req("GET", "/transacciones?limit=500", c.key_op).json())
    ok = g.status_code == 200 and g.json()["referencia_venta"] == ref and g.json()["monto"] == 45.5 and en_lista
    return (APROBADO if ok else FALLIDO,
            f"Transacción id={t['id']} creada (201), recuperada por id (HTTP {g.status_code}) y presente en el listado: {en_lista}.")


def cp002(c: Ctx):
    antes = c.contar_tx()
    malos = []
    for campo in OBLIGATORIOS:
        d = {k: v for k, v in VALIDA.items() if k != campo}
        r = c.post_tx(d)
        nombra = r.status_code == 422 and any(e.get("campo", "").endswith(campo) for e in r.json().get("errores", []))
        if not nombra:
            malos.append(f"{campo}: HTTP {r.status_code}")
    despues = c.contar_tx()
    ok = not malos and antes == despues
    return (APROBADO if ok else FALLIDO,
            f"Se omitió cada uno de los {len(OBLIGATORIOS)} campos obligatorios: HTTP 422 indicando el campo en todos los casos"
            f"{'' if not malos else ' EXCEPTO ' + '; '.join(malos)}. Transacciones antes/después: {antes}/{despues}.")


def cp003(c: Ctx):
    antes = c.contar_tx()
    casos = {
        "monto='abc'": {**VALIDA, "monto": "abc"},
        "hora_dia='14' (texto)": {**VALIDA, "hora_dia": "14"},
        "hora_dia=14.5": {**VALIDA, "hora_dia": 14.5},
        "intentos='x'": {**VALIDA, "intentos_previos_1h": "x"},
        "distancia='x'": {**VALIDA, "distancia_km": "x"},
        "es_dispositivo_nuevo='si'": {**VALIDA, "es_dispositivo_nuevo": "si"},
        "moneda='usd' (minúsculas)": {**VALIDA, "moneda": "usd"},
        "campo no permitido": {**VALIDA, "campo_extra": 1},
    }
    malos = [n for n, d in casos.items() if c.post_tx(d).status_code != 422]
    despues = c.contar_tx()
    ok = not malos and antes == despues
    return (APROBADO if ok else FALLIDO,
            f"{len(casos)} solicitudes con tipos no válidos: todas rechazadas con HTTP 422"
            f"{'' if not malos else ' EXCEPTO ' + ', '.join(malos)}. Transacciones antes/después: {antes}/{despues}.")


def cp004(c: Ctx):
    tabla = [
        ("monto", 0.01, 201), ("monto", 100000, 201), ("monto", 0, 422), ("monto", 100000.01, 422),
        ("hora_dia", 0, 201), ("hora_dia", 23, 201), ("hora_dia", -1, 422), ("hora_dia", 24, 422),
        ("intentos_previos_1h", 0, 201), ("intentos_previos_1h", 50, 201),
        ("intentos_previos_1h", -1, 422), ("intentos_previos_1h", 51, 422),
        ("distancia_km", 0, 201), ("distancia_km", 20000, 201),
        ("distancia_km", -1, 422), ("distancia_km", 20001, 422),
        ("es_dispositivo_nuevo", 1, 201), ("es_dispositivo_nuevo", 2, 422),
        ("pais_distinto", 1, 201), ("pais_distinto", 2, 422),
    ]
    malos = []
    for campo, valor, esperado in tabla:
        r = c.post_tx({**VALIDA, campo: valor, "referencia_venta": c.ref("CP004")})
        if r.status_code != esperado:
            malos.append(f"{campo}={valor}: HTTP {r.status_code} (esperado {esperado})")
    return (APROBADO if not malos else FALLIDO,
            f"{len(tabla)} valores límite y fuera de regla probados"
            f"{': todos con el resultado esperado.' if not malos else '. Diferencias: ' + '; '.join(malos)}")


def umbral_actual(c: Ctx):
    r = c.req("GET", "/demo/metricas")
    return r.json().get("umbral") if r.status_code == 200 else None


def cp005(c: Ctx):
    res = []
    umbral = umbral_actual(c)
    for nombre, datos in (("normal", VALIDA), ("sospechosa", SOSPECHOSA)):
        r = c.post_tx({**datos, "referencia_venta": c.ref("CP005")})
        if r.status_code != 201:
            return FALLIDO, f"POST ({nombre}) devolvió HTTP {r.status_code}."
        t = r.json()
        g = c.req("GET", f"/transacciones/{t['id']}", c.key_op).json()
        ok = (0.0 <= t["probabilidad_fraude"] <= 1.0 and t["modelo_version"] and t["umbral_usado"] is not None
              and g["probabilidad_fraude"] == t["probabilidad_fraude"] and g["estado"] == t["estado"]
              and (umbral is None or t["umbral_usado"] == umbral))
        res.append((nombre, ok, t["probabilidad_fraude"], t["modelo_version"], t["umbral_usado"]))
    ok = all(x[1] for x in res)
    det = "; ".join(f"{n}: prob={p}, modelo={m}, umbral={u}" for n, _, p, m, u in res)
    return (APROBADO if ok else FALLIDO,
            f"Cada transacción válida devolvió y guardó probabilidad (0 a 1), versión del modelo y umbral usado. {det}.")


def cp006(c: Ctx):
    r = c.post_tx({**SOSPECHOSA, "referencia_venta": c.ref("CP006")})
    if r.status_code != 201:
        return FALLIDO, f"POST devolvió HTTP {r.status_code}."
    t = r.json()
    al = [a for a in c.req("GET", "/alertas?limit=500", c.key_rev).json() if a["id"] == t["alerta_id"]]
    ok = (t["estado"] == "EN_REVISION_ALERTA" and t["es_fraude_predicho"] and t["alerta_id"] is not None
          and al and al[0]["estado_revision"] == "PENDIENTE" and al[0]["transaccion_id"] == t["id"]
          and al[0]["score_original"] == t["probabilidad_fraude"])
    return (APROBADO if ok else FALLIDO,
            f"Pago sospechoso id={t['id']}: estado={t['estado']}, probabilidad={t['probabilidad_fraude']}, "
            f"alerta_id={t['alerta_id']}, alerta en estado {al[0]['estado_revision'] if al else 'NO ENCONTRADA'}; no quedó aprobado.")


def cp007(c: Ctx):
    r = c.post_tx({**VALIDA, "referencia_venta": c.ref("CP007")})
    t = r.json()
    alertas = c.req("GET", "/alertas?limit=500", c.key_rev).json()
    sin_alerta = not any(a["transaccion_id"] == t["id"] for a in alertas)
    ok_api = r.status_code == 201 and t["estado"] == "APROBADO" and t["alerta_id"] is None and sin_alerta
    ok_local, resumen = pytest_k("umbral_exacto")
    det = (f"Pago normal id={t['id']}: estado={t['estado']}, probabilidad={t['probabilidad_fraude']}, sin alerta: {sin_alerta}. "
           f"Comportamiento exactamente en el umbral (prueba automática local test_umbral_exacto...): "
           f"{'PASÓ' if ok_local else 'NO CONFIRMADO' if ok_local is None else 'FALLÓ'} ({resumen}).")
    if not ok_api or ok_local is False:
        return FALLIDO, det
    return (APROBADO if ok_local else CON_OBS), det


def cp008(c: Ctx):
    r = c.post_tx({**VALIDA, "referencia_venta": c.ref("CP008")})
    t = r.json()
    lista = c.req("GET", "/transacciones?limit=500", c.key_op).json()
    mia = [x for x in lista if x["id"] == t["id"]]
    iguales = bool(mia) and all(mia[0][k] == t[k] for k in ("monto", "hora_dia", "probabilidad_fraude", "estado", "umbral_usado"))
    ap = c.req("GET", "/transacciones?estado=APROBADO&limit=500", c.key_op).json()
    rv = c.req("GET", "/transacciones?estado=EN_REVISION_ALERTA&limit=500", c.key_op).json()
    filtros = all(x["estado"] == "APROBADO" for x in ap) and all(x["estado"] == "EN_REVISION_ALERTA" for x in rv)
    nf = c.req("GET", "/transacciones/99999999", c.key_op).status_code
    ok = iguales and filtros and nf == 404
    return (APROBADO if ok else FALLIDO,
            f"La consulta coincide con lo registrado: {iguales}. Filtros por estado correctos (aprobadas={len(ap)}, en revisión={len(rv)}): {filtros}. "
            f"Consulta de id inexistente: HTTP {nf}.")


def cp009(c: Ctx):
    r = c.post_tx({**SOSPECHOSA, "referencia_venta": c.ref("CP009")})
    t = r.json()
    aid = t["alerta_id"]
    al = [a for a in c.req("GET", "/alertas?limit=500", c.key_rev).json() if a["id"] == aid]
    completa = bool(al) and all(al[0].get(k) is not None for k in
                                ("id", "transaccion_id", "score_original", "umbral_usado", "modelo_version", "estado_revision"))
    p = c.req("PATCH", f"/alertas/{aid}/revisar", c.key_rev,
              {"estado_revision": "CONFIRMADA_FRAUDE", "comentario_revision": "Prueba CP-009"})
    a2 = p.json() if p.status_code == 200 else {}
    ok_patch = (p.status_code == 200 and a2.get("estado_revision") == "CONFIRMADA_FRAUDE"
                and a2.get("score_original") == t["probabilidad_fraude"] and a2.get("revisado_por") == "revisor"
                and a2.get("revisado_en") is not None)
    inexistente = c.req("PATCH", "/alertas/99999999/revisar", c.key_rev, {"estado_revision": "DESCARTADA"}).status_code
    invalido = c.req("PATCH", f"/alertas/{aid}/revisar", c.key_rev, {"estado_revision": "OTRO"}).status_code
    ok = completa and ok_patch and inexistente == 404 and invalido == 422
    return (APROBADO if ok else FALLIDO,
            f"Alerta id={aid} con información completa: {completa}. Dictamen CONFIRMADA_FRAUDE registrado con revisor y fecha, score original preservado: {ok_patch}. "
            f"Alerta inexistente: HTTP {inexistente}. Estado de revisión inválido: HTTP {invalido}.")


def metricas(c: Ctx):
    r = c.req("GET", "/demo/metricas")
    if r.status_code != 200:
        return None
    return r.json()


def cp010(c: Ctx):
    m = metricas(c)
    if not m:
        return NO_REALIZADO, "No se pudo consultar /demo/metricas (¿está desplegada la rama con la demo?)."
    return SIN_META, (f"Conjunto: {m['datos']}, {m['muestras']} muestras, umbral {m['umbral']}. VP={m['vp']}, FN={m['fn']}. "
                      f"Fraudes detectados: {m['pct_fraudes_detectados']} %. Meta de detección: pendiente de definición (no se dictamina aprobado/fallido).")


def cp011(c: Ctx):
    m = metricas(c)
    if not m:
        return NO_REALIZADO, "No se pudo consultar /demo/metricas."
    return SIN_META, (f"Conjunto: {m['datos']}, umbral {m['umbral']}. FP={m['fp']}, VN={m['vn']}. "
                      f"Pagos legítimos marcados para revisión: {m['pct_legitimos_bloqueados']} %. Meta de falsos positivos: pendiente de definición.")


def cp012(c: Ctx):
    n = c.args.n_latencia
    for i in range(3):  # calentamiento: se descarta (arranque en frío)
        c.post_tx({**VALIDA, "referencia_venta": c.ref("CP012W")})
    tiempos = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = c.post_tx({**VALIDA, "referencia_venta": c.ref("CP012")})
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 201:
            tiempos.append(ms)
    if not tiempos:
        return FALLIDO, "Ninguna solicitud de latencia devolvió HTTP 201."
    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/latencias.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "ms"])
        for i, ms in enumerate(tiempos, 1):
            w.writerow([i, f"{ms:.1f}"])
    s = sorted(tiempos)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return SIN_META, (f"{len(tiempos)} solicitudes POST /transacciones secuenciales (se descartaron 3 de calentamiento), medidas desde el cliente "
                      f"(incluyen la red hacia el servicio): mínimo {s[0]:.0f} ms, promedio {statistics.mean(s):.0f} ms, mediana {statistics.median(s):.0f} ms, "
                      f"p95 {p95:.0f} ms, máximo {s[-1]:.0f} ms. Carga: 1 usuario secuencial. Meta de tiempo: pendiente de definición.")


def cp013(c: Ctx):
    n, gap = c.args.n_disp, c.args.intervalo
    ok = 0
    inicio = datetime.now()
    for i in range(n):
        try:
            r = c.req("GET", "/health")
            if r.status_code == 200 and r.json().get("status") == "ok":
                ok += 1
        except httpx.HTTPError:
            pass
        if i < n - 1:
            time.sleep(gap)
    dur = (datetime.now() - inicio).total_seconds()
    return SIN_META, (f"{ok} de {n} verificaciones de /health respondieron 'ok' ({ok / n * 100:.1f} %) en una ventana de {dur:.0f} s, una cada {gap} s. "
                      f"Ventana muy corta: NO representa la disponibilidad de un periodo real. Meta y periodo de observación: pendientes de definición.")


def cp014(c: Ctx):
    ok, resumen = pytest_k("fallo_modelo")
    return (NO_EJEC if ok else NO_REALIZADO if ok is None else FALLIDO), (
        "No se puede apagar el modelo en el servicio desplegado sin afectarlo. Se respalda con la prueba automática local "
        f"test_fallo_modelo_devuelve_503_sin_guardar_ni_aprobar: {'PASÓ' if ok else 'NO EJECUTADA' if ok is None else 'FALLÓ'} ({resumen}).")


def cp015(c: Ctx):
    ok, resumen = pytest_k("fallo_base_de_datos or health_db_error")
    return (NO_EJEC if ok else NO_REALIZADO if ok is None else FALLIDO), (
        "No se puede provocar una caída de la base de datos en el servicio desplegado. Se respalda con las pruebas automáticas locales "
        f"(fallo de base de datos y health con BD caída): {'PASARON' if ok else 'NO EJECUTADAS' if ok is None else 'FALLARON'} ({resumen}).")


def cp016(c: Ctx):
    checks = [
        ("GET /transacciones sin clave", c.req("GET", "/transacciones", None).status_code, 401),
        ("GET /transacciones con clave inválida", c.req("GET", "/transacciones", "clave-falsa").status_code, 401),
        ("GET /transacciones con clave de desarrollo (dev-local-operador)", c.req("GET", "/transacciones", "dev-local-operador").status_code, 401),
        ("POST /transacciones con clave de revisor", c.post_tx({**VALIDA}, c.key_rev).status_code, 403),
        ("GET /alertas con clave de operador", c.req("GET", "/alertas", c.key_op).status_code, 403),
        ("GET /alertas sin clave", c.req("GET", "/alertas", None).status_code, 401),
        ("GET /transacciones con clave de revisor (permitido)", c.req("GET", "/transacciones", c.key_rev).status_code, 200),
        ("GET /alertas con clave de revisor (permitido)", c.req("GET", "/alertas", c.key_rev).status_code, 200),
    ]
    malos = [f"{n}: HTTP {got} (esperado {exp})" for n, got, exp in checks if got != exp]
    return (APROBADO if not malos else FALLIDO,
            f"{len(checks)} accesos probados (sin clave, clave inválida, clave de desarrollo, rol incorrecto y roles permitidos)"
            f"{': todos con el resultado esperado.' if not malos else '. Diferencias: ' + '; '.join(malos)}")


def cp017(c: Ctx):
    t = c.post_tx({**SOSPECHOSA, "referencia_venta": c.ref("CP017")}).json()
    aid = t["alerta_id"]
    cuerpo = {"estado_revision": "DESCARTADA", "comentario_revision": "intento no autorizado"}
    op = c.req("PATCH", f"/alertas/{aid}/revisar", c.key_op, cuerpo).status_code
    sin = c.req("PATCH", f"/alertas/{aid}/revisar", None, cuerpo).status_code
    tid = t["id"]
    metodos = [c.req(m, f"/transacciones/{tid}", c.key_op, {"monto": 1} if m != "DELETE" else None).status_code
               for m in ("PUT", "PATCH", "DELETE")]
    sigue = [a for a in c.req("GET", "/alertas?limit=500", c.key_rev).json() if a["id"] == aid]
    intacta = bool(sigue) and sigue[0]["estado_revision"] == "PENDIENTE"
    tx = c.req("GET", f"/transacciones/{tid}", c.key_op).json()
    tx_intacta = tx["monto"] == t["monto"] and tx["estado"] == t["estado"] and tx["probabilidad_fraude"] == t["probabilidad_fraude"]
    # observación: ¿un revisor puede sobrescribir un dictamen ya emitido?
    c.req("PATCH", f"/alertas/{aid}/revisar", c.key_rev, {"estado_revision": "CONFIRMADA_FRAUDE"})
    r2 = c.req("PATCH", f"/alertas/{aid}/revisar", c.key_rev, {"estado_revision": "DESCARTADA"}).status_code
    sobre = r2 == 200
    ok = op == 403 and sin == 401 and all(m in (404, 405) for m in metodos) and intacta and tx_intacta
    det = (f"Operador dictaminando: HTTP {op}. Sin clave: HTTP {sin}. PUT/PATCH/DELETE sobre la transacción: HTTP {metodos} (no existen). "
           f"Alerta intacta tras los intentos: {intacta}. Transacción intacta: {tx_intacta}.")
    if not ok:
        return FALLIDO, det
    if sobre:
        return CON_OBS, det + (" OBSERVACIÓN: un revisor autorizado puede volver a dictaminar una alerta ya dictaminada y sobrescribir el dictamen anterior "
                               "(el score original sí se conserva); no hay historial de dictámenes.")
    return APROBADO, det


def cp018(c: Ctx):
    if not Path(".git").exists():
        return NO_REALIZADO, "Ejecutar desde la raíz del repositorio para revisar los archivos."
    try:
        archivos = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    except Exception as exc:  # noqa: BLE001
        return NO_REALIZADO, f"No se pudo listar los archivos del repositorio: {exc}"
    archivos = [a for a in archivos if a.strip()]
    prohibidos = [a for a in archivos if a == ".env" or a.endswith(".env") or a.endswith(".db") or a.endswith(".sqlite")]
    patron_tarjeta = re.compile(r"\b(?:\d[ -]?){13,19}\b")
    patron_cred = re.compile(r"(api[_-]?key|password|passwd|secret|token)\w*\s*[=:]\s*[\"'][^\"']{6,}[\"']", re.I)
    ext_texto = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".html", ".js", ".sh"}
    hallazgos, obs, obs_tarjeta = [], [], []
    for a in archivos:
        p = Path(a)
        if p.suffix.lower() not in ext_texto or not p.exists():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, linea in enumerate(txt.splitlines(), 1):
            if "ejecutar_pruebas.py" in a:
                continue
            m = patron_tarjeta.search(linea)
            if m and not re.search(r"\d{4}-\d{2}-\d{2}|version|\bseed|random_state|0\.\d{6,}", linea, re.I):
                digitos = re.sub(r"\D", "", m.group(0))
                if digitos in TARJETAS_DE_PRUEBA:
                    obs_tarjeta.append(f"{a}:{i}")
                else:
                    hallazgos.append(f"{a}:{i} posible número de tarjeta")
            if patron_cred.search(linea):
                (obs if "dev-local-" in linea else hallazgos).append(f"{a}:{i} credencial literal")
    cols_riesgo = []
    for a in archivos:
        if a.endswith(".csv") and Path(a).exists():
            cab = Path(a).read_text(encoding="utf-8", errors="ignore").splitlines()[0].lower()
            if re.search(r"tarjeta|card|cvv|pan\b|password|clave|dni", cab):
                cols_riesgo.append(a)
    sal = c.req("GET", "/health").text
    expuesto = any(k and k in sal for k in (c.key_op, c.key_rev))
    if prohibidos or hallazgos or cols_riesgo or expuesto:
        return FALLIDO, (f"Hallazgos: archivos sensibles versionados {prohibidos}; coincidencias {hallazgos[:10]}; CSV con columnas de riesgo {cols_riesgo}; "
                         f"claves expuestas en /health: {expuesto}.")
    det = (f"Se revisaron {len(archivos)} archivos versionados: sin archivos .env/.db versionados, sin números de tarjeta reales, sin columnas de tarjeta o credenciales en los CSV, "
           f"y /health no expone claves.")
    if obs or obs_tarjeta:
        extra = ""
        if obs:
            extra += (f" OBSERVACIÓN: {len(obs)} línea(s) con claves de DESARROLLO por defecto en el código ({', '.join(sorted(set(o.split(' ')[0] for o in obs)))}); "
                      "solo se aceptan si el servicio no está en producción (en el servicio desplegado se rechazaron: ver CP-016).")
        if obs_tarjeta:
            extra += (f" OBSERVACIÓN: {', '.join(obs_tarjeta)} usa un número de tarjeta de PRUEBA publicado por las pasarelas de pago (no es una tarjeta real) "
                      "para verificar que la API rechaza ese campo.")
        return CON_OBS, det + extra
    return APROBADO, det


CASOS = [
    ("CP-001", "La transacción queda registrada y es recuperable.", cp001, "F01"),
    ("CP-002", "Ninguna solicitud incompleta queda registrada.", cp002, "F02"),
    ("CP-003", "Ningún tipo no válido queda registrado.", cp003, "F02"),
    ("CP-004", "Se aceptan los valores permitidos y se rechazan los demás.", cp004, "F02"),
    ("CP-005", "Toda transacción válida queda evaluada y trazada.", cp005, "F03"),
    ("CP-006", "El posible fraude queda alertado y sin aprobación.", cp006, "F04"),
    ("CP-007", "No hay alertas indebidas y el límite se comporta como está definido.", cp007, "F04"),
    ("CP-008", "La consulta refleja fielmente lo almacenado.", cp008, "F05"),
    ("CP-009", "El revisor dispone de información completa y correcta.", cp009, "F06"),
    ("CP-010", "Se dispone del porcentaje de detección y su comparación con la meta.", cp010, None),
    ("CP-011", "Se conoce la afectación a pagos legítimos.", cp011, None),
    ("CP-012", "Se conoce el tiempo de respuesta bajo la carga definida.", cp012, None),
    ("CP-013", "Se conoce la disponibilidad del periodo observado.", cp013, None),
    ("CP-014", "El fallo no produce aprobaciones ni datos incompletos.", cp014, None),
    ("CP-015", "El sistema falla de forma controlada y se recupera.", cp015, None),
    ("CP-016", "Solo los usuarios autorizados acceden.", cp016, None),
    ("CP-017", "Los resultados permanecen íntegros.", cp017, None),
    ("CP-018", "No se hallan datos reales de tarjetas ni credenciales expuestas.", cp018, None),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="URL base de la API (ej. https://sistema-ventas-fraude.onrender.com)")
    ap.add_argument("--key-op", default=os.getenv("API_KEY_OPERADOR", ""))
    ap.add_argument("--key-rev", default=os.getenv("API_KEY_REVISOR", ""))
    ap.add_argument("--ejecutor", default="Pendiente de indicar")
    ap.add_argument("--n-latencia", type=int, default=20, dest="n_latencia")
    ap.add_argument("--n-disp", type=int, default=20, dest="n_disp")
    ap.add_argument("--intervalo", type=float, default=3.0)
    a = ap.parse_args()
    if not a.key_op or not a.key_rev:
        print("Faltan las claves: use --key-op y --key-rev (o las variables API_KEY_OPERADOR y API_KEY_REVISOR).")
        return 2

    c = Ctx(a.url, a.key_op, a.key_rev, a.ejecutor, a)
    inicio = datetime.now()
    print(f"Despertando el servicio (puede tardar hasta 1 minuto)... {a.url}")
    salud = None
    for intento in range(1, 16):  # hasta ~2.5 minutos mientras Render despierta el servicio
        try:
            h = c.req("GET", "/health")
            if h.status_code == 200:
                salud = h.json()
                break
            print(f"  intento {intento}: HTTP {h.status_code}, el servicio aún no está listo...")
        except Exception as exc:  # noqa: BLE001
            print(f"  intento {intento}: sin respuesta válida ({type(exc).__name__}), reintentando...")
        time.sleep(10)
    if salud is None:
        print("La API no respondió correctamente. Abra la URL /health en el navegador; si no muestra 'status: ok', revise el servicio en Render.")
        return 1
    print(f"Servicio: {salud}\n")

    resultados = []
    for cid, esperado, fn, func in CASOS:
        c.log = []
        t0 = datetime.now()
        try:
            estado, detalle = fn(c)
        except Exception as exc:  # noqa: BLE001
            estado, detalle = FALLIDO, f"Error durante la ejecución: {type(exc).__name__}: {exc}"
        resultados.append({
            "id": cid, "fecha_hora": t0.strftime("%d/%m/%Y %H:%M:%S"), "ejecutor": a.ejecutor,
            "esperado": esperado, "obtenido": detalle, "estado": estado, "funcionalidad": func,
            "evidencia": f"EV-{cid[3:]}", "solicitudes": c.log[:60],
        })
        print(f"{cid}  {estado:<40} {detalle[:110]}")

    # CP-019: cobertura de las seis funcionalidades
    por_f: dict[str, list[str]] = {}
    for r in resultados:
        if r["funcionalidad"]:
            por_f.setdefault(r["funcionalidad"], []).append(r["estado"])
    cobertura = {f: any(s in (APROBADO, CON_OBS) for s in por_f.get(f, [])) for f in ("F01", "F02", "F03", "F04", "F05", "F06")}
    ejec = all(por_f.get(f) for f in cobertura)
    estado19 = APROBADO if all(cobertura.values()) else (FALLIDO if ejec else NO_REALIZADO)
    resultados.append({
        "id": "CP-019", "fecha_hora": datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "ejecutor": a.ejecutor,
        "esperado": "Las seis funcionalidades tienen pruebas ejecutables.",
        "obtenido": "Cobertura por funcionalidad (con al menos un caso aprobado): " + ", ".join(f"{f}={'sí' if v else 'no'}" for f, v in cobertura.items()) + ".",
        "estado": estado19, "funcionalidad": None, "evidencia": "EV-019", "solicitudes": []})
    print(f"CP-019  {estado19:<40} {resultados[-1]['obtenido']}")

    ok_all, resumen_pytest = pytest_k("")
    fin = datetime.now()

    cuenta = lambda *ss: sum(1 for r in resultados if r["estado"] in ss)  # noqa: E731
    resumen = {
        "planificados": len(resultados), "aprobados": cuenta(APROBADO), "aprobados_con_observaciones": cuenta(CON_OBS),
        "fallidos": cuenta(FALLIDO), "ejecutados_sin_meta": cuenta(SIN_META), "no_ejecutables_en_desplegado": cuenta(NO_EJEC),
        "no_ejecutados": cuenta(NO_REALIZADO),
    }
    meta = {"url": a.url, "inicio": inicio.strftime("%d/%m/%Y %H:%M:%S"), "fin": fin.strftime("%d/%m/%Y %H:%M:%S"),
            "ejecutor": a.ejecutor, "salud": salud, "pruebas_automaticas_locales": resumen_pytest, "resumen": resumen}

    Path("resultados").mkdir(exist_ok=True)
    Path("resultados/resultados_pruebas.json").write_text(json.dumps({"meta": meta, "casos": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open("resultados/resultados_pruebas.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ID caso", "Fecha / hora", "Ejecutor", "Resultado esperado", "Resultado obtenido", "Estado", "Código de evidencia"])
        for r in resultados:
            w.writerow([r["id"], r["fecha_hora"], r["ejecutor"], r["esperado"], r["obtenido"], r["estado"], r["evidencia"]])
    md = [f"# Resultados de ejecución de pruebas\n",
          f"- Servicio: {a.url} (versión {salud.get('version')}, modelo {salud.get('modelo_version')})",
          f"- Periodo de ejecución: {meta['inicio']} a {meta['fin']}", f"- Ejecutor: {a.ejecutor}",
          f"- Pruebas automáticas locales (pytest): {resumen_pytest}", "",
          f"Resumen: {resumen}", "", "| ID | Fecha / hora | Esperado | Obtenido | Estado | Evidencia |", "|---|---|---|---|---|---|"]
    for r in resultados:
        md.append(f"| {r['id']} | {r['fecha_hora']} | {r['esperado']} | {r['obtenido'].replace('|', '/')} | {r['estado']} | {r['evidencia']} |")
    md += ["", "## Solicitudes registradas por caso (evidencia)"]
    for r in resultados:
        if r["solicitudes"]:
            md += ["", f"### {r['id']}", *[f"- {s}" for s in r["solicitudes"]]]
    Path("resultados/resultados_pruebas.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\nResumen: {resumen}")
    print(f"Pruebas automáticas locales: {resumen_pytest}")
    print("Archivos generados en la carpeta resultados/: resultados_pruebas.md, .json, .csv y latencias.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
