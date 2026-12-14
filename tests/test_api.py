"""Pruebas automatizadas con pytest para la API antifraude."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import (  # noqa: E402
    AlertaORM,
    Base,
    ModelInferenceError,
    ModelService,
    TransaccionORM,
    app,
    create_db_engine,
    get_db,
    get_model_path,
    get_model_service,
)

TEST_OPERADOR_KEY = "test-key-operador-123"
TEST_REVISOR_KEY = "test-key-revisor-456"

PAYLOAD_BAJO_RIESGO = {
    "referencia_venta": "ORD-1001",
    "moneda": "USD",
    "monto": 45.50,
    "hora_dia": 14,
    "intentos_previos_1h": 0,
    "distancia_km": 3.2,
    "es_dispositivo_nuevo": 0,
    "pais_distinto": 0,
}

PAYLOAD_ALTO_RIESGO = {
    "referencia_venta": "ORD-9999",
    "moneda": "USD",
    "monto": 4800.00,
    "hora_dia": 3,
    "intentos_previos_1h": 7,
    "distancia_km": 3500.0,
    "es_dispositivo_nuevo": 1,
    "pais_distinto": 1,
}


class _ModeloFijo:
    """Stub determinista de ModelService para casos de borde o fallos."""

    def __init__(self, probabilidad: float | None = None, fallar: bool = False) -> None:
        self.probabilidad = probabilidad
        self.fallar = fallar
        self.esta_cargado = not fallar

    def predecir_probabilidad(self, _tx) -> float:
        if self.fallar or self.probabilidad is None:
            raise ModelInferenceError("Fallo simulado de inferencia.")
        return float(self.probabilidad)


@pytest.fixture()
def entorno_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Prepara una base de datos SQLite aislada y credenciales de prueba por test."""
    db_file = tmp_path / "test_fraude.db"
    db_url = f"sqlite:///{db_file}"

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("API_KEY_OPERADOR", TEST_OPERADOR_KEY)
    monkeypatch.setenv("API_KEY_REVISOR", TEST_REVISOR_KEY)
    monkeypatch.setenv("UMBRAL_FRAUDE", "0.50")

    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )

    model_service = ModelService(get_model_path())
    model_service.cargar()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_get_model_service():
        return model_service

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_model_service] = override_get_model_service

    with TestClient(app) as client:
        yield {
            "client": client,
            "session_local": TestingSessionLocal,
            "engine": engine,
            "headers_operador": {"X-API-Key": TEST_OPERADOR_KEY},
            "headers_revisor": {"X-API-Key": TEST_REVISOR_KEY},
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _contar_registros(session_local) -> tuple[int, int]:
    with session_local() as db:
        total_tx = db.scalar(select(func.count()).select_from(TransaccionORM)) or 0
        total_al = db.scalar(select(func.count()).select_from(AlertaORM)) or 0
        return int(total_tx), int(total_al)


def test_health_ok(entorno_api):
    client: TestClient = entorno_api["client"]
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "v1.0.0"
    assert data["database"] == "ok"
    assert data["modelo_cargado"] is True
    assert data["modelo_version"] == "rf-v1.0.0"


def test_health_db_error_503(entorno_api):
    client: TestClient = entorno_api["client"]

    class _BrokenSession:
        def execute(self, _stmt):
            raise OperationalError("SELECT 1", {}, Exception("BD caída"))

    def broken_db():
        yield _BrokenSession()

    app.dependency_overrides[get_db] = broken_db
    resp = client.get("/health")
    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["database"] == "error"


def test_crear_transaccion_valida_aprobada(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]

    resp = client.post("/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=headers_op)
    assert resp.status_code == 201
    data = resp.json()
    assert data["estado"] == "APROBADO"
    assert data["es_fraude_predicho"] is False
    assert data["probabilidad_fraude"] < data["umbral_usado"]
    assert data["modelo_version"] == "rf-v1.0.0"
    assert data["umbral_usado"] == pytest.approx(0.50)
    assert data["alerta_id"] is None
    assert "creado_en" in data

    total_tx, total_al = _contar_registros(entorno_api["session_local"])
    assert total_tx == 1
    assert total_al == 0


def test_crear_transaccion_con_alerta_fraude(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    headers_rev = entorno_api["headers_revisor"]

    resp = client.post("/transacciones", json=PAYLOAD_ALTO_RIESGO, headers=headers_op)
    assert resp.status_code == 201
    data = resp.json()
    assert data["estado"] == "EN_REVISION_ALERTA"
    assert data["estado"] != "APROBADO"
    assert data["es_fraude_predicho"] is True
    assert data["probabilidad_fraude"] >= data["umbral_usado"]
    assert data["alerta_id"] is not None

    resp_alertas = client.get("/alertas", headers=headers_rev)
    assert resp_alertas.status_code == 200
    alertas = resp_alertas.json()
    assert len(alertas) == 1
    alerta = alertas[0]
    assert alerta["id"] == data["alerta_id"]
    assert alerta["transaccion_id"] == data["id"]
    assert alerta["estado_revision"] == "PENDIENTE"
    assert alerta["score_original"] == pytest.approx(data["probabilidad_fraude"])


def test_umbral_exacto_marca_en_revision_alerta(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    app.dependency_overrides[get_model_service] = lambda: _ModeloFijo(probabilidad=0.50)

    resp = client.post("/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=headers_op)
    assert resp.status_code == 201
    data = resp.json()
    assert data["probabilidad_fraude"] == pytest.approx(0.50)
    assert data["estado"] == "EN_REVISION_ALERTA"
    assert data["es_fraude_predicho"] is True
    assert data["alerta_id"] is not None


@pytest.mark.parametrize(
    "payload_invalido",
    [
        # Campo faltante
        {
            "hora_dia": 12,
            "intentos_previos_1h": 0,
            "distancia_km": 5.0,
            "es_dispositivo_nuevo": 0,
            "pais_distinto": 0,
        },
        # Tipos inválidos
        {**PAYLOAD_BAJO_RIESGO, "monto": "cien"},
        {**PAYLOAD_BAJO_RIESGO, "hora_dia": True},
        {**PAYLOAD_BAJO_RIESGO, "es_dispositivo_nuevo": "si"},
        # Fuera de rango / límite
        {**PAYLOAD_BAJO_RIESGO, "monto": 0},
        {**PAYLOAD_BAJO_RIESGO, "monto": -15.0},
        {**PAYLOAD_BAJO_RIESGO, "monto": 200000.0},
        {**PAYLOAD_BAJO_RIESGO, "hora_dia": 24},
        {**PAYLOAD_BAJO_RIESGO, "hora_dia": -1},
        {**PAYLOAD_BAJO_RIESGO, "intentos_previos_1h": -1},
        {**PAYLOAD_BAJO_RIESGO, "distancia_km": -10.0},
        {**PAYLOAD_BAJO_RIESGO, "es_dispositivo_nuevo": 2},
        {**PAYLOAD_BAJO_RIESGO, "pais_distinto": 3},
        # Campo extra no permitido
        {**PAYLOAD_BAJO_RIESGO, "numero_tarjeta": "4111111111111111"},
    ],
)
def test_validacion_campos_faltantes_invalidos_y_fuera_de_limite(
    entorno_api, payload_invalido
):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]

    resp = client.post("/transacciones", json=payload_invalido, headers=headers_op)
    assert resp.status_code == 422
    cuerpo = resp.json()
    assert "errores" in cuerpo and len(cuerpo["errores"]) >= 1
    for err in cuerpo["errores"]:
        assert "campo" in err and err["campo"]
        assert "motivo" in err and err["motivo"]

    total_tx, total_al = _contar_registros(entorno_api["session_local"])
    assert total_tx == 0
    assert total_al == 0


def test_consultar_transacciones_lista_y_detalle(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    headers_rev = entorno_api["headers_revisor"]

    creada = client.post(
        "/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=headers_op
    ).json()
    tx_id = creada["id"]

    resp_lista_op = client.get("/transacciones", headers=headers_op)
    assert resp_lista_op.status_code == 200
    assert len(resp_lista_op.json()) == 1

    resp_detalle_rev = client.get(f"/transacciones/{tx_id}", headers=headers_rev)
    assert resp_detalle_rev.status_code == 200
    assert resp_detalle_rev.json()["id"] == tx_id
    assert resp_detalle_rev.json()["referencia_venta"] == "ORD-1001"

    resp_404 = client.get("/transacciones/99999", headers=headers_op)
    assert resp_404.status_code == 404


def test_listar_y_revisar_alertas_preserva_score_original(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    headers_rev = entorno_api["headers_revisor"]

    tx_creada = client.post(
        "/transacciones", json=PAYLOAD_ALTO_RIESGO, headers=headers_op
    ).json()
    alerta_id = tx_creada["alerta_id"]
    score_inicial = tx_creada["probabilidad_fraude"]

    resp_conf = client.patch(
        f"/alertas/{alerta_id}/revisar",
        json={
            "estado_revision": "CONFIRMADA_FRAUDE",
            "comentario_revision": "Cliente desconoce el cargo.",
        },
        headers=headers_rev,
    )
    assert resp_conf.status_code == 200
    alerta_conf = resp_conf.json()
    assert alerta_conf["estado_revision"] == "CONFIRMADA_FRAUDE"
    assert alerta_conf["score_original"] == pytest.approx(score_inicial)
    assert alerta_conf["revisado_por"] == "revisor"
    assert alerta_conf["revisado_en"] is not None

    resp_desc = client.patch(
        f"/alertas/{alerta_id}/revisar",
        json={
            "estado_revision": "DESCARTADA",
            "comentario_revision": "Verificado con titular.",
        },
        headers=headers_rev,
    )
    assert resp_desc.status_code == 200
    alerta_desc = resp_desc.json()
    assert alerta_desc["estado_revision"] == "DESCARTADA"
    assert alerta_desc["score_original"] == pytest.approx(score_inicial)

    tx_despues = client.get(
        f"/transacciones/{tx_creada['id']}", headers=headers_rev
    ).json()
    assert tx_despues["probabilidad_fraude"] == pytest.approx(score_inicial)

    resp_estado_invalido = client.patch(
        f"/alertas/{alerta_id}/revisar",
        json={"estado_revision": "APROBADA"},
        headers=headers_rev,
    )
    assert resp_estado_invalido.status_code == 422

    resp_inexistente = client.patch(
        "/alertas/99999/revisar",
        json={"estado_revision": "DESCARTADA"},
        headers=headers_rev,
    )
    assert resp_inexistente.status_code == 404


def test_control_de_acceso_api_key_y_roles(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    headers_rev = entorno_api["headers_revisor"]

    # Sin cabecera X-API-Key -> 401
    assert client.post("/transacciones", json=PAYLOAD_BAJO_RIESGO).status_code == 401
    assert client.get("/transacciones").status_code == 401
    assert client.get("/alertas").status_code == 401

    # Llave incorrecta -> 401
    bad_headers = {"X-API-Key": "llave-falsa"}
    assert (
        client.post(
            "/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=bad_headers
        ).status_code
        == 401
    )

    # Operador no puede consultar ni revisar alertas -> 403
    assert client.get("/alertas", headers=headers_op).status_code == 403
    assert (
        client.patch(
            "/alertas/1/revisar",
            json={"estado_revision": "DESCARTADA"},
            headers=headers_op,
        ).status_code
        == 403
    )

    # Revisor no puede registrar/evaluar transacciones -> 403
    assert (
        client.post(
            "/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=headers_rev
        ).status_code
        == 403
    )


def test_fallo_modelo_devuelve_503_sin_guardar_ni_aprobar(entorno_api):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    app.dependency_overrides[get_model_service] = lambda: _ModeloFijo(fallar=True)

    resp = client.post("/transacciones", json=PAYLOAD_BAJO_RIESGO, headers=headers_op)
    assert resp.status_code == 503

    total_tx, total_al = _contar_registros(entorno_api["session_local"])
    assert total_tx == 0
    assert total_al == 0


def test_fallo_base_de_datos_devuelve_503_sin_registros_incompletos(
    entorno_api, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = entorno_api["client"]
    headers_op = entorno_api["headers_operador"]
    session_local = entorno_api["session_local"]

    def failing_db():
        db = session_local()

        def fail_commit():
            raise SQLAlchemyError("Error simulado al hacer commit")

        monkeypatch.setattr(db, "commit", fail_commit)
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = failing_db

    # Usar transacción de alto riesgo para validar atomicidad entre transacción y alerta
    resp = client.post("/transacciones", json=PAYLOAD_ALTO_RIESGO, headers=headers_op)
    assert resp.status_code == 503

    total_tx, total_al = _contar_registros(session_local)
    assert total_tx == 0
    assert total_al == 0
