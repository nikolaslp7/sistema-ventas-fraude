"""API FastAPI para el Sistema de ventas con detección de fraude en pagos (v1.0.0)."""

from __future__ import annotations

import hmac
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Generator, Literal, Optional, Union

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)
from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    selectinload,
    sessionmaker,
)

load_dotenv()

logger = logging.getLogger("fraude_api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_VERSION = "v1.0.0"
MODELO_VERSION = "rf-v1.0.0"
FEATURE_COLUMNS = [
    "monto",
    "hora_dia",
    "intentos_previos_1h",
    "distancia_km",
    "es_dispositivo_nuevo",
    "pais_distinto",
]

DEFAULT_DEV_OPERADOR_KEY = "dev-local-operador"
DEFAULT_DEV_REVISOR_KEY = "dev-local-revisor"


def _es_entorno_produccion() -> bool:
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    return app_env in {"prod", "production"} or bool(os.getenv("RENDER"))


def normalize_database_url(raw_url: str) -> str:
    """Normaliza URLs postgres:// de plataformas PaaS (como Render) para SQLAlchemy 2.x."""
    # Se fija el conector psycopg2 (el de requirements.txt): SQLAlchemy 2.1+ usa
    # psycopg (v3) por defecto con "postgresql://", que no está instalado.
    if raw_url.startswith("postgres://"):
        return "postgresql+psycopg2://" + raw_url[len("postgres://") :]
    if raw_url.startswith("postgresql://"):
        return "postgresql+psycopg2://" + raw_url[len("postgresql://") :]
    return raw_url


def get_database_url() -> str:
    return normalize_database_url(os.getenv("DATABASE_URL", "sqlite:///./fraude_mvp.db"))


def get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(PROJECT_ROOT / "ml" / "modelo_rf.joblib")))


def get_umbral_fraude() -> float:
    raw_val = os.getenv("UMBRAL_FRAUDE", "0.50")
    try:
        umbral = float(raw_val)
    except ValueError as exc:
        raise ValueError(f"UMBRAL_FRAUDE inválido: {raw_val!r}") from exc
    if not 0.0 < umbral < 1.0:
        raise ValueError(f"UMBRAL_FRAUDE debe estar en (0.0, 1.0); recibido {umbral}")
    return umbral


def _obtener_api_keys_por_rol() -> dict[str, str]:
    """Obtiene llaves desde entorno; solo permite valores por defecto en desarrollo local."""
    es_prod = _es_entorno_produccion()
    op_key = os.getenv("API_KEY_OPERADOR", "").strip()
    rev_key = os.getenv("API_KEY_REVISOR", "").strip()

    keys: dict[str, str] = {}
    if op_key:
        keys["operador"] = op_key
    elif not es_prod:
        logger.warning(
            "API_KEY_OPERADOR no definida; usando llave temporal exclusiva de desarrollo local."
        )
        keys["operador"] = DEFAULT_DEV_OPERADOR_KEY

    if rev_key:
        keys["revisor"] = rev_key
    elif not es_prod:
        logger.warning(
            "API_KEY_REVISOR no definida; usando llave temporal exclusiva de desarrollo local."
        )
        keys["revisor"] = DEFAULT_DEV_REVISOR_KEY

    return keys


# ---------------------------------------------------------------------------
# Base de datos y modelos ORM (SQLAlchemy 2.x)
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Clase base para los modelos ORM."""


class TransaccionORM(Base):
    """Registro persistente de una transacción de pago y su evaluación antifraude."""

    __tablename__ = "transacciones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    referencia_venta: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    moneda: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    monto: Mapped[float] = mapped_column(Float, nullable=False)
    hora_dia: Mapped[int] = mapped_column(Integer, nullable=False)
    intentos_previos_1h: Mapped[int] = mapped_column(Integer, nullable=False)
    distancia_km: Mapped[float] = mapped_column(Float, nullable=False)
    es_dispositivo_nuevo: Mapped[int] = mapped_column(Integer, nullable=False)
    pais_distinto: Mapped[int] = mapped_column(Integer, nullable=False)

    probabilidad_fraude: Mapped[float] = mapped_column(Float, nullable=False)
    es_fraude_predicho: Mapped[bool] = mapped_column(Boolean, nullable=False)
    estado: Mapped[str] = mapped_column(String(32), nullable=False)
    modelo_version: Mapped[str] = mapped_column(String(32), nullable=False)
    umbral_usado: Mapped[float] = mapped_column(Float, nullable=False)
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    alerta: Mapped[Optional["AlertaORM"]] = relationship(
        back_populates="transaccion",
        uselist=False,
    )


class AlertaORM(Base):
    """Alerta generada cuando el score de fraude iguala o supera el umbral."""

    __tablename__ = "alertas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaccion_id: Mapped[int] = mapped_column(
        ForeignKey("transacciones.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    score_original: Mapped[float] = mapped_column(Float, nullable=False)
    umbral_usado: Mapped[float] = mapped_column(Float, nullable=False)
    modelo_version: Mapped[str] = mapped_column(String(32), nullable=False)
    estado_revision: Mapped[str] = mapped_column(
        String(32), nullable=False, default="PENDIENTE"
    )
    comentario_revision: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    revisado_por: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    revisado_en: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    transaccion: Mapped[TransaccionORM] = relationship(back_populates="alerta")


def create_db_engine(database_url: str) -> Engine:
    """Crea un Engine SQLAlchemy configurado para SQLite o PostgreSQL."""
    normalized = normalize_database_url(database_url)
    if normalized.startswith("sqlite"):
        return create_engine(
            normalized,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(normalized, pool_pre_ping=True, future=True)


# ---------------------------------------------------------------------------
# Esquemas Pydantic v2
# ---------------------------------------------------------------------------


def _validar_bandera_binaria(valor: Any, nombre_campo: str) -> int:
    if isinstance(valor, bool):
        return int(valor)
    if isinstance(valor, int) and valor in (0, 1):
        return int(valor)
    raise ValueError(f"{nombre_campo} debe ser 0, 1, True o False.")


class TransaccionCreate(BaseModel):
    """Payload de entrada validado estrictamente para evaluar una venta."""

    model_config = ConfigDict(extra="forbid")

    referencia_venta: Optional[StrictStr] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Identificador opcional de la orden o venta.",
    )
    moneda: StrictStr = Field(
        default="USD",
        pattern=r"^[A-Z]{3}$",
        description="Código ISO-4217 en mayúsculas (3 letras).",
    )
    monto: Union[StrictInt, StrictFloat] = Field(
        ...,
        gt=0,
        le=100000,
        allow_inf_nan=False,
        description="Monto de la venta (> 0 y <= 100000).",
    )
    hora_dia: StrictInt = Field(
        ...,
        ge=0,
        le=23,
        description="Hora del día en formato 24h (0 a 23).",
    )
    intentos_previos_1h: StrictInt = Field(
        ...,
        ge=0,
        le=50,
        description="Cantidad de intentos de pago en la última hora (0 a 50).",
    )
    distancia_km: Union[StrictInt, StrictFloat] = Field(
        ...,
        ge=0,
        le=20000,
        allow_inf_nan=False,
        description="Distancia estimada respecto a ubicación habitual en km (0 a 20000).",
    )
    es_dispositivo_nuevo: Any = Field(
        ...,
        description="Indicador binario (0/1 o booleano) de dispositivo nuevo.",
    )
    pais_distinto: Any = Field(
        ...,
        description="Indicador binario (0/1 o booleano) de país distinto al habitual.",
    )

    @field_validator("es_dispositivo_nuevo", mode="before")
    @classmethod
    def validar_dispositivo_nuevo(cls, v: Any) -> int:
        return _validar_bandera_binaria(v, "es_dispositivo_nuevo")

    @field_validator("pais_distinto", mode="before")
    @classmethod
    def validar_pais_distinto(cls, v: Any) -> int:
        return _validar_bandera_binaria(v, "pais_distinto")


class TransaccionResponse(BaseModel):
    """Representación de salida de una transacción evaluada."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    referencia_venta: Optional[str]
    moneda: str
    monto: float
    hora_dia: int
    intentos_previos_1h: int
    distancia_km: float
    es_dispositivo_nuevo: int
    pais_distinto: int
    probabilidad_fraude: float
    es_fraude_predicho: bool
    estado: str
    modelo_version: str
    umbral_usado: float
    creado_en: datetime
    alerta_id: Optional[int] = None


class AlertaResponse(BaseModel):
    """Representación de salida de una alerta antifraude."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    transaccion_id: int
    score_original: float
    umbral_usado: float
    modelo_version: str
    estado_revision: str
    comentario_revision: Optional[str]
    revisado_por: Optional[str]
    creado_en: datetime
    revisado_en: Optional[datetime]


class AlertaRevisionRequest(BaseModel):
    """Payload para dictamen humano de una alerta."""

    model_config = ConfigDict(extra="forbid")

    estado_revision: Literal["CONFIRMADA_FRAUDE", "DESCARTADA"]
    comentario_revision: Optional[StrictStr] = Field(default=None, max_length=500)


class HealthResponse(BaseModel):
    """Estado de salud del servicio y dependencias."""

    status: str
    version: str
    database: str
    modelo_cargado: bool
    modelo_version: str


# ---------------------------------------------------------------------------
# Servicio de inferencia ML
# ---------------------------------------------------------------------------


class ModelInferenceError(RuntimeError):
    """Error controlado al cargar o ejecutar el modelo Random Forest."""


class ModelService:
    """Encapsula la carga e inferencia del clasificador Random Forest."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._modelo: Any = None

    @property
    def esta_cargado(self) -> bool:
        return self._modelo is not None

    def cargar(self) -> None:
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"No existe el archivo del modelo en {self.model_path}"
                )
            self._modelo = joblib.load(self.model_path)
        except Exception as exc:
            self._modelo = None
            raise ModelInferenceError(f"Error al cargar el modelo: {exc}") from exc

    def predecir_probabilidad(self, tx: TransaccionCreate) -> float:
        if self._modelo is None:
            raise ModelInferenceError("El modelo de detección de fraude no está disponible.")

        features = np.array(
            [
                [
                    float(tx.monto),
                    float(tx.hora_dia),
                    float(tx.intentos_previos_1h),
                    float(tx.distancia_km),
                    float(tx.es_dispositivo_nuevo),
                    float(tx.pais_distinto),
                ]
            ],
            dtype=float,
        )

        try:
            proba = float(self._modelo.predict_proba(features)[0, 1])
        except Exception as exc:
            raise ModelInferenceError(f"Fallo durante la inferencia del modelo: {exc}") from exc

        if not math.isfinite(proba) or not 0.0 <= proba <= 1.0:
            raise ModelInferenceError(
                f"Probabilidad fuera de rango válido [0, 1]: {proba!r}"
            )
        return round(proba, 6)


# ---------------------------------------------------------------------------
# Lifespan, app FastAPI y dependencias
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(application: FastAPI):
    engine = create_db_engine(get_database_url())
    application.state.engine = engine
    application.state.session_local = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )

    try:
        Base.metadata.create_all(bind=engine)
    except SQLAlchemyError as exc:
        logger.error("No se pudieron inicializar las tablas en arranque: %s", exc)

    model_service = ModelService(get_model_path())
    try:
        model_service.cargar()
        logger.info("Modelo Random Forest cargado desde %s", model_service.model_path)
    except ModelInferenceError as exc:
        logger.warning("API iniciada sin modelo cargado: %s", exc)

    application.state.model_service = model_service
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="Sistema de Ventas con Detección de Fraude en Pagos",
    version=APP_VERSION,
    description=(
        "MVP antifraude en pagos con Random Forest (scikit-learn), FastAPI y SQLAlchemy."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Devuelve 422 estructurado indicando campo y motivo sin persistir nada."""
    errores: list[dict[str, str]] = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        campo = ".".join(loc) if loc else "body"
        motivo = err.get("msg", "Valor inválido")
        errores.append({"campo": campo, "motivo": motivo})

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": "Error de validación en la solicitud",
            "errores": errores,
        },
    )


def get_db(request: Request) -> Generator[Session, None, None]:
    session_local = getattr(request.app.state, "session_local", None)
    if session_local is None:
        engine = create_db_engine(get_database_url())
        request.app.state.engine = engine
        session_local = sessionmaker(
            bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
        )
        request.app.state.session_local = session_local

    db = session_local()
    try:
        yield db
    finally:
        db.close()


def get_model_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        service = ModelService(get_model_path())
        try:
            service.cargar()
        except ModelInferenceError:
            pass
        request.app.state.model_service = service
    return service


def _autenticar_rol(
    x_api_key: Annotated[Optional[str], Header(alias="X-API-Key")] = None,
) -> str:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Cabecera X-API-Key requerida.",
        )

    keys_por_rol = _obtener_api_keys_por_rol()
    for rol, llave_esperada in keys_por_rol.items():
        if hmac.compare_digest(x_api_key, llave_esperada):
            return rol

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Credencial X-API-Key inválida.",
    )


def require_roles(*roles_permitidos: str):
    """Dependencia de autorización basada en rol asociado a X-API-Key."""

    def _checker(rol: Annotated[str, Depends(_autenticar_rol)]) -> str:
        if rol not in roles_permitidos:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Rol '{rol}' sin permisos para esta operación.",
            )
        return rol

    return _checker


def _to_transaccion_response(tx: TransaccionORM) -> TransaccionResponse:
    return TransaccionResponse(
        id=tx.id,
        referencia_venta=tx.referencia_venta,
        moneda=tx.moneda,
        monto=tx.monto,
        hora_dia=tx.hora_dia,
        intentos_previos_1h=tx.intentos_previos_1h,
        distancia_km=tx.distancia_km,
        es_dispositivo_nuevo=tx.es_dispositivo_nuevo,
        pais_distinto=tx.pais_distinto,
        probabilidad_fraude=tx.probabilidad_fraude,
        es_fraude_predicho=tx.es_fraude_predicho,
        estado=tx.estado,
        modelo_version=tx.modelo_version,
        umbral_usado=tx.umbral_usado,
        creado_en=tx.creado_en,
        alerta_id=tx.alerta.id if tx.alerta is not None else None,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health_check(
    db: Annotated[Session, Depends(get_db)],
    model_service: Annotated[ModelService, Depends(get_model_service)],
):
    """Verifica el estado operativo de la API y la conexión a la base de datos."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.error("Fallo en health check de base de datos: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "version": APP_VERSION,
                "database": "error",
                "modelo_cargado": model_service.esta_cargado,
                "modelo_version": MODELO_VERSION,
            },
        )

    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        database="ok",
        modelo_cargado=model_service.esta_cargado,
        modelo_version=MODELO_VERSION,
    )


@app.post(
    "/transacciones",
    response_model=TransaccionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Transacciones"],
)
def crear_transaccion(
    payload: TransaccionCreate,
    _rol: Annotated[str, Depends(require_roles("operador"))],
    db: Annotated[Session, Depends(get_db)],
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> TransaccionResponse:
    """Evalúa una transacción con Random Forest y la persiste atómicamente."""
    try:
        umbral = get_umbral_fraude()
        probabilidad = model_service.predecir_probabilidad(payload)
    except (ModelInferenceError, ValueError) as exc:
        logger.error("Error de modelo o configuración en POST /transacciones: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Servicio de evaluación antifraude no disponible; transacción no procesada.",
        ) from exc

    es_fraude = probabilidad >= umbral
    estado = "EN_REVISION_ALERTA" if es_fraude else "APROBADO"
    ahora = datetime.now(timezone.utc)

    tx = TransaccionORM(
        referencia_venta=payload.referencia_venta,
        moneda=payload.moneda,
        monto=float(payload.monto),
        hora_dia=int(payload.hora_dia),
        intentos_previos_1h=int(payload.intentos_previos_1h),
        distancia_km=float(payload.distancia_km),
        es_dispositivo_nuevo=int(payload.es_dispositivo_nuevo),
        pais_distinto=int(payload.pais_distinto),
        probabilidad_fraude=probabilidad,
        es_fraude_predicho=es_fraude,
        estado=estado,
        modelo_version=MODELO_VERSION,
        umbral_usado=umbral,
        creado_en=ahora,
    )

    try:
        db.add(tx)
        db.flush()

        alerta: Optional[AlertaORM] = None
        if es_fraude:
            alerta = AlertaORM(
                transaccion_id=tx.id,
                score_original=probabilidad,
                umbral_usado=umbral,
                modelo_version=MODELO_VERSION,
                estado_revision="PENDIENTE",
                creado_en=ahora,
            )
            db.add(alerta)
            db.flush()

        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Error de base de datos al guardar transacción: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de datos no disponible; transacción revertida sin aprobación.",
        ) from exc

    return TransaccionResponse(
        id=tx.id,
        referencia_venta=tx.referencia_venta,
        moneda=tx.moneda,
        monto=tx.monto,
        hora_dia=tx.hora_dia,
        intentos_previos_1h=tx.intentos_previos_1h,
        distancia_km=tx.distancia_km,
        es_dispositivo_nuevo=tx.es_dispositivo_nuevo,
        pais_distinto=tx.pais_distinto,
        probabilidad_fraude=tx.probabilidad_fraude,
        es_fraude_predicho=tx.es_fraude_predicho,
        estado=tx.estado,
        modelo_version=tx.modelo_version,
        umbral_usado=tx.umbral_usado,
        creado_en=tx.creado_en,
        alerta_id=alerta.id if alerta is not None else None,
    )


@app.get(
    "/transacciones",
    response_model=list[TransaccionResponse],
    tags=["Transacciones"],
)
def listar_transacciones(
    _rol: Annotated[str, Depends(require_roles("operador", "revisor"))],
    db: Annotated[Session, Depends(get_db)],
    estado: Optional[Literal["APROBADO", "EN_REVISION_ALERTA"]] = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[TransaccionResponse]:
    """Lista transacciones almacenadas (requiere rol operador o revisor)."""
    try:
        stmt = (
            select(TransaccionORM)
            .options(selectinload(TransaccionORM.alerta))
            .order_by(TransaccionORM.id.desc())
            .offset(offset)
            .limit(limit)
        )
        if estado is not None:
            stmt = stmt.where(TransaccionORM.estado == estado)
        transacciones = db.scalars(stmt).all()
    except SQLAlchemyError as exc:
        logger.error("Error al consultar transacciones: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de datos no disponible al consultar transacciones.",
        ) from exc

    return [_to_transaccion_response(tx) for tx in transacciones]


@app.get(
    "/transacciones/{transaccion_id}",
    response_model=TransaccionResponse,
    tags=["Transacciones"],
)
def obtener_transaccion(
    transaccion_id: int,
    _rol: Annotated[str, Depends(require_roles("operador", "revisor"))],
    db: Annotated[Session, Depends(get_db)],
) -> TransaccionResponse:
    """Obtiene el detalle de una transacción por ID (requiere rol operador o revisor)."""
    try:
        stmt = (
            select(TransaccionORM)
            .options(selectinload(TransaccionORM.alerta))
            .where(TransaccionORM.id == transaccion_id)
        )
        tx = db.scalars(stmt).first()
    except SQLAlchemyError as exc:
        logger.error("Error al consultar transacción %s: %s", transaccion_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de datos no disponible al consultar la transacción.",
        ) from exc

    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transacción {transaccion_id} no encontrada.",
        )
    return _to_transaccion_response(tx)


@app.get(
    "/alertas",
    response_model=list[AlertaResponse],
    tags=["Alertas"],
)
def listar_alertas(
    _rol: Annotated[str, Depends(require_roles("revisor"))],
    db: Annotated[Session, Depends(get_db)],
    estado_revision: Optional[
        Literal["PENDIENTE", "CONFIRMADA_FRAUDE", "DESCARTADA"]
    ] = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[AlertaResponse]:
    """Lista alertas de fraude generadas (requiere rol revisor)."""
    try:
        stmt = (
            select(AlertaORM)
            .order_by(AlertaORM.id.desc())
            .offset(offset)
            .limit(limit)
        )
        if estado_revision is not None:
            stmt = stmt.where(AlertaORM.estado_revision == estado_revision)
        alertas = db.scalars(stmt).all()
    except SQLAlchemyError as exc:
        logger.error("Error al listar alertas: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de datos no disponible al consultar alertas.",
        ) from exc

    return [AlertaResponse.model_validate(alerta) for alerta in alertas]


@app.patch(
    "/alertas/{alerta_id}/revisar",
    response_model=AlertaResponse,
    tags=["Alertas"],
)
def revisar_alerta(
    alerta_id: int,
    payload: AlertaRevisionRequest,
    rol: Annotated[str, Depends(require_roles("revisor"))],
    db: Annotated[Session, Depends(get_db)],
) -> AlertaResponse:
    """Permite al revisor dictaminar una alerta sin alterar el score original."""
    try:
        alerta = db.get(AlertaORM, alerta_id)
        if alerta is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Alerta {alerta_id} no encontrada.",
            )

        alerta.estado_revision = payload.estado_revision
        alerta.comentario_revision = payload.comentario_revision
        alerta.revisado_por = rol
        alerta.revisado_en = datetime.now(timezone.utc)
        db.commit()
        db.refresh(alerta)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Error al actualizar revisión de alerta %s: %s", alerta_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Base de datos no disponible al actualizar la alerta.",
        ) from exc

    return AlertaResponse.model_validate(alerta)


# Página de demostración (/demo)
from app.demo import router as demo_router  # noqa: E402

app.include_router(demo_router)

# CORS: permite que la página estática (p. ej. en Vercel) llame a esta API.
# CORS_ORIGINS = lista separada por comas; por defecto "*" (sin cookies, la auth va en X-API-Key).
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

_origenes = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origenes,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["X-API-Key", "Content-Type"],
)
