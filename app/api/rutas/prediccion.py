"""Endpoints de predicción de ventas: un par y varios pares."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, status
from loguru import logger
from pydantic import ValidationError

from app.api.errores import resumir
from app.core.config import obtener_configuracion
from app.esquemas.prediccion import (
    REGISTRO_EJEMPLO,
    REGISTRO_EJEMPLO_HISTORIAL,
    ParTiendaProducto,
    RespuestaFila,
    RespuestaPrediccion,
)
from app.servicios.prediccion import (
    ModeloNoDisponible,
    Resultado,
    ServicioPrediccion,
    obtener_servicio_prediccion,
)

FORMATO_FECHA_HORA = "%Y-%m-%d %H:%M:%S"
MAXIMO_FILAS_LOTE = obtener_configuracion().maximo_filas_lote
DECIMALES = 4

router = APIRouter(tags=["predicción"])


def servicio_disponible() -> ServicioPrediccion:
    """Entrega el servicio de predicción a las rutas.

    Returns:
        El servicio con el pipeline cargado.

    Raises:
        HTTPException: 503 si el modelo no se pudo cargar.
    """
    try:
        return obtener_servicio_prediccion()
    except ModeloNoDisponible as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está disponible",
        ) from error


Servicio = Annotated[ServicioPrediccion, Depends(servicio_disponible)]


def registrar(
    ruta: str, uuid: UUID, entrada: Any, resultado: Resultado
) -> None:
    """Escribe una solicitud en el log, con sus advertencias.

    Args:
        ruta: Endpoint que la recibió.
        uuid: Identificador de la solicitud o de la fila.
        entrada: Columnas recibidas.
        resultado: Resultado de la predicción.
    """
    if resultado.error:
        logger.error("uuid={} | {} | entrada={} | error={}", uuid, ruta,
                     entrada, resultado.error)
    else:
        logger.info("uuid={} | {} | entrada={} | item_cnt_month={:.4f}",
                    uuid, ruta, entrada, resultado.valor)
    for advertencia in resultado.advertencias:
        logger.warning("uuid={} | {}", uuid, advertencia)


@router.post(
    "/predict_one_row",
    responses={
        422: {"description": "Falta una columna obligatoria o una "
                             "columna numérica trae texto"},
        500: {"description": "El modelo falló o generó un valor no "
                             "numérico o infinito"},
        503: {"description": "El modelo no está disponible"},
    },
)
def predict_one_row(
    par: ParTiendaProducto, servicio: Servicio
) -> RespuestaPrediccion:
    """Predice las ventas mensuales de un par tienda-producto.

    Args:
        par: Mes, tienda y producto, y opcionalmente su historial.
        servicio: Servicio de predicción.

    Returns:
        Las unidades estimadas, con el identificador y la fecha y hora
        de la solicitud.

    Raises:
        HTTPException: 500 si el modelo falla o genera un valor no
            numérico o infinito.
    """
    fecha_hora = datetime.now().strftime(FORMATO_FECHA_HORA)
    identificador = uuid4()
    registro = par.a_registro()
    resultado = servicio.predecir(registro)
    registrar("/predict_one_row", identificador, registro, resultado)
    if resultado.valor is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=resultado.error,
        )
    return RespuestaPrediccion(
        uuid=identificador,
        item_cnt_month=round(resultado.valor, DECIMALES),
        timestamp=fecha_hora,
    )


@router.post(
    "/predict_multiple_rows",
    responses={
        422: {"description": "El cuerpo no es un arreglo, está vacío o "
                             f"tiene más de {MAXIMO_FILAS_LOTE} pares"},
        503: {"description": "El modelo no está disponible"},
    },
    openapi_extra={
        "requestBody": {"content": {"application/json": {
            "schema": {
                "items": {"$ref": "#/components/schemas/ParTiendaProducto"}
            },
            "example": [REGISTRO_EJEMPLO, REGISTRO_EJEMPLO_HISTORIAL],
        }}}
    },
)
def predict_multiple_rows(
    filas: Annotated[
        list[Any], Body(min_length=1, max_length=MAXIMO_FILAS_LOTE)
    ],
    servicio: Servicio,
) -> list[RespuestaFila]:
    """Predice las ventas mensuales de varios pares tienda-producto.

    Cada fila se valida por separado: una fila inválida vuelve con su
    error y las demás se predicen igual.

    Args:
        filas: De 1 a 1,000 pares, como en ``/predict_one_row``.
        servicio: Servicio de predicción.

    Returns:
        Un resultado por par, en el orden de la entrada.
    """
    fecha_hora = datetime.now().strftime(FORMATO_FECHA_HORA)
    resultados = [Resultado() for _ in filas]
    validas: dict[int, dict[str, Any]] = {}
    for i, fila in enumerate(filas):
        try:
            validas[i] = ParTiendaProducto.model_validate(fila).a_registro()
        except ValidationError as error:
            resultados[i].error = resumir(error.errors())
    if validas:
        predichos = servicio.predecir_lote(list(validas.values()))
        for i, resultado in zip(validas, predichos, strict=True):
            resultados[i] = resultado

    respuesta = []
    for i, resultado in enumerate(resultados):
        identificador = uuid4()
        registrar("/predict_multiple_rows", identificador,
                  validas.get(i, f"fila {i} inválida"), resultado)
        valor = resultado.valor
        respuesta.append(RespuestaFila(
            uuid=identificador,
            item_cnt_month=(
                None if valor is None else round(valor, DECIMALES)
            ),
            timestamp=fecha_hora,
            error=resultado.error,
        ))
    logger.info("Lote de {} pares: {} con error", len(filas),
                sum(r.error is not None for r in resultados))
    return respuesta
