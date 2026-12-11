"""Endpoint de salud de la API."""

from fastapi import APIRouter, Response, status

from app.core.config import obtener_configuracion
from app.esquemas.prediccion import RespuestaSalud
from app.servicios.prediccion import (
    ModeloNoDisponible,
    obtener_servicio_prediccion,
)

router = APIRouter(tags=["salud"])


@router.get(
    "/health",
    responses={503: {"description": "El modelo no está cargado",
                     "model": RespuestaSalud}},
)
def health(respuesta: Response) -> RespuestaSalud:
    """Indica que la API está activa y si el modelo se cargó.

    Args:
        respuesta: Respuesta de FastAPI, para cambiar el código a 503.

    Returns:
        El estado de la API. Si el modelo no está cargado, responde 503
        con ``modelo_cargado`` en ``false``.
    """
    version = obtener_configuracion().version_api
    try:
        servicio = obtener_servicio_prediccion()
    except ModeloNoDisponible:
        respuesta.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return RespuestaSalud(
            estado="error", modelo_cargado=False, version=version
        )
    return RespuestaSalud(
        estado="ok",
        modelo_cargado=True,
        version=version,
        ultimo_mes_historial=servicio.ultimo_mes,
    )
