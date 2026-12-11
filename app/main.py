"""Punto de entrada de la API de ventas.

Ejecución local, desde la raíz del repositorio::

    uvicorn app.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from loguru import logger

from app.api.errores import manejar_error_validacion
from app.api.rutas import prediccion, salud
from app.core.config import obtener_configuracion
from app.core.logging import configurar_logging
from app.servicios.prediccion import (
    ModeloNoDisponible,
    obtener_servicio_prediccion,
)

configuracion = obtener_configuracion()
configurar_logging(configuracion)


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo una sola vez, al iniciar la API.

    Si la carga falla, la API arranca igual: ``/health`` y las
    predicciones responden 503.

    Args:
        _: La aplicación de FastAPI (no se usa).

    Yields:
        El control a FastAPI mientras la API está en marcha.
    """
    try:
        obtener_servicio_prediccion()
    except ModeloNoDisponible:
        logger.error("La API inicia sin modelo; responderá 503")
    yield


app = FastAPI(
    title=configuracion.nombre_api,
    version=configuracion.version_api,
    description=(
        "Estima las unidades que venderá un producto en una tienda "
        "durante un mes (`item_cnt_month`)."
    ),
    lifespan=ciclo_de_vida,
)
app.add_exception_handler(RequestValidationError, manejar_error_validacion)
app.include_router(salud.router)
app.include_router(prediccion.router)
