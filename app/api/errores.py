"""Errores de validación (422) con mensajes en español."""

from typing import Any
from uuid import uuid4

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger

CAMPO_FILA = "(fila)"
MENSAJES = {
    "missing": "falta la columna obligatoria",
    "int_from_float": "debe ser un número entero",
    "finite_number": "debe ser un número finito",
    "float_type": "debe ser un número o null",
    "int_type": "debe ser un número entero o null",
    "int_parsing_size": "el número es demasiado grande",
    "model_attributes_type": "se esperaba un objeto JSON",
    "model_type": "se esperaba un objeto JSON",
    "list_type": "el cuerpo debe ser un arreglo JSON",
    "too_short": "el arreglo está vacío; envía al menos 1 par",
    "too_long": "el arreglo tiene más pares que el máximo permitido",
    "json_invalid": "el cuerpo no es un JSON válido",
}


def traducir(error: dict[str, Any]) -> str:
    """Traduce un error de Pydantic.

    Args:
        error: Detalle de ``ValidationError.errors()``.

    Returns:
        El mensaje en español.
    """
    if error["type"] == "value_error":
        return str(error["ctx"]["error"])
    return MENSAJES.get(error["type"], error["msg"])


def resumir(errores: list[dict[str, Any]]) -> str:
    """Une los errores de una fila en un solo texto.

    Args:
        errores: Detalles de ``ValidationError.errors()``.

    Returns:
        Texto del tipo ``"shop_id: falta la columna obligatoria"``.
    """
    return "; ".join(
        f"{'.'.join(str(p) for p in error['loc']) or CAMPO_FILA}: "
        f"{traducir(error)}"
        for error in errores
    )


async def manejar_error_validacion(
    solicitud: Request, error: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa y la registra en el log.

    No devuelve el valor recibido (``input``): podría ser muy grande o
    traer ``NaN``, que no se puede escribir en JSON.

    Args:
        solicitud: Solicitud rechazada.
        error: Error de validación de FastAPI.

    Returns:
        Respuesta 422 con ``detail``: ubicación, causa y tipo.
    """
    detalle = [
        {"loc": list(e["loc"]), "msg": traducir(e), "type": e["type"]}
        for e in error.errors()
    ]
    logger.warning(
        "uuid={} | {} | 422 | {}",
        uuid4(),
        solicitud.url.path,
        "; ".join(f"{'.'.join(map(str, d['loc']))}: {d['msg']}"
                  for d in detalle[:10]),
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": detalle},
    )
