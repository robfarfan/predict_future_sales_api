"""Configuración del logging de la API con loguru."""

import sys

from loguru import logger

from app.core.config import Configuracion


def configurar_logging(configuracion: Configuracion) -> None:
    """Envía los logs a la consola y a un archivo rotativo.

    Args:
        configuracion: Configuración con la ruta y el nivel del log.
    """
    configuracion.ruta_log.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=configuracion.nivel_log)
    logger.add(
        configuracion.ruta_log,
        level=configuracion.nivel_log,
        rotation="10 MB",
        retention=5,
        encoding="utf-8",
    )
