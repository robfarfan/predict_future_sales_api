"""Rutas mínimas que importa ``future_sales.dataset``.

Es la única diferencia con el proyecto de investigación: allí este
módulo también configura loguru, lo que interferiría con los logs de la
API. La API no lee datos de estas carpetas.
"""

from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJ_ROOT / "data" / "raw"
EXTERNAL_DATA_DIR = PROJ_ROOT / "data" / "external"
