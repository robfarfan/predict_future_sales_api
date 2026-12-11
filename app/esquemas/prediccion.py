"""Esquemas de entrada y salida de las predicciones.

Los nombres de las columnas son los del pipeline entrenado en el
proyecto de investigación.
"""

from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

REGISTRO_EJEMPLO: dict[str, Any] = {
    "date_block_num": 34,
    "shop_id": 5,
    "item_id": 5037,
}
REGISTRO_EJEMPLO_HISTORIAL: dict[str, Any] = {
    "date_block_num": 34,
    "shop_id": 25,
    "item_id": 2252,
    "ventas_par_lag_1": 3,
    "ventas_par_lag_2": 1,
    "precio_item_previo": None,
}


def rechazar_texto(valor: Any) -> Any:
    """Rechaza textos y booleanos en una columna numérica.

    Pydantic convertiría ``"25"`` en 25 y ``true`` en 1; el contrato de
    la API pide 422 si una columna numérica trae texto.

    Args:
        valor: Valor recibido en el JSON.

    Returns:
        El mismo valor, si no es texto ni booleano.

    Raises:
        ValueError: Si el valor es texto o booleano.
    """
    if isinstance(valor, (str, bool)):
        raise ValueError("debe ser un número o null, no texto ni booleano")
    return valor


Entero = Annotated[int | None, BeforeValidator(rechazar_texto)]
Finito = Annotated[float, Field(allow_inf_nan=False)]
Decimal = Annotated[Finito | None, BeforeValidator(rechazar_texto)]


class ParTiendaProducto(BaseModel):
    """Un par tienda-producto y el mes que se quiere predecir.

    Las tres primeras columnas son obligatorias, aunque su valor puede
    ser ``null``. Las demás describen el historial y son opcionales: si
    no vienen, el pipeline las calcula con el historial de ventas que
    lleva dentro; si vienen con un número, se usa ese número; si vienen
    en ``null``, el pipeline las imputa. Las columnas que no están en
    esta lista se ignoran.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [REGISTRO_EJEMPLO, REGISTRO_EJEMPLO_HISTORIAL]
        },
    )

    date_block_num: Entero = Field(
        description="Mes a predecir: 0 = enero 2013, 34 = noviembre 2015"
    )
    shop_id: Entero = Field(description="ID de la tienda (0 a 59)")
    item_id: Entero = Field(description="ID del producto (0 a 22169)")

    ventas_par_lag_1: Decimal = Field(
        None, description="Unidades del producto en la tienda hace 1 mes"
    )
    ventas_par_lag_2: Decimal = Field(
        None, description="Unidades del producto en la tienda hace 2 meses"
    )
    ventas_par_lag_3: Decimal = Field(
        None, description="Unidades del producto en la tienda hace 3 meses"
    )
    ventas_par_lag_6: Decimal = Field(
        None, description="Unidades del producto en la tienda hace 6 meses"
    )
    ventas_par_lag_12: Decimal = Field(
        None, description="Unidades del producto en la tienda hace 12 meses"
    )
    ventas_item_lag_1: Decimal = Field(
        None, description="Unidades del producto en todas, hace 1 mes"
    )
    ventas_item_lag_2: Decimal = Field(
        None, description="Unidades del producto en todas, hace 2 meses"
    )
    ventas_tienda_lag_1: Decimal = Field(
        None, description="Unidades totales de la tienda hace 1 mes"
    )
    ventas_categoria_lag_1: Decimal = Field(
        None, description="Unidades de la categoría hace 1 mes"
    )
    ventas_tienda_categoria_lag_1: Decimal = Field(
        None, description="Unidades de la categoría en la tienda, 1 mes"
    )
    ventas_tienda_categoria_lag_2: Decimal = Field(
        None, description="Unidades de la categoría en la tienda, 2 meses"
    )
    precio_item_previo: Decimal = Field(
        None, description="Último precio medio conocido (rublos)"
    )
    meses_desde_lanzamiento_item: Decimal = Field(
        None, description="Meses desde la primera venta del producto"
    )
    meses_desde_primera_venta_par: Decimal = Field(
        None, description="Meses desde la primera venta en la tienda"
    )

    def a_registro(self) -> dict[str, float | int | None]:
        """Devuelve solo las columnas que venían en el JSON.

        Así el servicio distingue una columna ausente (se calcula del
        historial) de una en ``null`` (se imputa).

        Returns:
            ``{columna: valor}`` con las columnas recibidas.
        """
        return self.model_dump(exclude_unset=True)


COLUMNAS_OBLIGATORIAS = ["date_block_num", "shop_id", "item_id"]
COLUMNAS_HISTORIAL = [
    nombre for nombre in ParTiendaProducto.model_fields
    if nombre not in COLUMNAS_OBLIGATORIAS
]


class RespuestaPrediccion(BaseModel):
    """Predicción de un par tienda-producto.

    Attributes:
        uuid: Identificador único de la solicitud; también está en el
            log.
        item_cnt_month: Unidades estimadas para el mes.
        timestamp: Fecha y hora local de la solicitud
            (``YYYY-MM-DD HH:MM:SS``).
    """

    uuid: UUID
    item_cnt_month: float
    timestamp: str


class RespuestaFila(BaseModel):
    """Resultado de una fila de ``/predict_multiple_rows``.

    Attributes:
        uuid: Identificador único de la fila.
        item_cnt_month: Unidades estimadas, o ``null`` si la fila falló.
        timestamp: Fecha y hora del lote, igual en todas las filas.
        error: Motivo del fallo, o ``null`` si se predijo.
    """

    uuid: UUID
    item_cnt_month: float | None
    timestamp: str
    error: str | None = None


class RespuestaSalud(BaseModel):
    """Estado de la API.

    Attributes:
        estado: ``ok`` si el modelo está cargado; si no, ``error``.
        modelo_cargado: Indica si el pipeline se cargó.
        version: Versión de la API.
        ultimo_mes_historial: Último ``date_block_num`` con ventas en
            el historial del modelo, o ``null`` si no se cargó.
    """

    estado: str
    modelo_cargado: bool
    version: str
    ultimo_mes_historial: int | None = None
