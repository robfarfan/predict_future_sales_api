"""Carga del pipeline completo y predicción de ventas mensuales.

El pipeline se carga una sola vez por proceso. Para permitir que el
cliente envíe su propio historial (lags, precio, antigüedad) sin
reentrenar, la predicción se hace en dos tramos del mismo pipeline:

1. ``mapear`` y ``generar_lags`` crean las variables a partir del mes,
   la tienda, el producto y el historial de ventas interno.
2. Se reemplazan las variables que el cliente envió.
3. El resto de los pasos (imputación, codificación, outliers,
   transformación, escalado) y el modelo se aplican sin cambios.

Si el cliente no envía historial, el resultado es idéntico a llamar a
``predict`` sobre el ``.pkl``.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from app.core.config import obtener_configuracion
from app.esquemas.prediccion import (
    COLUMNAS_HISTORIAL,
    COLUMNAS_OBLIGATORIAS,
)
from future_sales.dataset import (
    LIMITE_INFERIOR,
    LIMITE_SUPERIOR,
    MAPA_TIENDAS,
)

Registro = dict[str, Any]

# ID que no existe en el catálogo ni en el historial. Los lags combinan
# los IDs en una sola llave entera, así que un ID inventado y grande
# podría coincidir con la llave de otro par; -1 nunca coincide.
ID_DESCONOCIDO = -1
MES_MAXIMO = 1_000
PASOS_HISTORIAL = 2
TEXTOS = ["categoria_principal", "ciudad", "tipo_tienda"]


class ModeloNoDisponible(RuntimeError):
    """El pipeline no se pudo cargar."""


class ErrorPrediccion(RuntimeError):
    """El pipeline falló o generó un valor no numérico o infinito."""


@dataclass
class Resultado:
    """Resultado de predecir un par tienda-producto.

    Attributes:
        valor: Unidades estimadas, o ``None`` si falló.
        error: Motivo del fallo, o ``None``.
        advertencias: Avisos para el log: IDs no vistos, valores
            imputados o predicción fuera del rango esperado.
    """

    valor: float | None = None
    error: str | None = None
    advertencias: list[str] = field(default_factory=list)


class ServicioPrediccion:
    """Pipeline completo listo para predecir.

    Args:
        pipeline: ``TransformedTargetRegressor`` ajustado en el proyecto
            de investigación (features + modelo + recorte).
    """

    def __init__(self, pipeline: TransformedTargetRegressor) -> None:
        pasos = pipeline.regressor_.named_steps
        features: Pipeline = pasos["features"]
        self.modelo = pasos["modelo"]
        self.crear_historial = features[:PASOS_HISTORIAL]
        self.preprocesar = features[PASOS_HISTORIAL:]

        mapeos = features.named_steps["mapear"].mapeos
        lags = features.named_steps["generar_lags"]
        codificador = features.named_steps["media_target"]
        self.ultimo_mes: int = lags.ultimo_mes_
        self.meses_calendario = set(mapeos["mes"][1])
        self.tiendas_catalogo = set(mapeos["ciudad"][1])
        self.items_catalogo = set(mapeos["item_category_id"][1])
        self.tiendas_vistas = set(lags.historial["shop_id"].unique())
        self.items_vistos = set(lags.historial["item_id"].unique())
        self.categorias_vistas = set(
            codificador.encoder_dict_["item_category_id"]
        )

    # ------------------------------------------------------- preparación
    def _preparar_ids(
        self, registro: Registro, resultado: Resultado
    ) -> dict[str, int]:
        """Deja el mes y los IDs en valores que el pipeline acepta.

        Args:
            registro: Columnas recibidas del par.
            resultado: Resultado donde se anotan las advertencias.

        Returns:
            ``date_block_num``, ``shop_id`` e ``item_id`` enteros.
        """
        avisos = resultado.advertencias
        mes = registro["date_block_num"]
        if mes is None:
            mes = self.ultimo_mes + 1
            avisos.append(f"date_block_num imputado con {mes}")
        elif mes not in self.meses_calendario:
            avisos.append(f"date_block_num {mes} fuera del calendario")
            mes = min(max(mes, -1), MES_MAXIMO)

        tienda = registro["shop_id"]
        if tienda is None:
            tienda = ID_DESCONOCIDO
            avisos.append("shop_id imputado como tienda desconocida")
        else:
            tienda = MAPA_TIENDAS.get(tienda, tienda)
            if tienda not in self.tiendas_vistas:
                avisos.append(f"shop_id {tienda} no visto en entrenamiento")
            if tienda not in self.tiendas_catalogo:
                tienda = ID_DESCONOCIDO

        producto = registro["item_id"]
        if producto is None:
            producto = ID_DESCONOCIDO
            avisos.append("item_id imputado como producto desconocido")
        else:
            if producto not in self.items_vistos:
                avisos.append(f"item_id {producto} no visto en entrenamiento")
            if producto not in self.items_catalogo:
                producto = ID_DESCONOCIDO
        return {"date_block_num": mes, "shop_id": tienda,
                "item_id": producto}

    @staticmethod
    def _valores_enviados(registro: Registro) -> dict[str, float]:
        """Variables de historial que reemplazan a las calculadas.

        Con la tienda o el producto en ``null`` no se sabe qué historial
        corresponde: esas ventas quedan como faltantes (y se imputan) en
        lugar de 0, que significaría "no vendió".

        Args:
            registro: Columnas recibidas del par.

        Returns:
            ``{variable: valor}``, con NaN en las que se imputan.
        """
        valores: dict[str, float] = {}
        if registro["shop_id"] is None:
            niveles = ("ventas_par_", "ventas_tienda_")
            valores |= {columna: math.nan for columna in COLUMNAS_HISTORIAL
                        if columna.startswith(niveles)}
        if registro["item_id"] is None:
            niveles = ("ventas_par_", "ventas_item_")
            valores |= {columna: math.nan for columna in COLUMNAS_HISTORIAL
                        if columna.startswith(niveles)}
        for columna in COLUMNAS_HISTORIAL:
            if columna in registro:
                valor = registro[columna]
                valores[columna] = math.nan if valor is None else float(valor)
        return valores

    def _crear_variables(
        self, registros: list[Registro], resultados: list[Resultado]
    ) -> pd.DataFrame:
        """Crea las variables del modelo antes de la imputación.

        Args:
            registros: Pares a predecir.
            resultados: Un resultado por par, donde se anotan las
                advertencias.

        Returns:
            Una fila por par, con las variables del historial y las que
            envió el cliente.
        """
        ids = pd.DataFrame(
            [self._preparar_ids(registro, resultado)
             for registro, resultado in zip(registros, resultados,
                                            strict=True)],
            columns=COLUMNAS_OBLIGATORIAS,
        )
        variables = self.crear_historial.transform(ids)

        enviados = [self._valores_enviados(registro)
                    for registro in registros]
        for columna in COLUMNAS_HISTORIAL:
            filas = [i for i, valores in enumerate(enviados)
                     if columna in valores]
            if filas:
                serie = variables[columna].to_numpy(np.float64).copy()
                serie[filas] = [enviados[i][columna] for i in filas]
                variables[columna] = serie.astype("float32")

        # Con pocas filas, una columna de texto vacía llega como número
        # y el imputador de categóricas no la reconocería.
        for columna in TEXTOS:
            variables[columna] = variables[columna].astype("str")
        self._anotar_imputados(variables, resultados)
        return variables

    def _anotar_imputados(
        self, variables: pd.DataFrame, resultados: list[Resultado]
    ) -> None:
        """Anota las categorías no vistas y los valores que se imputan.

        Args:
            variables: Variables antes de la imputación.
            resultados: Un resultado por par.
        """
        faltantes = variables.isna()
        categorias = variables["item_category_id"].to_numpy()
        for i, resultado in enumerate(resultados):
            categoria = categorias[i]
            if (not pd.isna(categoria)
                    and categoria not in self.categorias_vistas):
                resultado.advertencias.append(
                    f"item_category_id {int(categoria)} no vista en "
                    "entrenamiento"
                )
            imputadas = faltantes.columns[faltantes.iloc[i]].tolist()
            if imputadas:
                resultado.advertencias.append(
                    "valores imputados: " + ", ".join(imputadas)
                )

    # -------------------------------------------------------- predicción
    def _predecir_crudo(
        self, registros: list[Registro], resultados: list[Resultado]
    ) -> np.ndarray:
        """Aplica el pipeline y devuelve la salida sin recortar.

        Args:
            registros: Pares a predecir.
            resultados: Un resultado por par.

        Returns:
            Un valor por par, antes del recorte a [0, 20].

        Raises:
            ErrorPrediccion: Si el pipeline falla o no devuelve un valor
                por par.
        """
        try:
            variables = self._crear_variables(registros, resultados)
            valores = np.asarray(
                self.modelo.predict(self.preprocesar.transform(variables)),
                dtype=float,
            )
        except Exception as error:
            logger.exception("El pipeline falló al predecir")
            raise ErrorPrediccion("El modelo falló al predecir") from error
        if len(valores) != len(registros):
            raise ErrorPrediccion("El modelo no devolvió una predicción "
                                  "por fila")
        return valores

    def predecir_lote(self, registros: list[Registro]) -> list[Resultado]:
        """Predice varios pares; el fallo de uno no detiene a los demás.

        Args:
            registros: Pares validados, con las columnas recibidas.

        Returns:
            Un resultado por par, en el mismo orden.
        """
        resultados = [Resultado() for _ in registros]
        try:
            valores = self._predecir_crudo(registros, resultados)
        except ErrorPrediccion as error:
            if len(registros) == 1:
                resultados[0].error = str(error)
                return resultados
            # Una fila rompió el lote: se aísla prediciendo una por una.
            return [self.predecir_lote([registro])[0]
                    for registro in registros]

        for valor, resultado in zip(valores.tolist(), resultados,
                                    strict=True):
            # Se revisa antes del recorte, que convertiría inf en 20.
            if not math.isfinite(valor):
                resultado.error = (
                    "El modelo generó un valor no numérico o infinito"
                )
                continue
            if not LIMITE_INFERIOR <= valor <= LIMITE_SUPERIOR:
                resultado.advertencias.append(
                    f"predicción {valor:.4f} fuera del rango esperado "
                    f"[{LIMITE_INFERIOR:g}, {LIMITE_SUPERIOR:g}]; se "
                    "recorta"
                )
            resultado.valor = min(max(valor, LIMITE_INFERIOR),
                                  LIMITE_SUPERIOR)
        return resultados

    def predecir(self, registro: Registro) -> Resultado:
        """Predice un par, por el mismo camino que el lote.

        Args:
            registro: Par validado, con las columnas recibidas.

        Returns:
            El resultado del par.
        """
        return self.predecir_lote([registro])[0]


@lru_cache(maxsize=1)
def obtener_servicio_prediccion() -> ServicioPrediccion:
    """Carga el pipeline una sola vez por proceso.

    Si la carga falla no queda en caché, y se reintenta en la siguiente
    llamada.

    Returns:
        El servicio de predicción compartido.

    Raises:
        ModeloNoDisponible: Si no se puede leer el pipeline.
    """
    ruta = obtener_configuracion().ruta_modelo
    try:
        servicio = ServicioPrediccion(joblib.load(ruta))
    except Exception as error:
        logger.exception("No se pudo cargar el modelo")
        raise ModeloNoDisponible("No se pudo cargar el modelo") from error
    logger.info("Modelo cargado desde {}", ruta)
    return servicio
