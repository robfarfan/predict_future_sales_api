"""Pruebas del contrato de la API."""

from collections.abc import Iterator
from datetime import datetime
import math
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
import joblib
from loguru import logger
import numpy as np
import pandas as pd
import pytest

from app.api.rutas import salud
from app.api.rutas.prediccion import servicio_disponible
from app.core.config import obtener_configuracion
from app.esquemas.prediccion import COLUMNAS_OBLIGATORIAS
from app.main import app
from app.servicios.prediccion import (
    ModeloNoDisponible,
    Resultado,
    obtener_servicio_prediccion,
)

PAR = {"date_block_num": 34, "shop_id": 5, "item_id": 5037}
UNO, VARIOS = "/predict_one_row", "/predict_multiple_rows"


@pytest.fixture(scope="module")
def cliente() -> Iterator[TestClient]:
    """Cliente con el modelo cargado."""
    with TestClient(app) as cliente_prueba:
        yield cliente_prueba


@pytest.fixture
def avisos() -> Iterator[list[str]]:
    """Mensajes que la API escribe en el log durante la prueba."""
    mensajes: list[str] = []
    sink = logger.add(lambda m: mensajes.append(str(m)), level="INFO")
    yield mensajes
    logger.remove(sink)


def predecir(cliente: TestClient, **cambios: Any) -> float:
    """Predice PAR con cambios y devuelve las unidades."""
    respuesta = cliente.post(UNO, json=PAR | cambios)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["item_cnt_month"]


def test_health(cliente: TestClient) -> None:
    """Con el modelo cargado responde 200."""
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["modelo_cargado"] is True
    assert respuesta.json()["ultimo_mes_historial"] == 33


def test_formato_de_la_respuesta(cliente: TestClient) -> None:
    """Un par devuelve exactamente uuid, predicción y fecha."""
    cuerpo = cliente.post(UNO, json=PAR).json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    assert UUID(cuerpo["uuid"]).version == 4
    datetime.strptime(cuerpo["timestamp"], "%Y-%m-%d %H:%M:%S")
    otro = cliente.post(UNO, json=PAR).json()
    assert otro["uuid"] != cuerpo["uuid"]
    assert otro["item_cnt_month"] == cuerpo["item_cnt_month"]


def test_coincide_con_el_pkl(cliente: TestClient) -> None:
    """Sin historial, la API da lo mismo que predict sobre el .pkl."""
    pipeline = joblib.load(obtener_configuracion().ruta_modelo)
    pares = [{"date_block_num": m, "shop_id": t, "item_id": i}
             for m in (20, 33, 34) for t in (5, 12, 31, 57)
             for i in (5037, 2808, 20949, 5320)]
    esperado = pipeline.predict(pd.DataFrame(pares)[COLUMNAS_OBLIGATORIAS])
    filas = cliente.post(VARIOS, json=pares).json()
    obtenido = [fila["item_cnt_month"] for fila in filas]
    assert np.allclose(obtenido, esperado, atol=1e-4)
    uno_a_uno = [cliente.post(UNO, json=p).json()["item_cnt_month"]
                 for p in pares]
    assert uno_a_uno == obtenido


def test_historial_enviado_se_usa(cliente: TestClient) -> None:
    """Más ventas recientes suben la predicción; ausente usa el propio."""
    base = predecir(cliente)
    assert predecir(cliente, ventas_par_lag_1=10) > base
    # El historial real del par en octubre de 2015 es 0.
    assert predecir(cliente, ventas_par_lag_1=0) == base


def test_historial_null_se_imputa(
    cliente: TestClient, avisos: list[str]
) -> None:
    """Un historial en null se imputa y queda en el log."""
    predecir(cliente, precio_item_previo=None)
    assert any("valores imputados" in a and "precio_item_previo" in a
               for a in avisos)


@pytest.mark.parametrize("columna", COLUMNAS_OBLIGATORIAS)
def test_obligatoria_acepta_null_pero_no_falta(
    cliente: TestClient, avisos: list[str], columna: str
) -> None:
    """null se imputa con aviso; si la columna no viene, 422."""
    predecir(cliente, **{columna: None})
    assert any(f"{columna} imputado" in aviso for aviso in avisos)
    incompleto = {k: v for k, v in PAR.items() if k != columna}
    respuesta = cliente.post(UNO, json=incompleto)
    assert respuesta.status_code == 422
    detalle = respuesta.json()["detail"][0]
    assert detalle["loc"][-1] == columna
    assert detalle["msg"] == "falta la columna obligatoria"


def test_todo_null(cliente: TestClient) -> None:
    """Las tres columnas en null igual devuelven una predicción."""
    nulos = dict.fromkeys(COLUMNAS_OBLIGATORIAS)
    assert cliente.post(UNO, json=nulos).status_code == 200


@pytest.mark.parametrize("cambio", [
    {"shop_id": "cinco"}, {"shop_id": "5"}, {"item_id": True},
    {"item_id": 10.5}, {"ventas_par_lag_1": "tres"}, {"shop_id": [5]},
])
def test_valor_no_numerico_da_422(
    cliente: TestClient, cambio: dict[str, Any]
) -> None:
    """Texto, booleano o decimal en un ID dan 422 con la causa."""
    respuesta = cliente.post(UNO, json=PAR | cambio)
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["loc"][-1] in cambio


def test_nan_en_el_json_da_422(cliente: TestClient) -> None:
    """NaN no es JSON válido y no debe provocar un 500."""
    texto = ('{"date_block_num": 34, "shop_id": 5, "item_id": 5037, '
             '"precio_item_previo": NaN}')
    respuesta = cliente.post(
        UNO, content=texto, headers={"Content-Type": "application/json"})
    assert respuesta.status_code == 422


def test_entero_como_decimal_y_columnas_extra(cliente: TestClient) -> None:
    """5.0 equivale a 5 y las columnas adicionales se ignoran."""
    assert predecir(cliente, shop_id=5.0, color="rojo") == predecir(cliente)


def test_ids_no_vistos_advierten(
    cliente: TestClient, avisos: list[str]
) -> None:
    """Un ID no visto se predice y queda en el log."""
    predecir(cliente, shop_id=999)
    predecir(cliente, item_id=10**25)
    texto = " ".join(avisos)
    assert "shop_id 999 no visto" in texto
    assert f"item_id {10**25} no visto" in texto


def test_id_inventado_no_toma_ventas_de_otro_par(
    cliente: TestClient
) -> None:
    """Un ID fuera del catálogo no coincide con la llave de otro par."""
    # (tienda 30, 20949 + 100000) tendría la llave de (31, 20949), que
    # vende cientos de bolsas al mes.
    colision = predecir(cliente, shop_id=30, item_id=20949 + 100_000)
    inventado = predecir(cliente, shop_id=30, item_id=777_777)
    assert colision == inventado


def test_tienda_duplicada_se_unifica(cliente: TestClient) -> None:
    """Las tiendas 0 y 57 son la misma (decisión del EDA)."""
    assert predecir(cliente, shop_id=0) == predecir(cliente, shop_id=57)


@pytest.mark.parametrize("mes", [-5, 0, 35, 10**20])
def test_mes_raro_no_se_rechaza(cliente: TestClient, mes: int) -> None:
    """La API advierte, pero responde."""
    assert 0 <= predecir(cliente, date_block_num=mes) <= 20


def test_lote_mixto(cliente: TestClient) -> None:
    """Las filas inválidas traen su error y las demás se predicen."""
    filas = [PAR, {"shop_id": 5, "item_id": 1}, "hola", None,
             PAR | {"shop_id": "x"}, PAR]
    respuesta = cliente.post(VARIOS, json=filas)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert [f["error"] is None for f in cuerpo] == [
        True, False, False, False, False, True]
    assert cuerpo[1]["item_cnt_month"] is None
    assert "date_block_num: falta" in cuerpo[1]["error"]
    assert "se esperaba un objeto JSON" in cuerpo[2]["error"]
    assert cuerpo[0]["item_cnt_month"] == predecir(cliente)
    assert len({f["timestamp"] for f in cuerpo}) == 1
    assert len({f["uuid"] for f in cuerpo}) == len(filas)


@pytest.mark.parametrize("cuerpo", [
    [], PAR, "texto", {"pares": [PAR]}, [PAR] * 1001,
])
def test_lote_invalido_da_422(cliente: TestClient, cuerpo: Any) -> None:
    """No es arreglo, está vacío o pasa de 1,000 pares."""
    assert cliente.post(VARIOS, json=cuerpo).status_code == 422


def test_lote_de_mil(cliente: TestClient) -> None:
    """El máximo permitido se predice completo."""
    cuerpo = cliente.post(VARIOS, json=[PAR] * 1000).json()
    assert len(cuerpo) == 1000


class ModeloRoto:
    """Modelo falso que devuelve siempre el mismo valor."""

    def __init__(self, valor: float) -> None:
        self.valor = valor

    def predict(self, datos: pd.DataFrame) -> np.ndarray:
        """Devuelve el valor fijo en cada fila."""
        return np.full(len(datos), self.valor)


@pytest.mark.parametrize("valor", [math.nan, math.inf, -math.inf])
def test_valor_no_finito(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch, valor: float
) -> None:
    """500 en un par; error por fila en el lote."""
    monkeypatch.setattr(obtener_servicio_prediccion(), "modelo",
                        ModeloRoto(valor))
    respuesta = cliente.post(UNO, json=PAR)
    assert respuesta.status_code == 500
    assert "no numérico o infinito" in respuesta.json()["detail"]
    fila = cliente.post(VARIOS, json=[PAR]).json()[0]
    assert fila["item_cnt_month"] is None and fila["error"]


def test_fuera_de_rango_se_recorta_con_aviso(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch,
    avisos: list[str],
) -> None:
    """Una salida de 35 se recorta a 20 y queda en el log."""
    monkeypatch.setattr(obtener_servicio_prediccion(), "modelo",
                        ModeloRoto(35.0))
    assert predecir(cliente) == 20.0
    assert any("fuera del rango esperado" in aviso for aviso in avisos)


def test_una_fila_que_rompe_el_pipeline_no_detiene_el_lote(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si el lote falla, se aísla la fila culpable."""
    servicio = obtener_servicio_prediccion()
    original = servicio._crear_variables

    def fallar(registros: list[dict], resultados: list[Resultado]) -> Any:
        if any(r["item_id"] == 13 for r in registros):
            raise RuntimeError("detalle interno")
        return original(registros, resultados)

    monkeypatch.setattr(servicio, "_crear_variables", fallar)
    cuerpo = cliente.post(VARIOS, json=[PAR, PAR | {"item_id": 13}]).json()
    assert cuerpo[0]["error"] is None
    assert cuerpo[1]["error"] == "El modelo falló al predecir"


def test_modelo_no_disponible_da_503(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sin modelo, /health y las predicciones responden 503."""
    def sin_modelo() -> None:
        raise ModeloNoDisponible("no está")

    monkeypatch.setattr("app.api.rutas.prediccion"
                        ".obtener_servicio_prediccion", sin_modelo)
    monkeypatch.setattr(salud, "obtener_servicio_prediccion", sin_modelo)
    assert servicio_disponible  # la dependencia usa la función anterior
    assert cliente.post(UNO, json=PAR).status_code == 503
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 503
    assert respuesta.json()["modelo_cargado"] is False


def test_el_log_lleva_el_uuid(
    cliente: TestClient, avisos: list[str]
) -> None:
    """Cada solicitud se puede rastrear por su uuid."""
    uuid = cliente.post(UNO, json=PAR).json()["uuid"]
    assert any(uuid in aviso for aviso in avisos)


def test_documentacion(cliente: TestClient) -> None:
    """Swagger está en /docs y describe los tres endpoints."""
    assert cliente.get("/docs").status_code == 200
    assert {UNO, VARIOS, "/health"} <= set(
        cliente.get("/openapi.json").json()["paths"])
