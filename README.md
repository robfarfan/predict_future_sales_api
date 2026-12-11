# Predict Future Sales API

API con [FastAPI](https://fastapi.tiangolo.com/) que estima las unidades que venderá un producto en una tienda durante un mes (`item_cnt_month`). Expone el pipeline completo entrenado en el proyecto de investigación [future-sales-rf-pd-2026](https://github.com/robfarfan/future-sales-rf-pd-2026), con datos de la competencia *Predict Future Sales* de Kaggle (1C Company).

| Pieza | Repositorio | Puerto |
|---|---|---|
| Investigación (notebooks y modelo) | [future-sales-rf-pd-2026](https://github.com/robfarfan/future-sales-rf-pd-2026) | — |
| **API de predicción** | este | 8000 |
| Web app | [predict_future_sales_webapp](https://github.com/robfarfan/predict_future_sales_webapp) | 8501 |

## Levantar el API

Requiere **Python 3.11**. Las versiones de `requirements.txt` son las mismas del entrenamiento: con otras, el modelo puede no cargar o predecir distinto.

```bash
git clone https://github.com/robfarfan/predict_future_sales_api.git
cd predict_future_sales_api

# Entorno (conda o venv)
conda create -n env_future_sales_api python=3.11 -y
conda activate env_future_sales_api

pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000
```

La documentación interactiva (Swagger) está en http://127.0.0.1:8000/docs.

### El modelo

`models/pipeline_completo.pkl` (28.6 MB) **está incluido en el repositorio**; no hay que descargar nada. Para actualizarlo:

1. En el proyecto de investigación, ejecuta los notebooks 02 a 04.
2. Copia `models/pipeline_completo.pkl` a la carpeta `models/` de este repo.
3. Si cambiaron `future_sales/features.py` o `future_sales/dataset.py`, cópialos también: el `.pkl` los necesita para cargarse.
4. Ejecuta `pytest`.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| POST | `/predict_one_row` | Predice las ventas mensuales de un par tienda-producto |
| POST | `/predict_multiple_rows` | Predice de 1 a 1,000 pares |
| GET | `/health` | Indica que el API está activo y que el modelo se cargó |

### Columnas de entrada

Un objeto JSON plano. Las **3 primeras son obligatorias**: deben venir siempre, aunque su valor sea `null`.

Las 14 de historial son **opcionales**, porque el modelo lleva dentro el historial de ventas hasta octubre de 2015:

| Si la columna… | El API… |
|---|---|
| no viene | la calcula con el historial del modelo |
| viene con un número | usa ese número (sirve para explorar escenarios) |
| viene en `null` | la imputa |

Las columnas que no están en la tabla se ignoran.

| Columna | Descripción | Tipo | Valores válidos |
|---|---|---|---|
| `date_block_num` **(obligatoria)** | Mes a predecir: 0 = enero de 2013, 34 = noviembre de 2015 | entero o `null` | 12 a 34. `null` equivale a 34 |
| `shop_id` **(obligatoria)** | Tienda | entero o `null` | 0 a 59 |
| `item_id` **(obligatoria)** | Producto | entero o `null` | 0 a 22169 |
| `ventas_par_lag_1` | Unidades del producto en la tienda hace 1 mes | número o `null` | ≥ 0; el modelo trata igual 20 o más |
| `ventas_par_lag_2` | Igual, hace 2 meses | número o `null` | ≥ 0 |
| `ventas_par_lag_3` | Igual, hace 3 meses | número o `null` | ≥ 0 |
| `ventas_par_lag_6` | Igual, hace 6 meses | número o `null` | ≥ 0 |
| `ventas_par_lag_12` | Igual, hace 12 meses | número o `null` | ≥ 0 |
| `ventas_item_lag_1` | Unidades del producto en todas las tiendas hace 1 mes | número o `null` | ≥ 0 |
| `ventas_item_lag_2` | Igual, hace 2 meses | número o `null` | ≥ 0 |
| `ventas_tienda_lag_1` | Unidades totales de la tienda hace 1 mes | número o `null` | ≥ 0 |
| `ventas_categoria_lag_1` | Unidades de la categoría del producto en toda la cadena hace 1 mes | número o `null` | ≥ 0 |
| `ventas_tienda_categoria_lag_1` | Unidades de la categoría en la tienda hace 1 mes | número o `null` | ≥ 0 |
| `ventas_tienda_categoria_lag_2` | Igual, hace 2 meses | número o `null` | ≥ 0 |
| `precio_item_previo` | Último precio medio conocido del producto, en rublos | número o `null` | > 0 |
| `meses_desde_lanzamiento_item` | Meses desde la primera venta del producto | número o `null` | ≥ 1; `null` si es nuevo |
| `meses_desde_primera_venta_par` | Meses desde la primera venta del producto en la tienda | número o `null` | ≥ 1; `null` si nunca se vendió ahí |

El API no rechaza valores fuera de la columna "Valores válidos": advierte en el log y responde igual. Tampoco revisa la coherencia entre columnas; eso lo hace la web app.

### `POST /predict_one_row`

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"date_block_num": 34, "shop_id": 5, "item_id": 5037}'
```

En PowerShell:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict_one_row -ContentType "application/json" -Body '{"date_block_num": 34, "shop_id": 5, "item_id": 5037}'
```

Respuesta (200):

```json
{
  "uuid": "707e8a0a-b61b-4377-9721-a1121e477ff9",
  "item_cnt_month": 0.5174,
  "timestamp": "2026-12-11 08:47:39"
}
```

`item_cnt_month` está entre 0 y 20: el modelo se entrenó con el target recortado a ese rango, como en Kaggle.

### `POST /predict_multiple_rows`

Recibe un **arreglo** de 1 a 1,000 pares y devuelve un resultado por par, en el mismo orden. Una fila inválida no detiene el lote:

```bash
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{"date_block_num": 34, "shop_id": 5, "item_id": 5037}, {"date_block_num": 34, "shop_id": 5}]'
```

```json
[
  {"uuid": "…", "item_cnt_month": 0.5174, "timestamp": "2026-12-11 08:47:39", "error": null},
  {"uuid": "…", "item_cnt_month": null, "timestamp": "2026-12-11 08:47:39", "error": "item_id: falta la columna obligatoria"}
]
```

### Errores

| Código | Cuándo |
|---|---|
| 422 | Falta una columna obligatoria, una columna numérica trae texto o, en el lote, el cuerpo no es un arreglo, está vacío o tiene más de 1,000 pares. `detail` trae la causa |
| 500 | El modelo falló o generó un valor no numérico o infinito |
| 503 | El modelo no se pudo cargar (también en `/health`) |

## Registro

`logs/api.log` guarda cada solicitud con su `uuid` y sus advertencias: IDs o categorías no vistos en el entrenamiento, valores imputados y predicciones fuera del rango esperado. Rota al llegar a 10 MB y no se sube al repositorio.

```
2026-12-11 08:47:39 | INFO    | uuid=707e… | /predict_one_row | entrada={…} | item_cnt_month=0.5174
2026-12-11 08:47:39 | WARNING | uuid=707e… | valores imputados: precio_item_previo
```

## Cómo predice

1. Los pasos `mapear` y `generar_lags` del pipeline crean las variables a partir del mes, la tienda, el producto y el historial interno.
2. Las columnas de historial que envió el cliente reemplazan a las calculadas.
3. El resto del pipeline y el modelo se aplican sin cambios.

Sin columnas de historial, el resultado es idéntico al del `.pkl`: se comprobó con las 214,200 filas de `test.csv`.

## Estructura

```
app/
├── main.py            <- app de FastAPI; carga el modelo una vez al iniciar
├── api/rutas/         <- endpoints (salud.py, prediccion.py)
├── api/errores.py     <- errores 422 con mensajes en español
├── core/              <- configuración y logging
├── esquemas/          <- modelos Pydantic de entrada y salida
└── servicios/         <- carga del modelo y predicción
future_sales/          <- operadores que el .pkl necesita para cargarse
models/                <- pipeline_completo.pkl
logs/                  <- api.log
tests/                 <- pytest
```

La configuración (ruta del modelo, log, máximo de pares) se cambia con variables de entorno o un archivo `.env`; ver `.env.example`.

## Pruebas

```bash
pytest
pycodestyle --max-line-length=79 app future_sales tests
```
