# API: estado y próximos pasos

> Léelo al inicio de cada sesión y actualízalo al cerrar cada avance.

## Estado actual

- ✅ `/predict_one_row`, `/predict_multiple_rows` y `/health`, según la consigna (`../Prompt Proyecto Fase 3 API WebApp Predict_Future Sales.docx`).
- ✅ 39 pruebas con pytest.
- ✅ Validación completa: las 214,200 filas de `test.csv` por HTTP dan lo mismo que `predicciones_test.csv` de la fase 2 (diferencia máxima de 5e-5, por el redondeo a 4 decimales), en 28 segundos.

## Decisiones

| Tema | Decisión |
|---|---|
| Contrato (usuario) | 3 columnas obligatorias (aceptan `null`) y 14 de historial opcionales: ausente = se calcula; con valor = se usa; `null` = se imputa |
| Nombre del repo (usuario) | `predict_future_sales_api`, público |
| Modelo | Versionado en el repo (28.6 MB) |
| `shop_id` o `item_id` en `null` | Se tratan como tienda o producto desconocido, y los lags que dependen de él quedan faltantes (se imputan) |
| ID fuera del catálogo | Se cambia por -1 antes del pipeline. `GeneradorLags` combina los IDs en una sola llave y un ID grande podía coincidir con el de otro par |
| Texto en columna numérica | 422, también si es un número entre comillas (`"5"`) |
| Valor no finito | Se revisa **antes** del recorte a [0, 20], que convertiría infinito en 20 |
| Lote con una fila que rompe el pipeline | Se predicen una por una para aislarla |
| `/health` sin modelo | 503 con `modelo_cargado: false` |

## Pendientes

- Ninguno de la consigna. Ideas: contenedor Docker, autenticación, registro de modelos con MLflow.
