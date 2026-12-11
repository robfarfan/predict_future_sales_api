# predict_future_sales_api

API FastAPI que sirve el modelo de ventas mensuales por tienda y producto (Predict Future Sales, 1C Company). Es la fase 3 del proyecto del curso Product Development (Universidad Galileo).

**Al iniciar una sesión, lee primero `CONTINUAR_SESION.md`.** Tiene el estado, las decisiones del usuario y los pendientes. Este archivo solo tiene el contexto que no cambia.

## Relación con los otros repos

Están en la misma carpeta (`Proyecto/`) y son independientes:

| Carpeta | Qué es | GitHub |
|---|---|---|
| `../future-sales` | Investigación: EDA, pipeline, entrenamiento | `robfarfan/future-sales-rf-pd-2026` |
| `predict_future_sales_api` (este) | API FastAPI | `robfarfan/predict_future_sales_api` |
| `../predict_future_sales_webapp` | Web app Streamlit | `robfarfan/predict_future_sales_webapp` |

- De `../future-sales` copia `models/pipeline_completo.pkl` y `future_sales/{features,dataset}.py`. El `.pkl` referencia esas clases por su ruta, así que el paquete debe llamarse `future_sales`.
- `future_sales/config.py` es distinto al original a propósito: el original reconfigura loguru.
- La web app consume los tres endpoints por HTTP. Si cambia el contrato, hay que cambiar `services/api.py` y `services/historial.py` allá.

## Entorno

- Conda `env_future_sales_api`, Python 3.11, instalado con `pip install -r requirements.txt`: `C:\Users\rfarfan\AppData\Local\anaconda3\envs\env_future_sales_api\python.exe`.
- scikit-learn, feature-engine, pandas, numpy, scipy y joblib deben coincidir con `env_future_sales`.

## Comandos (desde la raíz)

```bash
uvicorn app.main:app --reload                          # http://127.0.0.1:8000/docs
pytest
pycodestyle --max-line-length=79 app future_sales tests
```

## Reglas de trabajo del usuario

- **Preguntar, no asumir**, con opciones y una recomendación.
- **Código:** en español, PEP 8 a 79 columnas, type hints, docstrings estilo Google, loguru y pytest.
- **Dependencias:** versión fija en `requirements.txt`, en orden alfabético.
- **Git:** commit y push solo cuando el usuario lo pida, mostrando el mensaje; sin línea de atribución; rutas explícitas en `git add`; título corto y viñetas. No hay `gh`.
- **Traspaso:** al cerrar cada avance, actualiza `CONTINUAR_SESION.md`.
