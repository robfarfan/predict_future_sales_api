"""Operadores del pipeline, copiados del proyecto de investigación.

El archivo ``.pkl`` guarda el pipeline por referencia: al cargarlo,
Python busca ``future_sales.features.Mapper`` y
``future_sales.features.GeneradorLags``. Por eso este paquete debe
existir con el mismo nombre. ``features.py`` y ``dataset.py`` son copias
sin cambios; si cambian en el proyecto de investigación, hay que
copiarlos de nuevo junto con el modelo.
"""
