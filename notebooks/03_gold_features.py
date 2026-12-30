# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold: variables del modelo
# MAGIC Lags y medias móviles con funciones de ventana de Spark, usando solo días anteriores.

# COMMAND ----------

import os, sys

def _project_root():
    """Localiza la carpeta que contiene el paquete m5, se lance desde donde se lance."""
    starts = [os.getcwd()]
    try:
        ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
        starts.append("/Workspace" + os.path.dirname(ctx.notebookPath().get()))
    except Exception:
        pass
    for start in starts:
        path = start
        while path != os.path.dirname(path):
            if os.path.isfile(os.path.join(path, "m5", "config.py")):
                return path
            path = os.path.dirname(path)
    raise RuntimeError("No encuentro la carpeta m5: abre el notebook dentro del proyecto")

sys.path.insert(0, _project_root())

from m5.config import get_params
from m5.transformations import build_features
p = get_params(dbutils)

# COMMAND ----------

features = build_features(spark.table(p.table("silver_sales")))
features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table("gold_features"))

display(spark.sql(f"""
    SELECT count(*) AS filas, count(DISTINCT item_id) AS productos,
           count(DISTINCT date) AS dias, min(date) AS desde, max(date) AS hasta
    FROM {p.table('gold_features')}
"""))
