# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Preparación
# MAGIC Crea el esquema y el volumen. Se ejecuta **una sola vez**, antes de subir los CSV.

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
p = get_params(dbutils)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {p.catalog}.{p.schema} COMMENT 'Previsión de demanda M5'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {p.catalog}.{p.schema}.raw COMMENT 'CSV originales de M5'")

# COMMAND ----------

# Vuelve a ejecutar esta celda después de subir los ficheros: deben salir los tres como OK.
present = {f.name for f in dbutils.fs.ls(p.raw_path)}
for name in ("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv"):
    print(f"{'OK   ' if name in present else 'FALTA'} {p.raw_path}/{name}")
