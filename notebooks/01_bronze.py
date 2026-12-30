# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze
# MAGIC Copia fiel de los CSV en tablas Delta. Todo se guarda como texto, con fecha y fichero de origen.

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

from pyspark.sql import functions as F
from m5.config import get_params
p = get_params(dbutils)

# COMMAND ----------

SOURCES = {
    "bronze_calendar": "calendar.csv",
    "bronze_prices": "sell_prices.csv",
    "bronze_sales": "sales_train_evaluation.csv",
}

for table, filename in SOURCES.items():
    df = (
        spark.read.option("header", True).csv(f"{p.raw_path}/{filename}")
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table(table))
    print(f"{p.table(table)}: {spark.table(p.table(table)).count():,} filas")
