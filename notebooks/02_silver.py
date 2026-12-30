# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver
# MAGIC Una fila por producto, tienda y día, con tipos correctos, precio y calendario.
# MAGIC Si falla un control de calidad, el notebook se detiene y el Job no continúa.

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
from m5.transformations import build_silver_sales, check_quality, quality_report
p = get_params(dbutils)

# COMMAND ----------

silver = build_silver_sales(
    spark.table(p.table("bronze_sales")),
    spark.table(p.table("bronze_calendar")),
    spark.table(p.table("bronze_prices")),
    p.stores, p.start_date,
)

# Los controles van antes de escribir: unos datos malos no pisan la última versión buena.
report = quality_report(silver)
print(report)
check_quality(report)

# COMMAND ----------

silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table("silver_sales"))
display(spark.table(p.table("silver_sales")).limit(10))
