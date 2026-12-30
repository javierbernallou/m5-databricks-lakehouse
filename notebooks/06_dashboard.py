# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Tablas para el dashboard
# MAGIC - `gold_daily_status`: venta, previsión, baseline, stock y estado de cada producto y día de test.
# MAGIC - `gold_next_day`: previsión y stock para el día siguiente a la última venta.
# MAGIC - `gold_feature_importance`: cuánto pesa cada variable en el modelo.

# COMMAND ----------

# MAGIC %pip install -q "mlflow>=3,<4" "xgboost>=3,<4" scikit-learn

# COMMAND ----------

dbutils.library.restartPython()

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

import mlflow
import numpy as np
from pyspark.sql import functions as F

from m5.config import get_params
from m5.modeling import FEATURES, newsvendor_stock
from m5.transformations import add_status, build_next_day_features
p = get_params(dbutils)

if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    mlflow.set_registry_uri("databricks-uc")

def save(df, table):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table(table))

# COMMAND ----------

# lag_7 es el baseline: guardarlo aquí permite compararlo con el modelo en cualquier gráfico.
KEYS = ["date", "store_id", "item_id"]
context = spark.table(p.table("gold_features")).select(
    *KEYS, "cat_id", "dept_id", "event_name", F.col("lag_7").cast("double").alias("baseline_sales"))
daily = add_status(spark.table(p.table("gold_inventory_recommendations")).join(context, KEYS))

expected = spark.table(p.table("gold_inventory_recommendations")).count()
if daily.count() != expected:
    raise ValueError("El cruce ha perdido o duplicado filas")

save(daily, "gold_daily_status")
display(spark.table(p.table("gold_daily_status")).groupBy("status").count())

# COMMAND ----------

model = mlflow.xgboost.load_model(f"models:/{p.model_name}@champion")

next_day = build_next_day_features(
    spark.table(p.table("silver_sales")),
    spark.table(p.table("bronze_calendar")),
    spark.table(p.table("bronze_prices")),
).select("date", "store_id", "item_id", "cat_id", "dept_id", *FEATURES).toPandas()

next_day["predicted_sales"] = np.clip(model.predict(next_day[FEATURES]), 0, None).astype(float)
next_day["recommended_stock"] = newsvendor_stock(next_day["predicted_sales"], next_day["rolling_std_28"])
save(spark.createDataFrame(next_day[["date", "store_id", "item_id", "cat_id", "dept_id",
                                     "predicted_sales", "recommended_stock", "sell_price"]]), "gold_next_day")

# COMMAND ----------

# Ganancia media de cada variable, normalizada para que todas sumen 1.
importance = [(name, float(value)) for name, value in zip(FEATURES, model.feature_importances_)]
save(spark.createDataFrame(importance, "feature string, importance double"), "gold_feature_importance")
display(spark.table(p.table("gold_feature_importance")).orderBy(F.desc("importance")))
