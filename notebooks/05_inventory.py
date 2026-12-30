# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Recomendación de stock
# MAGIC Usa el modelo champion para prever los 28 días de test y calcula el stock con el modelo newsvendor.
# MAGIC Cada previsión es **a un día vista**: utiliza las ventas reales hasta el día anterior.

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
from m5.modeling import FEATURES, TARGET, newsvendor_stock, policy_summary, split_dates
p = get_params(dbutils)

if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

features = spark.table(p.table("gold_features"))
_, test_start = split_dates(features.agg(F.max("date")).first()[0])
test = (features.where(F.col("date") >= F.lit(str(test_start.date())).cast("date"))
        .select("date", "store_id", "item_id", TARGET, *FEATURES).toPandas())

model = mlflow.xgboost.load_model(f"models:/{p.model_name}@champion")
test["predicted_sales"] = np.clip(model.predict(test[FEATURES]), 0, None).astype(float)
test["recommended_stock"] = newsvendor_stock(test["predicted_sales"], test["rolling_std_28"])

output = test[["date", "store_id", "item_id", TARGET, "predicted_sales", "recommended_stock", "sell_price"]]
(spark.createDataFrame(output).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(p.table("gold_inventory_recommendations")))

# COMMAND ----------

# Coste simulado: cada unidad que sobra cuesta un 2 % del precio y cada una que falta, un 30 %.
args = (test[TARGET], test["sell_price"])
policies = spark.createDataFrame([
    policy_summary("ventas_hace_7_dias", test["lag_7"], *args),
    policy_summary("prevision_mas_20", np.round(test["predicted_sales"] * 1.2), *args),
    policy_summary("newsvendor", test["recommended_stock"], *args),
])
policies.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table("gold_policy_costs"))
display(policies.orderBy("total_cost"))
