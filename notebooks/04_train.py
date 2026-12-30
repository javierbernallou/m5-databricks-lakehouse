# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Entrenamiento con MLflow y Unity Catalog
# MAGIC 1. Separa por fechas: entrenamiento, 28 días de validación y 28 días de test.
# MAGIC 2. Compara un baseline (ventas de hace 7 días) con dos XGBoost.
# MAGIC 3. Elige con **validación**. El test solo se usa para informar del resultado.
# MAGIC 4. Registra el modelo y le da el alias champion solo si mejora al baseline y al champion actual.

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
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from xgboost import XGBRegressor

from m5.config import get_params
from m5.modeling import FEATURES, TARGET, regression_metrics, temporal_split
p = get_params(dbutils)

# COMMAND ----------

if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    user = spark.sql("SELECT current_user()").first()[0]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(f"/Users/{user}/m5-inventory-forecast")
else:
    mlflow.set_experiment("m5-inventory-forecast")

pdf = (spark.table(p.table("gold_features"))
       .select("date", "store_id", "item_id", TARGET, *FEATURES).toPandas())
train, valid, test = temporal_split(pdf)
for name, part in (("train", train), ("valid", valid), ("test", test)):
    print(f"{name}: {len(part):,} filas, {part['date'].min()} a {part['date'].max()}")

# COMMAND ----------

COMMON = dict(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", eval_metric="rmse",
              early_stopping_rounds=30, random_state=42, n_jobs=-1)
CANDIDATES = {
    "xgb_squared_error": dict(objective="reg:squarederror"),
    # Tweedie se adapta a ventas con muchos ceros y algunos picos.
    "xgb_tweedie": dict(objective="reg:tweedie", tweedie_variance_power=1.1),
}

def log_metrics(split, y, pred):
    metrics = {f"{split}_{k}": v for k, v in regression_metrics(y, pred).items()}
    mlflow.log_metrics(metrics)
    return metrics

results, models = [], {}

with mlflow.start_run(run_name="baseline_lag_7") as run:
    row = {"model": "baseline_lag_7", "run_id": run.info.run_id}
    row |= log_metrics("valid", valid[TARGET], valid["lag_7"])
    row |= log_metrics("test", test[TARGET], test["lag_7"])
    results.append(row)

for name, extra in CANDIDATES.items():
    with mlflow.start_run(run_name=name) as run:
        params = COMMON | extra
        model = XGBRegressor(**params)
        model.fit(train[FEATURES], train[TARGET],
                  eval_set=[(valid[FEATURES], valid[TARGET])], verbose=False)
        mlflow.log_params(params | {"stores": ",".join(p.stores), "start_date": p.start_date,
                                    "best_iteration": model.best_iteration})
        pred = {s: np.clip(model.predict(d[FEATURES]), 0, None)
                for s, d in (("valid", valid), ("test", test))}
        row = {"model": name, "run_id": run.info.run_id}
        row |= log_metrics("valid", valid[TARGET], pred["valid"])
        row |= log_metrics("test", test[TARGET], pred["test"])
        info = mlflow.xgboost.log_model(
            model, name="model",
            signature=infer_signature(train[FEATURES].head(100), pred["valid"][:100]))
        results.append(row)
        models[name] = info.model_uri

# COMMAND ----------

# Se elige por RMSE porque el stock parte de la demanda media esperada. En productos con
# muchos ceros, optimizar MAE empuja a predecir 0 y deja la tienda sin existencias.
baseline = results[0]
best = min(results[1:], key=lambda r: r["valid_rmse"])
if best["valid_rmse"] >= baseline["valid_rmse"]:
    raise RuntimeError("Ningún modelo mejora al baseline: no se registra nada")

client = MlflowClient()
version = mlflow.register_model(models[best["model"]], p.model_name).version

try:
    champion = client.get_model_version_by_alias(p.model_name, "champion")
except Exception:  # primera ejecución: todavía no hay champion
    champion = None

champion_rmse = float("inf")
if champion:
    current = mlflow.xgboost.load_model(f"models:/{p.model_name}@champion")
    champion_pred = np.clip(current.predict(valid[FEATURES]), 0, None)
    champion_rmse = regression_metrics(valid[TARGET], champion_pred)["rmse"]

if best["valid_rmse"] <= champion_rmse:
    client.set_registered_model_alias(p.model_name, "champion", version)
    print(f"Versión {version} ({best['model']}) es el nuevo champion")
else:
    print(f"Se mantiene el champion v{champion.version}: RMSE {champion_rmse:.4f} < {best['valid_rmse']:.4f}")

# COMMAND ----------

results_df = spark.createDataFrame([{**r, "selected": r["model"] == best["model"]} for r in results])
results_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(p.table("gold_model_results"))
display(results_df.select("model", "valid_rmse", "test_rmse", "test_mae", "test_wape", "test_bias", "selected"))
