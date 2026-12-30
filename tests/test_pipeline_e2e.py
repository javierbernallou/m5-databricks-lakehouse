"""Ejecuta los notebooks 01 a 06 en Spark local con datos sintéticos (Parquet en lugar de Delta)."""
import json
from types import SimpleNamespace

import mlflow
import pytest
from conftest import ROOT
from make_sample_data import make_sample


class FakeWidgets:
    def __init__(self, values):
        self.values = values

    def text(self, key, default):
        self.values.setdefault(key, default)

    def get(self, key):
        return self.values[key]


def run_notebook(name, spark, values):
    lines = (ROOT / "notebooks" / name).read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.startswith("# MAGIC"))
    dbutils = SimpleNamespace(widgets=FakeWidgets(values),
                              library=SimpleNamespace(restartPython=lambda: None))
    exec(compile(code, name, "exec"), {"spark": spark, "dbutils": dbutils, "display": lambda df: df.show()})


def test_pipeline(spark, workdir, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{workdir}/mlflow.db")
    mlflow.create_experiment("m5-inventory-forecast", artifact_location=(workdir / "artifacts").as_uri())
    make_sample(workdir / "raw", last_sales_day=299)
    spark.sql("CREATE SCHEMA IF NOT EXISTS m5_forecast")
    values = {"catalog": "spark_catalog", "raw_path": str(workdir / "raw"), "start_date": "2015-08-01"}
    notebooks = ["01_bronze.py", "02_silver.py", "03_gold_features.py", "04_train.py", "05_inventory.py",
                 "06_dashboard.py"]
    for name in notebooks + ["04_train.py"]:   # la segunda vuelta prueba la comparación con el champion
        run_notebook(name, spark, values)

    rec = spark.table("m5_forecast.gold_inventory_recommendations")
    assert rec.count() == 40 * 28
    assert rec.where("recommended_stock < 0 OR predicted_sales < 0").count() == 0
    assert spark.table("m5_forecast.gold_policy_costs").count() == 3
    results = {r.model: r for r in spark.table("m5_forecast.gold_model_results").collect()}
    assert len(results) == 3 and sum(r.selected for r in results.values()) == 1
    client = mlflow.MlflowClient()
    assert client.get_model_version_by_alias("spark_catalog.m5_forecast.demand_forecaster", "champion")

    assert spark.table("m5_forecast.gold_daily_status").count() == rec.count()
    assert spark.table("m5_forecast.gold_next_day").count() == 40
    check_dashboard(spark)


def check_dashboard(spark):
    """Cada consulta del dashboard se ejecuta y devuelve las columnas que usan sus gráficos."""
    dash = json.loads((ROOT / "dashboards" / "m5_dashboard.lvdash.json").read_text(encoding="utf-8"))
    spark.sql("USE m5_forecast")
    columns, params = {}, {}
    for ds in dash["datasets"]:
        args = {p["keyword"]: p["defaultSelection"]["values"]["values"][0]["value"] for p in ds.get("parameters", [])}
        df = spark.sql("".join(ds["queryLines"]), args=args)
        df.collect()
        columns[ds["name"]], params[ds["name"]] = set(df.columns), set(args)
        if "categoria" in args:
            assert spark.sql("".join(ds["queryLines"]), args=args | {"categoria": "FOODS"}).columns == df.columns
    for page in dash["pages"]:
        for item in page["layout"]:
            for q in item["widget"].get("queries", []):
                query = q["query"]
                used = {f["name"] for f in query.get("fields", []) if not f["name"].endswith("_associativity")}
                assert used <= columns[query["datasetName"]], (item["widget"]["name"], used)
                assert {p["keyword"] for p in query.get("parameters", [])} <= params[query["datasetName"]]
