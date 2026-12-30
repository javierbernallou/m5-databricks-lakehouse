"""Parámetros compartidos por todos los notebooks (se pueden sobrescribir desde el Job)."""
from dataclasses import dataclass

DEFAULTS = {
    "catalog": "workspace",       # catálogo por defecto en Databricks Free Edition
    "schema": "m5_forecast",
    "raw_path": "",               # vacío -> /Volumes/<catalog>/<schema>/raw
    "stores": "CA_1",             # lista separada por comas: CA_1,CA_2
    "start_date": "2015-01-01",   # recorta el histórico para no agotar la cuota gratuita
}


@dataclass(frozen=True)
class Params:
    catalog: str
    schema: str
    raw_path: str
    stores: tuple
    start_date: str

    def table(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    @property
    def model_name(self) -> str:
        return self.table("demand_forecaster")


def get_params(dbutils) -> Params:
    values = {}
    for key, default in DEFAULTS.items():
        dbutils.widgets.text(key, default)
        values[key] = dbutils.widgets.get(key).strip()
    raw_path = values["raw_path"] or f"/Volumes/{values['catalog']}/{values['schema']}/raw"
    stores = tuple(s.strip() for s in values["stores"].split(",") if s.strip())
    if not stores:
        raise ValueError("Indica al menos una tienda en 'stores', por ejemplo CA_1")
    return Params(values["catalog"], values["schema"], raw_path, stores, values["start_date"])
