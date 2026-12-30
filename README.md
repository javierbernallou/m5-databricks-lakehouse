# M5 Inventory Forecast en Databricks

Pipeline de previsión de demanda y recomendación de stock con el dataset M5 (ventas diarias de Walmart), construido sobre **Databricks Free Edition**: arquitectura medallion en Delta, variables con PySpark, experimentos en MLflow, modelo en Unity Catalog y orquestación con un Job.

Es la evolución de [inventory_forecast_mlops](https://github.com/javierbernallou/inventory_forecast_mlops), la versión local en pandas.

```mermaid
flowchart LR
  A[CSV de M5<br/>Volumen UC] --> B[Bronze<br/>copia fiel]
  B --> C[Silver<br/>formato largo + calidad]
  C --> D[Gold<br/>lags y ventanas]
  D --> E[XGBoost + MLflow]
  E --> F[Unity Catalog<br/>alias champion]
  F --> G[Stock recomendado<br/>newsvendor]
```

## Resultados

> Pendiente: completar con la salida de `04_train` y `05_inventory`.

| Modelo | RMSE test | MAE test | WAPE test |
|---|---|---|---|
| Baseline (ventas de hace 7 días) | – | – | – |
| Modelo elegido | – | – | – |

## Decisiones de diseño

- **Validación temporal.** 28 días para elegir modelo y otros 28 de test, que no intervienen en la elección.
- **Sin fuga de datos.** Las variables de ventas solo usan días anteriores, y un test lo comprueba.
- **Previsión a un día vista.** Usa `lag_1`, así que asume que se conocen las ventas del día anterior. No es una previsión directa a 28 días.
- **RMSE para elegir modelo.** El cálculo de stock parte de la demanda media. Con muchos días a cero, optimizar MAE favorece predecir 0.
- **Promoción controlada.** Una versión nueva solo recibe el alias `champion` si iguala o mejora a la actual en los mismos datos.
- **Stock con newsvendor.** Equilibra el coste de que sobre producto (2 % del precio) y el de que falte (30 %). Ambos porcentajes son supuestos.

## Estructura

```
databricks.yml       Job definido como código
m5/                  Lógica reutilizable y testeada
notebooks/           00_setup y las 5 tareas del Job
sql/dashboard.sql    Consultas para un dashboard
tests/               Tests unitarios y ejecución completa con datos sintéticos
docs/GUIA.md         Puesta en marcha paso a paso
```

## Datos

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (Kaggle). No se incluyen en el repositorio. Por defecto se procesa la tienda `CA_1` desde 2015 para respetar la cuota gratuita; se cambia con los parámetros `stores` y `start_date`.

## Tests

```bash
pip install -r requirements-dev.txt   # requiere Java 17 o superior
pytest
```

Se ejecutan en Spark local con datos sintéticos y Parquet, sin conexión a Databricks.
