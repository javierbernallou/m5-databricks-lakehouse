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
  G --> H[Dashboard AI/BI<br/>día, rendimiento y stock]
```

## Resultados

Tienda `CA_1`, 3.049 productos, 28 días de test (25/04/2016 a 22/05/2016). Ejecución en Databricks Free Edition.

| Modelo | RMSE test | MAE test | WAPE test |
|---|---|---|---|
| Baseline (ventas de hace 7 días) | 2,7358 | 1,3630 | 86,8 % |
| **XGBoost, error cuadrático (elegido)** | **2,0189** | **1,0836** | **69,0 %** |
| XGBoost, Tweedie | 2,0179 | 1,0798 | 68,8 % |

El modelo elegido reduce el RMSE un 26 % frente al baseline. El WAPE se mide por producto y día; sumando toda la tienda, el error absoluto medio diario es del 5,0 %.

| Política de stock | Coste simulado ($) | Demanda cubierta |
|---|---|---|
| Ventas de hace 7 días | 64.310 | 56,0 % |
| Previsión + 20 % | 43.679 | 72,2 % |
| **Newsvendor** | **23.071** | **94,9 %** |

El coste es una simulación con costes supuestos y cada día por separado: el stock sobrante no pasa al día siguiente.

## Decisiones de diseño

- **Validación temporal.** 28 días para elegir modelo y otros 28 de test, que no intervienen en la elección.
- **Sin fuga de datos.** Las variables de ventas solo usan días anteriores, y un test lo comprueba.
- **Previsión a un día vista.** Usa `lag_1`, así que asume que se conocen las ventas del día anterior. No es una previsión directa a 28 días.
- **RMSE para elegir modelo.** El cálculo de stock parte de la demanda media. Con muchos días a cero, optimizar MAE favorece predecir 0.
- **Promoción controlada.** Una versión nueva solo recibe el alias `champion` si iguala o mejora a la actual en los mismos datos.
- **Stock con newsvendor.** Equilibra el coste de que sobre producto (2 % del precio) y el de que falte (30 %). Ambos porcentajes son supuestos.

## Dashboard

- **El día:** ventas frente a previsión en una fecha simulada, productos en rotura y previsión para el día siguiente.
- **Rendimiento:** predicho frente a real, baseline, sesgo, calibración, distribución del error y detalle por producto.
- **Stock y costes:** coste simulado, cobertura y roturas de cada política.

M5 termina el 22/05/2016, así que «hoy» es una fecha que se elige en un filtro, no ventas en directo.

## Estructura

```
databricks.yml       Job y dashboard definidos como código
m5/                  Lógica reutilizable y testeada
notebooks/           00_setup y las 6 tareas del Job
dashboards/          Dashboard AI/BI con 3 páginas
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
