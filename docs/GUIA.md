# Puesta en marcha

Los nombres de los botones de Databricks pueden variar un poco según el idioma y la versión.

## 1. Subir el código a GitHub

1. En https://github.com/new crea el repositorio **público** `m5-databricks-lakehouse`, vacío (sin README ni .gitignore).
2. Descomprime el proyecto, abre una terminal dentro de la carpeta y ejecuta:

```bash
git init -b main
git add .
git commit -m "Pipeline M5 en Databricks: medallion, MLflow y Unity Catalog"
git remote add origin https://github.com/javierbernallou/m5-databricks-lakehouse.git
git push -u origin main
```

En la pestaña **Actions** se ejecutan los tests automáticamente.

## 2. Traerlo a Databricks

1. Entra en Databricks Free Edition: https://login.databricks.com
2. **Workspace > Create > Git folder** y pega la URL del repositorio.
3. Abre `notebooks/00_setup` y ejecútalo entero. Crea el esquema `m5_forecast` y el volumen `raw`. Es normal que diga FALTA en los tres ficheros.

## 3. Subir los datos

Necesitas tres ficheros:

- `calendar.csv`
- `sell_prices.csv`
- `sales_train_evaluation.csv`

Están en la carpeta `data/raw` de tu proyecto original. Si no los conservas, descárgalos de https://www.kaggle.com/competitions/m5-forecasting-accuracy/data (hay que iniciar sesión y aceptar las reglas).

En Databricks: **New > Add data > Upload files to a volume**, elige `workspace / m5_forecast / raw` y suéltalos. Vuelve a ejecutar la última celda de `00_setup`: deben salir los tres como OK.

## 4. Primera ejecución, a mano

Ejecuta en orden `01_bronze`, `02_silver`, `03_gold_features`, `04_train`, `05_inventory` y `06_dashboard`. Así ves qué hace cada paso y detectas errores con facilidad.

## 5. Crear y lanzar el Job y el dashboard

1. Abre `databricks.yml` en la carpeta Git y pulsa el icono de despliegues.
2. Elige el destino `dev` y pulsa **Deploy**.
3. En **Bundle resources**, pulsa el botón de ejecutar junto a `m5_pipeline`.

**Si el despliegue no está disponible:** en **Jobs & Pipelines** crea un Job con seis tareas de tipo Notebook, una por cada notebook del 01 al 06, y haz que cada una dependa de la anterior.

El mismo despliegue crea el dashboard **M5 Ventas y previsión**. Ábrelo en **Dashboards** cuando el Job haya terminado, porque lee las tablas que genera `06_dashboard`.

Si lo editas a mano en Databricks, exporta el JSON y sustituye `dashboards/m5_dashboard.lvdash.json` antes de volver a desplegar. Si no, el código y el dashboard dejarán de coincidir.

## 6. Pruebas para el portfolio

- Captura del grafo del Job con las seis tareas en verde.
- Captura de la comparación de ejecuciones en MLflow.
- Captura del modelo en Unity Catalog con el alias `champion`.
- Rellena la tabla de resultados del README con tus cifras.
- Captura de las tres páginas del dashboard.

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| `No encuentro la carpeta m5` | Abre el notebook desde la carpeta Git, no una copia suelta |
| `PATH_NOT_FOUND` en `01_bronze` | Falta algún CSV en el volumen o tiene otro nombre |
| El catálogo `workspace` no existe | Mira el nombre en **Catalog** y cámbialo en el parámetro `catalog` |
| El despliegue no encuentra el warehouse | Mira su nombre en **SQL Warehouses** y cámbialo en `databricks.yml` |
| El cómputo se detiene | Has agotado la cuota diaria. Sigue mañana o usa un `start_date` más reciente |

## Preguntas de entrevista que deberías saber responder

1. ¿Por qué bronze guarda todo como texto?
2. ¿Qué es una fuga de datos y cómo la evitan las ventanas `rowsBetween(-7, -1)`?
3. ¿Por qué hay validación y test por separado?
4. ¿Por qué se elige por RMSE y no por MAE?
5. ¿Qué pasa si un modelo nuevo es peor que el `champion`?
6. ¿Qué limitación tiene usar `lag_1` si el pedido tarda una semana en llegar?
