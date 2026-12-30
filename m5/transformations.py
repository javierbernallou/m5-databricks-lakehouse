"""Transformaciones PySpark puras: reciben y devuelven DataFrames, sin leer ni escribir tablas."""
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
SERIES = ["store_id", "item_id"]


def _clean_calendar(calendar: DataFrame) -> DataFrame:
    return calendar.select(
        "d",
        F.to_date("date").alias("date"),
        F.col("wm_yr_wk").cast("int").alias("wm_yr_wk"),
        # Un día sin evento es información válida, no un dato que falte.
        F.coalesce("event_name_1", F.lit("none")).alias("event_name"),
        F.col("event_name_1").isNotNull().cast("int").alias("is_event"),
        *[F.col(f"snap_{s}").cast("int").alias(f"snap_{s}") for s in ("CA", "TX", "WI")],
    )


def _clean_prices(prices: DataFrame) -> DataFrame:
    return prices.select(
        "store_id", "item_id",
        F.col("wm_yr_wk").cast("int").alias("wm_yr_wk"),
        F.col("sell_price").cast("double").alias("sell_price"),
    )


def _snap_of_state():
    return (F.when(F.col("state_id") == "CA", F.col("snap_CA"))
            .when(F.col("state_id") == "TX", F.col("snap_TX"))
            .otherwise(F.col("snap_WI")))


def build_silver_sales(sales: DataFrame, calendar: DataFrame, prices: DataFrame,
                       stores, start_date: str) -> DataFrame:
    """Pasa las ventas de formato ancho (d_1, d_2...) a largo y añade calendario y precio."""
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long_sales = (
        sales.where(F.col("store_id").isin(list(stores)))
        .select(*ID_COLS, *[F.col(c).cast("int").alias(c) for c in day_cols])
        .unpivot(ID_COLS, day_cols, "d", "sales")
    )
    cal = _clean_calendar(calendar).where(F.col("date") >= F.lit(start_date).cast("date"))
    price = _clean_prices(prices)
    return (
        long_sales.join(F.broadcast(cal), "d")
        .join(price, ["store_id", "item_id", "wm_yr_wk"], "left")
        .withColumn("snap", _snap_of_state())
        # Sin precio, el producto todavía no estaba a la venta en esa tienda.
        .withColumn("is_on_sale", F.col("sell_price").isNotNull())
        .select("date", *ID_COLS, "sales", "sell_price", "is_on_sale",
                "event_name", "is_event", "snap")
    )


def quality_report(silver: DataFrame) -> dict:
    """Métricas de calidad. Todas deben ser 0, salvo 'rows'."""
    row = silver.agg(
        F.count("*").alias("rows"),
        F.sum(F.col("sales").isNull().cast("int")).alias("null_sales"),
        F.sum((F.col("sales") < 0).cast("int")).alias("negative_sales"),
        F.sum((F.col("sell_price") <= 0).cast("int")).alias("invalid_prices"),
    ).first().asDict()
    row["duplicate_keys"] = (
        silver.groupBy("date", *SERIES).count().where("count > 1").count()
    )
    return {k: int(v or 0) for k, v in row.items()}


def check_quality(report: dict) -> None:
    if report["rows"] == 0:
        raise ValueError("Silver está vacía: revisa 'stores' y 'start_date'")
    failed = {k: v for k, v in report.items() if k != "rows" and v > 0}
    if failed:
        raise ValueError(f"Fallan los controles de calidad: {failed}")


def build_features(silver: DataFrame) -> DataFrame:
    """Lags y ventanas móviles. Cada fila usa solo ventas de días ANTERIORES (sin fuga de datos)."""
    w = Window.partitionBy(*SERIES).orderBy("date")
    past7, past28 = w.rowsBetween(-7, -1), w.rowsBetween(-28, -1)
    df = silver
    for lag in (1, 7, 14, 28):
        df = df.withColumn(f"lag_{lag}", F.lag("sales", lag).over(w).cast("float"))
    return (
        df.withColumn("rolling_mean_7", F.avg("sales").over(past7).cast("float"))
        .withColumn("rolling_std_7", F.stddev("sales").over(past7).cast("float"))
        .withColumn("rolling_mean_28", F.avg("sales").over(past28).cast("float"))
        .withColumn("rolling_std_28", F.stddev("sales").over(past28).cast("float"))
        .withColumn("month", F.month("date").cast("float"))
        .withColumn("weekday", F.weekday("date").cast("float"))  # 0 = lunes
        .withColumn("is_weekend", (F.weekday("date") >= 5).cast("float"))
        .withColumn("is_event", F.col("is_event").cast("float"))
        .withColumn("snap", F.col("snap").cast("float"))
        .withColumn("sell_price", F.col("sell_price").cast("float"))
        # Se filtra DESPUÉS de calcular ventanas para no romper la continuidad de fechas.
        # Solo se exige lo imprescindible: nunca un dropna() sobre todas las columnas.
        .where(F.col("is_on_sale") & F.col("lag_28").isNotNull())
        .drop("is_on_sale")
    )


def build_next_day_features(silver: DataFrame, calendar: DataFrame, prices: DataFrame) -> DataFrame:
    """Variables para el día siguiente a la última venta, del que todavía no hay ventas."""
    last = silver.agg(F.max("date")).first()[0]
    tomorrow = (_clean_calendar(calendar)
                .where(F.col("date") == F.date_add(F.lit(last), 1)).drop("d"))
    if tomorrow.count() != 1:
        raise ValueError(f"El calendario no tiene el día siguiente a {last}")
    recent = silver.where(F.col("date") > F.date_sub(F.lit(last), 28))
    future = (
        silver.where((F.col("date") == F.lit(last)) & F.col("is_on_sale"))
        .select(*ID_COLS, F.col("sell_price").alias("last_price"))
        .crossJoin(tomorrow)
        .join(_clean_prices(prices), ["store_id", "item_id", "wm_yr_wk"], "left")
        # Si aún no hay precio para esa semana, se mantiene el último conocido.
        .withColumn("sell_price", F.coalesce("sell_price", "last_price"))
        .withColumn("snap", _snap_of_state())
        .withColumn("sales", F.lit(None).cast("int"))
        .withColumn("is_on_sale", F.lit(True))
        .select(*silver.columns)
    )
    return build_features(recent.unionByName(future)).where(F.col("date") > F.lit(last))


# Estados de venta, de más a menos urgente.
HIGH_SALES_RATIO = 1.5   # vende un 50 % más de lo previsto...
HIGH_SALES_UNITS = 2     # ...y al menos 2 unidades: evita avisar por vender 1 en vez de 0,5


def add_status(df: DataFrame) -> DataFrame:
    """Un único estado por fila: se aplica la primera regla que se cumple."""
    sales, pred = F.col("sales"), F.col("predicted_sales")
    return df.withColumn(
        "status",
        F.when(sales > F.col("recommended_stock"), "Rotura")
        .when(sales == 0, "Sin ventas")
        .when((sales > HIGH_SALES_RATIO * pred) & (sales - pred >= HIGH_SALES_UNITS), "Venta alta")
        .otherwise("Normal"),
    )
