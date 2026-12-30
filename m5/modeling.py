"""Separación temporal, métricas y política de inventario (pandas/numpy, sin Spark)."""
from statistics import NormalDist

import numpy as np
import pandas as pd

TARGET = "sales"
FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_std_7", "rolling_mean_28", "rolling_std_28",
    "sell_price", "month", "weekday", "is_weekend", "is_event", "snap",
]
HORIZON_DAYS = 28
HOLDING_COST_RATE = 0.02   # coste de que sobre una unidad, como fracción del precio
LOST_MARGIN_RATE = 0.30    # margen perdido por cada unidad que falta


def split_dates(max_date):
    """Devuelve (inicio_validación, inicio_test): 28 días para cada tramo."""
    max_date = pd.Timestamp(max_date)
    test_start = max_date - pd.Timedelta(days=HORIZON_DAYS - 1)
    return test_start - pd.Timedelta(days=HORIZON_DAYS), test_start


def temporal_split(df: pd.DataFrame):
    dates = pd.to_datetime(df["date"])
    valid_start, test_start = split_dates(dates.max())
    train = df[dates < valid_start]
    valid = df[(dates >= valid_start) & (dates < test_start)]
    test = df[dates >= test_start]
    for name, part in {"train": train, "valid": valid, "test": test}.items():
        if part.empty:
            raise ValueError(f"El tramo '{name}' está vacío: amplía el histórico")
    return train, valid, test


def regression_metrics(y_true, y_pred) -> dict:
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    err = p - y
    total = y.sum()
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(np.abs(err).sum() / total) if total else float("nan"),
        "bias": float(err.sum() / total) if total else float("nan"),
    }


def critical_ratio(holding=HOLDING_COST_RATE, margin=LOST_MARGIN_RATE) -> float:
    return margin / (margin + holding)


def newsvendor_stock(prediction, demand_std):
    """Stock objetivo = previsión + z * desviación; z sale del equilibrio entre costes."""
    z = NormalDist().inv_cdf(critical_ratio())
    stock = np.asarray(prediction, dtype=float) + z * np.nan_to_num(np.asarray(demand_std, dtype=float))
    return np.ceil(np.clip(stock, 0, None)).astype(int)


def policy_summary(name, stock, sales, price) -> dict:
    """Coste simulado de una política de stock frente a las ventas reales."""
    stock, sales, price = (np.asarray(a, dtype=float) for a in (stock, sales, price))
    over, under = np.clip(stock - sales, 0, None), np.clip(sales - stock, 0, None)
    return {
        "policy": name,
        "total_cost": float((price * (HOLDING_COST_RATE * over + LOST_MARGIN_RATE * under)).sum()),
        "units_over": int(over.sum()),
        "units_short": int(under.sum()),
        "fill_rate": float(1 - under.sum() / sales.sum()) if sales.sum() else 1.0,
    }
