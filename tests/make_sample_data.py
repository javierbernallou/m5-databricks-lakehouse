"""Genera CSV SINTÉTICOS con el mismo esquema que M5. Solo sirven para probar el código."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample(out, n_items=40, n_days=300, stores=("CA_1", "TX_1"), last_sales_day=None):
    """Con last_sales_day, el calendario llega más lejos que las ventas, igual que en M5."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-08-01", periods=n_days)
    weeks = 11500 + np.arange(n_days) // 7
    cal = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": weeks,
                        "d": [f"d_{i + 1}" for i in range(n_days)],
                        "event_name_1": [("Fiesta" if i % 30 == 0 else None) for i in range(n_days)],
                        "event_type_1": None, "event_name_2": None, "event_type_2": None})
    for s in ("CA", "TX", "WI"):
        cal[f"snap_{s}"] = (dates.day <= 10).astype(int)
    cal.to_csv(out / "calendar.csv", index=False)

    sales, prices = [], []
    season = 1 + 0.5 * (dates.weekday.to_numpy() >= 5)
    for store in stores:
        for i in range(n_items):
            item, base = f"FOODS_1_{i + 1:03d}", rng.gamma(1.2, 1.5)
            launch = 70 if i % 10 == 0 else 0   # algunos productos salen a la venta más tarde
            y = rng.poisson(base * season) * (np.arange(n_days) >= launch)
            sales.append({"id": f"{item}_{store}_evaluation", "item_id": item, "dept_id": "FOODS_1",
                          "cat_id": "FOODS", "store_id": store, "state_id": store[:2],
                          **{f"d_{d + 1}": int(v) for d, v in enumerate(y[:last_sales_day])}})
            for w in np.unique(weeks[launch:]):
                prices.append((store, item, w, round(2 + i * 0.1, 2)))
    pd.DataFrame(sales).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(prices, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out / "sell_prices.csv", index=False)


if __name__ == "__main__":
    make_sample(sys.argv[1])
