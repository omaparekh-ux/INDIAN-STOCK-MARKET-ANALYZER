import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("data/sales.csv")


def build_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products = {
        "Electronics": [("Wireless Headphones", 79, 43), ("Mechanical Keyboard", 119, 66), ("4K Monitor", 349, 225)],
        "Home": [("Air Purifier", 229, 142), ("Robot Vacuum", 399, 250), ("Coffee Maker", 149, 83)],
        "Office": [("Ergonomic Chair", 279, 166), ("Desk Lamp", 49, 22), ("Standing Desk", 499, 310)],
        "Accessories": [("USB-C Hub", 59, 25), ("Laptop Sleeve", 39, 14), ("Webcam", 89, 47)],
    }
    regions = ["North", "South", "East", "West", "Central"]
    channels = ["Online", "Retail", "Partner"]
    segments = ["Consumer", "SMB", "Enterprise"]
    product_rows = [(cat, *p) for cat, items in products.items() for p in items]
    weights = np.array([.10, .08, .06, .09, .07, .07, .08, .10, .05, .10, .08, .12])
    weights /= weights.sum()

    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    cat, product, price, cost = zip(*[product_rows[i] for i in rng.choice(len(product_rows), n, p=weights)])
    segment = rng.choice(segments, n, p=[.60, .28, .12])
    channel = rng.choice(channels, n, p=[.55, .30, .15])
    region = rng.choice(regions, n, p=[.22, .18, .16, .27, .17])
    date = pd.Series(rng.choice(dates, n), name="order_date")
    seasonality = 1 + 0.18 * np.sin(2 * np.pi * date.dt.dayofyear.to_numpy() / 365.25)
    segment_multiplier = pd.Series(segment).map({"Consumer": 1.0, "SMB": 1.25, "Enterprise": 1.55}).to_numpy()
    units = np.maximum(1, rng.poisson(2.0 * seasonality * segment_multiplier))
    discount = np.clip(rng.normal(.08, .045, n), 0, .25)

    df = pd.DataFrame({
        "order_id": [f"ORD-{i:06d}" for i in range(1, n + 1)],
        "order_date": date,
        "customer_id": [f"CUS-{x:04d}" for x in rng.integers(1, 1201, n)],
        "segment": segment,
        "region": region,
        "channel": channel,
        "product": product,
        "category": cat,
        "units": units,
        "unit_price": np.round(np.array(price) * rng.normal(1, .025, n), 2),
        "discount": np.round(discount, 4),
        "unit_cost": np.round(np.array(cost), 2),
    })
    return df.sort_values("order_date").reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build_dataset().to_csv(OUT, index=False)
    print(f"Generated {len(build_dataset())} transactions at {OUT}")
