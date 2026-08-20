from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/sales.csv")

REQUIRED_COLUMNS = {
    "order_id", "order_date", "customer_id", "segment", "region", "channel",
    "product", "category", "units", "unit_price", "discount", "unit_cost"
}


def load_sales(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate sales transactions."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sales dataset not found: {path}. Run scripts/generate_data.py first.")

    df = pd.read_csv(path, parse_dates=["order_date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    numeric = ["units", "unit_price", "discount", "unit_cost"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="raise")
    if (df["units"] <= 0).any() or (df["unit_price"] <= 0).any() or (df["unit_cost"] <= 0).any():
        raise ValueError("Units, unit price and unit cost must be positive.")
    if not df["discount"].between(0, 1).all():
        raise ValueError("Discount must be between 0 and 1.")
    if df["order_id"].duplicated().any():
        raise ValueError("order_id must be unique at transaction level.")
    return df.sort_values("order_date").reset_index(drop=True)
