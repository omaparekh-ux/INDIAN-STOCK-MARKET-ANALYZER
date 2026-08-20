import pandas as pd


def enrich_sales(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gross_sales"] = out["units"] * out["unit_price"]
    out["discount_amount"] = out["gross_sales"] * out["discount"]
    out["revenue"] = out["gross_sales"] - out["discount_amount"]
    out["cost"] = out["units"] * out["unit_cost"]
    out["gross_profit"] = out["revenue"] - out["cost"]
    out["margin_pct"] = out["gross_profit"] / out["revenue"].where(out["revenue"] != 0)
    out["month"] = out["order_date"].dt.to_period("M").dt.to_timestamp()
    return out


def kpis(df: pd.DataFrame) -> dict[str, float]:
    revenue = float(df["revenue"].sum())
    profit = float(df["gross_profit"].sum())
    return {
        "revenue": revenue,
        "orders": int(df["order_id"].nunique()),
        "units": int(df["units"].sum()),
        "aov": revenue / df["order_id"].nunique(),
        "gross_profit": profit,
        "margin_pct": profit / revenue if revenue else 0.0,
        "discount_rate": float(df["discount_amount"].sum() / df["gross_sales"].sum()),
    }


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    result = (
        df.groupby("month", as_index=False)
        .agg(revenue=("revenue", "sum"), gross_profit=("gross_profit", "sum"), orders=("order_id", "nunique"), units=("units", "sum"))
        .sort_values("month")
    )
    result["margin_pct"] = result["gross_profit"] / result["revenue"]
    result["revenue_3m_avg"] = result["revenue"].rolling(3, min_periods=1).mean()
    return result


def dimension_summary(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    if dimension not in {"category", "product", "region", "channel", "segment"}:
        raise ValueError(f"Unsupported dimension: {dimension}")
    result = (
        df.groupby(dimension, as_index=False)
        .agg(revenue=("revenue", "sum"), gross_profit=("gross_profit", "sum"), orders=("order_id", "nunique"), units=("units", "sum"), avg_discount=("discount", "mean"))
        .sort_values("revenue", ascending=False)
    )
    result["margin_pct"] = result["gross_profit"] / result["revenue"]
    result["revenue_share"] = result["revenue"] / result["revenue"].sum()
    return result


def top_concentration(summary: pd.DataFrame, share: float = 0.8) -> pd.DataFrame:
    """Return the smallest top group whose cumulative revenue reaches `share`."""
    if not 0 < share <= 1:
        raise ValueError("share must be in (0, 1].")
    out = summary.sort_values("revenue", ascending=False).copy()
    out["cumulative_revenue_share"] = out["revenue"].cumsum() / out["revenue"].sum()
    return out[out["cumulative_revenue_share"] <= share].copy() if (out["cumulative_revenue_share"] <= share).any() else out.head(1)
