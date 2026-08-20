import pandas as pd
from src.analytics import dimension_summary, enrich_sales, kpis, monthly_trend


def sample_df():
    return enrich_sales(pd.DataFrame({
        "order_id": ["1", "2", "3"], "order_date": pd.to_datetime(["2025-01-01", "2025-01-15", "2025-02-01"]),
        "customer_id": ["A", "B", "A"], "segment": ["SMB", "Consumer", "SMB"], "region": ["West", "East", "West"],
        "channel": ["Online", "Retail", "Online"], "product": ["A", "B", "A"], "category": ["X", "Y", "X"],
        "units": [2, 1, 3], "unit_price": [100, 200, 100], "discount": [.1, .0, .2], "unit_cost": [50, 100, 50],
    }))


def test_enrichment_math():
    df = sample_df()
    assert df.loc[0, "revenue"] == 180
    assert df.loc[0, "gross_profit"] == 80


def test_kpis():
    metrics = kpis(sample_df())
    assert metrics["orders"] == 3
    assert metrics["units"] == 6
    assert round(metrics["aov"], 2) == 166.67


def test_monthly_trend():
    trend = monthly_trend(sample_df())
    assert len(trend) == 2
    assert trend.iloc[0]["orders"] == 2


def test_dimension_summary():
    result = dimension_summary(sample_df(), "category")
    assert result.iloc[0]["category"] == "X"
    assert result["revenue_share"].sum() == 1
