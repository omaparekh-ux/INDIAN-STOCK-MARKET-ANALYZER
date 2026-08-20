import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import dimension_summary, kpis, monthly_trend, enrich_sales
from src.data import load_sales

st.set_page_config(page_title="Sales Analytics Command Center", page_icon="📊", layout="wide")

@st.cache_data
def get_data():
    return enrich_sales(load_sales())

try:
    df = get_data()
except FileNotFoundError:
    st.error("Dataset not found. Run `python scripts/generate_data.py` first.")
    st.stop()

st.title("Sales Analytics Command Center")
st.caption("Day 01 • Decision-ready sales intelligence built with Python + Streamlit")

with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(df.region.unique()), default=sorted(df.region.unique()))
    channels = st.multiselect("Channel", sorted(df.channel.unique()), default=sorted(df.channel.unique()))
    segments = st.multiselect("Customer segment", sorted(df.segment.unique()), default=sorted(df.segment.unique()))
    min_date, max_date = df.order_date.min().date(), df.order_date.max().date()
    date_range = st.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)

start, end = date_range if len(date_range) == 2 else (min_date, max_date)
filtered = df[
    df.region.isin(regions) & df.channel.isin(channels) & df.segment.isin(segments)
    & df.order_date.dt.date.between(start, end)
]

if filtered.empty:
    st.warning("No transactions match the selected filters.")
    st.stop()

m = kpis(filtered)
cols = st.columns(6)
for col, (label, value) in zip(cols, [
    ("Revenue", f"${m['revenue']:,.0f}"), ("Orders", f"{m['orders']:,}"),
    ("Units", f"{m['units']:,}"), ("AOV", f"${m['aov']:,.0f}"),
    ("Gross Profit", f"${m['gross_profit']:,.0f}"), ("Margin", f"{m['margin_pct']:.1%}"),
]):
    col.metric(label, value)

trend = monthly_trend(filtered)
left, right = st.columns(2)
with left:
    st.subheader("Revenue trajectory")
    st.plotly_chart(px.line(trend, x="month", y=["revenue", "revenue_3m_avg"], markers=True, labels={"value":"USD", "variable":"Series"}), use_container_width=True)
with right:
    st.subheader("Profitability")
    st.plotly_chart(px.line(trend, x="month", y="margin_pct", markers=True, labels={"margin_pct":"Margin"}), use_container_width=True)

st.subheader("Where the money comes from")
left, right = st.columns(2)
with left:
    cat = dimension_summary(filtered, "category")
    st.plotly_chart(px.bar(cat, x="category", y="revenue", color="margin_pct", text_auto=".2s", labels={"revenue":"Revenue"}), use_container_width=True)
with right:
    region = dimension_summary(filtered, "region")
    st.plotly_chart(px.bar(region, x="region", y="revenue", color="margin_pct", text_auto=".2s"), use_container_width=True)

st.subheader("Product performance")
product = dimension_summary(filtered, "product")
product["margin_pct"] = product["margin_pct"].map(lambda x: f"{x:.1%}")
st.dataframe(product, use_container_width=True, hide_index=True)

st.subheader("Executive takeaways")
top_product = dimension_summary(filtered, "product").iloc[0]
top_region = dimension_summary(filtered, "region").iloc[0]
lowest_margin = dimension_summary(filtered, "category").sort_values("margin_pct").iloc[0]

c1, c2, c3 = st.columns(3)
c1.info(f"**Top product:** {top_product['product']} generated ${top_product['revenue']:,.0f} in revenue.")
c2.info(f"**Leading region:** {top_region['region']} contributed {top_region['revenue_share']:.1%} of filtered revenue.")
c3.warning(f"**Margin watch:** {lowest_margin['category']} has the lowest category margin at {lowest_margin['margin_pct']:.1%}.")

st.caption("Synthetic dataset • Reproducible seed • No customer PII")
