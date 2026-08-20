# Day 01 • Sales Analytics Command Center

A production-style sales analytics project built as Day 1 of a 100-day Data Science portfolio. It turns transactional sales data into decision-ready KPIs, trend analysis, product/customer performance insights, and an interactive Streamlit dashboard.

## What this demonstrates

- Reproducible data generation and ingestion
- Defensive data validation and cleaning
- KPI engineering: revenue, orders, AOV, units, discount rate and margin
- Time-series analysis with monthly trends and rolling metrics
- Product, category, region and customer-segment analysis
- Pareto-style revenue concentration analysis
- Executive dashboard design with filters and drill-downs
- Automated tests for core analytical logic
- CI-ready project structure

## Architecture

```text
sales-analytics/
├── app.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── analytics.py
├── scripts/
│   └── generate_data.py
├── tests/
│   └── test_analytics.py
├── data/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

No Jupyter notebooks are required. The analysis is implemented as reusable Python modules so the project can be tested, extended, and deployed.

## Dataset

The included generator creates a deterministic, realistic synthetic retail transaction dataset with customers, products, categories, regions, channels, discounts, costs, and dates. This avoids committing proprietary or questionable third-party data while keeping the project fully reproducible.

Generate the data with:

```bash
python scripts/generate_data.py
```

The generated CSV is intentionally excluded from source control. For a real deployment, replace the generator with a warehouse/API/CSV ingestion layer while keeping the analytical contract unchanged.

## Run locally

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/generate_data.py
streamlit run app.py
```

Run tests:

```bash
pytest -q
```

## Analytical questions

The dashboard is designed to answer questions such as:

1. How is revenue trending over time?
2. Which categories and products drive revenue and gross margin?
3. Which regions and channels are outperforming?
4. How concentrated is revenue across customers/products?
5. Are discounts translating into profitable growth?
6. Which segments deserve attention from a sales manager?

## Engineering choices

The project separates **data ingestion**, **business logic**, and **presentation**. Analytical functions are pure where practical, making them easy to test. The dashboard consumes the same functions used by tests, reducing the risk of dashboard-only logic drifting away from the analytical layer.

## Portfolio extension ideas

- Connect the pipeline to PostgreSQL/BigQuery
- Add cohort retention and customer lifetime value
- Add demand forecasting
- Add anomaly detection for revenue/margin shocks
- Add role-based dashboards
- Containerize with Docker and deploy to Streamlit Community Cloud

## License

MIT
