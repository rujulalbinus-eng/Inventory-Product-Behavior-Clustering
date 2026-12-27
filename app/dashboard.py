
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Inventory Analytics",
    page_icon="📦",
    layout="wide"
)

st.title("Inventory Product Behavior Clustering")

# Load reports
df = pd.read_csv("reports/cluster_report.csv")

comparison = pd.read_csv(
    "reports/model_comparison.csv"
)

summary = pd.read_csv(
    "reports/cluster_summary.csv"
)

# Overview
st.header("Inventory Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Products", len(df))

c2.metric(
    "Total Clusters",
    df["Cluster"].nunique()
)

c3.metric(
    "Average Demand",
    round(
        df["average_monthly_demand"].mean(), 2
    )
)

# Product search
st.header("Product Search")

search = st.text_input("Enter SKU")

if search:
    sku_col = next(
        (c for c in df.columns if c.lower() == "sku"),
        None
    )

    if sku_col:
        result = df[
            df[sku_col].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

        st.dataframe(result)

        if result.empty:
            st.warning("Product not found.")

# Cluster visualization
st.header("Cluster Visualization")

fig = px.scatter(
    df,
    x="average_monthly_demand",
    y="sales_frequency_month"
)

st.plotly_chart(fig, use_container_width=True)

# Model comparison
st.header("Model Comparison")

st.dataframe(comparison)

# Cluster summary
st.header("Cluster Summary")

st.dataframe(summary)

# Download report
st.header("Download Reports")

st.download_button(
    "Download Cluster Report",
    df.to_csv(index=False),
    "cluster_report.csv",
    "text/csv"
)

st.download_button(
    "Download Model Comparison",
    comparison.to_csv(index=False),
    "model_comparison.csv",
    "text/csv"
)

st.success("Inventory analytics dashboard loaded!")
