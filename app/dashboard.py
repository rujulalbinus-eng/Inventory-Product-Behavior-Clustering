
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
# PRODUCT SEARCH
st.header("Product Search")

# Find the SKU column automatically
sku_col = next(
    (col for col in df.columns
     if col.lower().strip() in ["sku", "sku_id", "product_id"]),
    None
)

if sku_col is None:
    st.error("SKU column not found in dataset.")
    st.write("Available columns:", df.columns.tolist())

else:
    search_sku = st.text_input(
        "Enter SKU",
        placeholder="Example: SKU001"
    )

    if search_sku.strip():

        result = df[
            df[sku_col].astype(str).str.strip().str.contains(
                search_sku.strip(),
                case=False,
                na=False
            )
        ]

        if not result.empty:
            st.success(f"{len(result)} product(s) found!")
            st.dataframe(result, use_container_width=True)

        else:
            st.warning("No matching SKU found.")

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
