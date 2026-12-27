import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Inventory Analytics",
    layout="wide"
)

st.title("Inventory Product Behavior Clustering")

df = pd.read_csv(
    "reports/clustered_products.csv"
)

st.subheader("Inventory Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Products", len(df))

col2.metric(
    "Total Clusters",
    df["Cluster"].nunique()
)

col3.metric(
    "Average Demand",
    round(df["average_monthly_demand"].mean(), 2)
)

st.subheader("Product Data")

search = st.text_input("Search SKU")

if search:
    result = df[
        df["SKU"].astype(str).str.contains(
            search, case=False, na=False
        )
    ]

    st.dataframe(result)
else:
    st.dataframe(df)

st.download_button(
    "Download Clustered Dataset",
    df.to_csv(index=False),
    "clustered_products.csv",
    "text/csv"
)