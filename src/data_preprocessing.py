import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):

    # Remove duplicate records
    df = df.drop_duplicates()

    # Separate product ID
    sku = df["SKU"]

    # Select numerical features
    features = df.drop(columns=["SKU"])

    # Handle missing values
    features = features.fillna(
        features.median()
    )

    # Scale features
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(features)

    return sku, scaled_data, scaler