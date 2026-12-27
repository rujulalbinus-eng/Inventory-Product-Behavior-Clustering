import pandas as pd
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/10_inventory_product_behavior.csv")

# Remove SKU column
X = df.drop(columns=["SKU"])

# Select numerical columns
X = X.select_dtypes(include=["number"])

# Handle missing values
X = X.fillna(X.median())

# Create scaler
scaler = StandardScaler()

# Scale data
scaled_data = scaler.fit_transform(X)

# Create KMeans model
kmeans_model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Train model
labels = kmeans_model.fit_predict(scaled_data)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(kmeans_model, "models/kmeans_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

# Save clustered dataset
df["Cluster"] = labels
df.to_csv("reports/clustered_products.csv", index=False)

print("KMeans model trained successfully!")
print("Scaler saved successfully!")
print("Clustered dataset saved!")