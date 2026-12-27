
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score

# Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv(
    "dataset/10_inventory_product_behavior.csv"
)

print("Dataset loaded:", df.shape)

# Exclude SKU identifier
sku_columns = [
    col for col in df.columns
    if col.lower() == "sku"
]

features = df.drop(columns=sku_columns)

# Select numerical features
X = features.select_dtypes(include=np.number).copy()

# Remove columns containing only missing values
X = X.dropna(axis=1, how="all")

if X.shape[1] == 0:
    raise ValueError("No usable numerical features found.")

# Handle missing values
X = X.fillna(X.median())

# Scale features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(X)

# Train K-Means
kmeans_model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans_model.fit_predict(scaled_data)

# Train Agglomerative
agg_model = AgglomerativeClustering(
    n_clusters=4
)

agg_labels = agg_model.fit_predict(scaled_data)

# Train DBSCAN
dbscan_model = DBSCAN(
    eps=0.8,
    min_samples=5
)

dbscan_labels = dbscan_model.fit_predict(scaled_data)


# Calculate Silhouette Score safely
def get_score(data, labels):

    labels = np.asarray(labels)
    valid = labels != -1

    data_valid = data[valid]
    labels_valid = labels[valid]

    unique = np.unique(labels_valid)

    if len(unique) < 2 or len(unique) >= len(labels_valid):
        return None

    return round(
        silhouette_score(data_valid, labels_valid), 4
    )


# Model comparison
results = []

models = {
    "K-Means": kmeans_labels,
    "Agglomerative": agg_labels,
    "DBSCAN": dbscan_labels
}

for name, labels in models.items():

    valid_labels = set(labels) - {-1}

    results.append({
        "Algorithm": name,
        "Clusters": len(valid_labels),
        "Noise Points": int(np.sum(labels == -1)),
        "Silhouette Score": get_score(
            scaled_data, labels
        )
    })

comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)


# Create clustered product report
report = df.copy()

report["Cluster"] = kmeans_labels
report["Agglomerative_Cluster"] = agg_labels
report["DBSCAN_Cluster"] = dbscan_labels

report.to_csv(
    "reports/cluster_report.csv",
    index=False
)


# Create cluster summary
summary = df.select_dtypes(
    include=np.number
).copy()

summary["Cluster"] = kmeans_labels

cluster_summary = summary.groupby(
    "Cluster"
).mean()

cluster_summary.to_csv(
    "reports/cluster_summary.csv"
)


# Save model and scaler
joblib.dump(
    kmeans_model,
    "models/kmeans_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# Save feature metadata
metadata = {
    "features": list(X.columns),
    "algorithm": "KMeans",
    "n_clusters": 4
}

joblib.dump(
    metadata,
    "models/cluster_metadata.pkl"
)

print("\nTraining completed successfully!")

print("\nModel Comparison:")
print(comparison)

print("\nAll reports and models saved!")
