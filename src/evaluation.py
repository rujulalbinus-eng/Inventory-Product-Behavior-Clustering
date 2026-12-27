import pandas as pd
from sklearn.metrics import silhouette_score

def evaluate_clustering(data, labels):

    labels = pd.Series(labels)

    # Ignore DBSCAN noise points
    valid = labels != -1

    X = data[valid]
    y = labels[valid]

    unique_clusters = y.nunique()

    if unique_clusters < 2 or len(y) <= unique_clusters:
        return None

    score = silhouette_score(X, y)

    return score