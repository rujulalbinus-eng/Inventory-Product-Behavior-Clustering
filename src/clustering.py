from sklearn.cluster import KMeans

def apply_kmeans(data, k=4):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(data)

    return model, labels