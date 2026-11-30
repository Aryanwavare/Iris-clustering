import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, confusion_matrix

# 1. Load data
iris = load_iris()
X = iris.data
y_true = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# 2. Scale features (K-Means is distance-based, so scaling is good practice)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Elbow method to justify k
inertias = []
k_range = range(1, 11)
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(k_range, inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow Method")
plt.xticks(k_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("elbow_plot.png", dpi=150)
plt.show()

# 4. K-Means with k=3
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
y_pred = kmeans.fit_predict(X_scaled)

# 5. PCA to reduce 4 features to 2 components for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total variance retained:", pca.explained_variance_ratio_.sum().round(3))

# 6. Side-by-side scatter plots: predicted clusters vs true labels
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap="viridis", edgecolor="k", s=60)
axes[0].set_title("K-Means Clusters (k=3)")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")

scatter2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=y_true, cmap="viridis", edgecolor="k", s=60)
axes[1].set_title("True Species Labels")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")

handles, _ = scatter2.legend_elements()
axes[1].legend(handles, target_names, title="Species")

plt.tight_layout()
plt.savefig("clusters_vs_true.png", dpi=150)
plt.show()

# 7. Compare predicted clusters vs true labels
# K-Means cluster IDs are arbitrary (cluster 0 might be species 2), so we
# map each cluster to its most common true species before measuring accuracy.
ct = pd.crosstab(
    pd.Series(y_pred, name="Cluster"),
    pd.Series(y_true, name="True species")
)
ct.columns = target_names
print("\nCluster vs. true species:\n", ct)

mapping = {}
for cluster_id in np.unique(y_pred):
    mask = y_pred == cluster_id
    mapping[cluster_id] = np.bincount(y_true[mask]).argmax()
y_mapped = np.array([mapping[c] for c in y_pred])

accuracy = (y_mapped == y_true).mean()
ari = adjusted_rand_score(y_true, y_pred)
print(f"\nAccuracy after mapping clusters to species: {accuracy:.3f}")
print(f"Adjusted Rand Index: {ari:.3f}")

cm = confusion_matrix(y_true, y_mapped)
print("\nConfusion matrix (rows = true, columns = predicted):\n", cm)

# 8. Save the model and scaler with joblib
joblib.dump(kmeans, "iris_kmeans.joblib")
joblib.dump(scaler, "iris_scaler.joblib")
joblib.dump(pca, "iris_pca.joblib")

# Reload and verify
kmeans_loaded = joblib.load("iris_kmeans.joblib")
scaler_loaded = joblib.load("iris_scaler.joblib")
pca_loaded = joblib.load("iris_pca.joblib")

# Predict a new flower using the saved pipeline
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
new_scaled = scaler_loaded.transform(new_flower)
print("\nNew flower assigned to cluster:", kmeans_loaded.predict(new_scaled)[0])
