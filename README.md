Iris Clustering with K-Means and PCA

This project applies unsupervised clustering to the Iris dataset. It uses K-Means with k = 3, PCA for 2D visualization, the elbow method to justify k, and joblib to save and reload the models.

How to Run:

Run these commands in the project folder:

pip install -r requirements.txt
python iris_clustering.py

The script prints the results, shows the plots, and saves the figures and model files to the project folder.

Results:

Variance retained by 2 PCA components: 95.8%
Accuracy after mapping clusters to species: 0.833
Adjusted Rand Index: 0.620

Setosa forms its own cluster with all 50 flowers. Versicolor and virginica overlap, so K-Means mixes about 25 of their flowers. The elbow plot bends at k = 3, which supports the choice of three clusters.

Plots:

elbow_plot.png shows inertia against k.
clusters_vs_true.png compares the K-Means clusters with the true species.

Requirements

Python 3.12, plus numpy, pandas, matplotlib, scikit-learn, and joblib.
