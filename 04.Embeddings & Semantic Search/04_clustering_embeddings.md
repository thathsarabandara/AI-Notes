# Clustering with Embeddings

## Table of Contents
1. [Introduction to Clustering](#introduction-to-clustering)
2. [Why Cluster Embeddings?](#why-cluster-embeddings)
3. [Key Algorithms](#key-algorithms)
4. [Dimensionality Reduction for Visualization](#dimensionality-reduction-for-visualization)
5. [Evaluation Metrics](#evaluation-metrics)
6. [Practical Implementation](#practical-implementation)
7. [Advanced: Topic Modeling with BERTopic](#advanced-topic-modeling-with-bertopic)

---

## Introduction to Clustering

**Clustering** is an unsupervised learning task that groups similar data points together. When applied to embeddings, it reveals the hidden "thematic structure" of your data.

---

## Why Cluster Embeddings?

- **Discovery:** Finding common themes in customer feedback.
- **Deduplication:** Identifying near-duplicate documents.
- **Exploration:** Visualizing large datasets to see where gaps exist.
- **Auto-labeling:** Grouping unlabeled data to speed up manual annotation.

---

## Key Algorithms

### 1. K-Means
The most common clustering algorithm. It tries to partition data into $K$ clusters where each point belongs to the cluster with the nearest mean (centroid).
- **Pros:** Fast, simple, scales well.
- **Cons:** You must specify $K$ (number of clusters) in advance. Works best for spherical clusters.

### 2. DBSCAN (Density-Based Spatial Clustering)
Groups points that are packed closely together.
- **Pros:** Doesn't need $K$. Can find clusters of any shape. Identifies outliers (noise).
- **Cons:** Struggles with varying densities.

### 3. HDBSCAN
A hierarchical version of DBSCAN.
- **Pros:** The "gold standard" for embedding clustering. Handles varying densities much better than DBSCAN.

---

## Dimensionality Reduction for Visualization

Embeddings are high-dimensional (e.g., 384D or 1536D). To visualize them on a 2D or 3D plot, we must reduce their dimensions while preserving their relationships.

### 1. PCA (Principal Component Analysis)
- **Method:** Linear reduction.
- **Use Case:** Very fast, captures global structure, but often loses fine-grained local detail.

### 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)
- **Method:** Non-linear.
- **Use Case:** Excellent for creating "beautiful" clusters where similar points are very close. High computational cost.

### 3. UMAP (Uniform Manifold Approximation and Projection)
- **Method:** Modern, non-linear.
- **Use Case:** **Highly recommended.** Faster than t-SNE and better at preserving both local and global structure.

---

## Evaluation Metrics

How do you know if your clusters are "good"?

1. **Inertia (for K-Means):** Sum of squared distances to centroids. Lower is better, but it always decreases as K increases.
2. **Silhouette Score:** Measures how similar a point is to its own cluster compared to other clusters. Range: -1 to 1 (1 is best).
3. **Elbow Method:** Plotting inertia vs. K to find the "bend" where adding more clusters gives diminishing returns.

---

## Practical Implementation

### Step-by-Step Clustering Pipeline

```python
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import umap

# 1. Generate Embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
data = [
    "Apple is a fruit", "Banana is yellow", "I love eating oranges",
    "Python is for coding", "Java is a programming language", "C++ is fast",
    "The sky is blue", "Rain is wet", "Clouds are white"
]
embeddings = model.encode(data)

# 2. Clustering (K-Means)
num_clusters = 3
clustering_model = KMeans(n_components=num_clusters)
clustering_model.fit(embeddings)
cluster_assignment = clustering_model.labels_

# 3. Dimensionality Reduction (UMAP)
reducer = umap.UMAP(n_neighbors=5, min_dist=0.3, n_components=2)
umap_embeddings = reducer.fit_transform(embeddings)

# 4. Visualization
plt.figure(figsize=(10, 7))
plt.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], c=cluster_assignment, cmap='Spectral')
for i, txt in enumerate(data):
    plt.annotate(txt, (umap_embeddings[i, 0], umap_embeddings[i, 1]))
plt.title("Semantic Clustering of Sentences")
plt.show()
```

---

## Advanced: Topic Modeling with BERTopic

**BERTopic** is the current state-of-the-art for finding topics in text using embeddings.

**The BERTopic Workflow:**
1. **Embeddings:** Generate sentence embeddings (Sentence-BERT).
2. **Dimensionality Reduction:** Reduce to ~5 dimensions (UMAP).
3. **Clustering:** Group vectors (HDBSCAN).
4. **c-TF-IDF:** Calculate which words are most important to each cluster.

---

## Summary Table

| Goal | Recommended Algorithm |
| :--- | :--- |
| **Fast grouping** | K-Means |
| **Finding outliers** | DBSCAN / HDBSCAN |
| **Large-scale topics** | BERTopic |
| **Visualization** | UMAP |
| **Determining K** | Elbow Method / Silhouette Score |

---

## Resources
- [Scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html)
- [UMAP Documentation](https://umap-learn.readthedocs.io/)
- [BERTopic Documentation](https://maartengr.github.io/BERTopic/index.html)
