# Mini Project: Semantic Movie Discovery Engine

**Estimated Time:** 1 - 1.5 Hours
**Goal:** Build a semantic search engine that finds movies based on descriptive queries (e.g., "A movie about space travel and robots") and clusters them into genres automatically.

---

## Prerequisites
- Basic Python knowledge.
- Libraries to install:
  ```bash
  pip install sentence-transformers pandas scikit-learn umap-learn matplotlib
  ```

---

## Phase 1: Data Preparation (15 mins)

Download a small movie dataset (or use the sample code below).

```python
import pandas as pd

# Sample Dataset
data = {
    'title': [
        "Inception", "Interstellar", "The Dark Knight", "The Godfather", 
        "Pulp Fiction", "The Matrix", "Star Wars", "Finding Nemo", 
        "Toy Story", "The Lion King", "Seven", "The Silence of the Lambs"
    ],
    'description': [
        "A thief who steals corporate secrets through dream-sharing technology.",
        "A team of explorers travel through a wormhole in space to ensure survival.",
        "When the menace known as the Joker wreaks havoc on Gotham.",
        "The aging patriarch of an organized crime dynasty transfers control.",
        "The lives of two mob hitmen, a boxer, and a gangster's wife intertwine.",
        "A computer hacker learns from mysterious rebels about the true nature of his reality.",
        "Luke Skywalker joins forces with a Jedi Knight and a cocky pilot.",
        "A clownfish embark on a journey to find his son in the Great Barrier Reef.",
        "A cowboy doll is profoundly threatened and jealous when a new spaceman arrives.",
        "A lion prince is cast out of his pride by his cruel uncle.",
        "Two detectives hunt a serial killer who uses the seven deadly sins as his motifs.",
        "A young F.B.I. cadet must receive the help of an incarcerated cannibal killer."
    ]
}
df = pd.DataFrame(data)
```

---

## Phase 2: Generating Embeddings (15 mins)

Use `Sentence-BERT` to transform descriptions into vectors.

```python
from sentence_transformers import SentenceTransformer

# Load a lightweight model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings for descriptions
embeddings = model.encode(df['description'].tolist())
print(f"Embeddings generated! Shape: {embeddings.shape}")
```

---

## Phase 3: Implementing Semantic Search (20 mins)

Create a function that takes a query, generates its embedding, and finds the top 3 most similar movies using **Cosine Similarity**.

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def search_movies(query):
    query_vec = model.encode([query])
    similarities = cosine_similarity(query_vec, embeddings)[0]
    
    # Get top 3 indices
    top_indices = np.argsort(similarities)[::-1][:3]
    
    print(f"\nQuery: '{query}'")
    for idx in top_indices:
        print(f"- {df.iloc[idx]['title']} (Score: {similarities[idx]:.4f})")

# Test it
search_movies("a space adventure with lasers")
search_movies("scary crime investigation")
```

---

## Phase 4: Clustering & Visualization (30 mins)

Group the movies into 3 clusters (e.g., Sci-Fi, Drama, Animation) and visualize them in 2D.

```python
from sklearn.cluster import KMeans
import umap
import matplotlib.pyplot as plt

# 1. Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['cluster'] = kmeans.fit_predict(embeddings)

# 2. Dimensionality Reduction
reducer = umap.UMAP(n_neighbors=5, min_dist=0.3)
umap_emb = reducer.fit_transform(embeddings)

# 3. Visualization
plt.figure(figsize=(10, 6))
scatter = plt.scatter(umap_emb[:, 0], umap_emb[:, 1], c=df['cluster'], cmap='viridis')
for i, title in enumerate(df['title']):
    plt.annotate(title, (umap_emb[i, 0], umap_emb[i, 1]), fontsize=9)
plt.title("Movie Clusters by Semantic Meaning")
plt.colorbar(scatter, label='Cluster ID')
plt.show()
```

---

## Phase 5: Challenges (The "Expert" part)

If you have time, try these:
1. **Hybrid Search:** Mix keyword matching (using `df['description'].str.contains`) with semantic search.
2. **Re-ranking:** Fetch the top 5 results using Cosine Similarity, then re-rank them using a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
3. **Thresholding:** Only return results if the similarity score is above 0.4.

---

## What you learned:
- How to convert text to mathematical vectors (Embeddings).
- How to measure "meaning distance" (Cosine Similarity).
- How to group data automatically (K-Means).
- How to "see" high-dimensional data (UMAP).
