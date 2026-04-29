# Distance Metrics & Similarity Measures

## Table of Contents
1. [Why Distance Metrics Matter](#why-distance-metrics-matter)
2. [Cosine Similarity](#cosine-similarity)
3. [Euclidean Distance](#euclidean-distance)
4. [Manhattan Distance](#manhattan-distance)
5. [Other Distance Metrics](#other-distance-metrics)
6. [Comparison & When to Use](#comparison--when-to-use)
7. [Implementation Guide](#implementation-guide)
8. [Advanced Topics](#advanced-topics)

---

## Why Distance Metrics Matter

### The Core Problem

We have embeddings (vectors). How do we measure **how similar** two embeddings are?

```
Embedding of "cat":     [0.2, 0.8, -0.1, 0.5]
Embedding of "dog":     [0.25, 0.75, -0.05, 0.52]
Embedding of "pizza":   [-0.9, 0.1, 0.8, -0.3]

Question: Which is more similar to "cat" - "dog" or "pizza"?
Answer: Use a distance metric to measure!
```

### Impact on Applications

Distance metrics determine accuracy in:
- **Search**: Which documents are retrieved
- **Clustering**: How items are grouped
- **Recommendation**: What gets suggested
- **Anomaly Detection**: What's considered normal

---

## Cosine Similarity

### Intuition

**Cosine similarity measures the angle between vectors**, not their magnitude.

```
Think of vectors as arrows pointing from origin:

    Vector A: [1, 1]    Vector B: [2, 2]    Vector C: [1, -1]
    
    Visualized:
    
         │    C
         │   /
    ─────┼──────
        /│      
       / │      
      A  B      
      
    A & B: Same direction → High cosine similarity ✓
    A & C: Opposite direction → Low cosine similarity ✗
```

### Formula

$$\text{cosine similarity} = \frac{\vec{A} \cdot \vec{B}}{||\vec{A}|| \times ||\vec{B}||}$$

Where:
- $\vec{A} \cdot \vec{B}$ = dot product
- $||\vec{A}||$ = magnitude (L2 norm) of A
- Range: **-1 to 1** (-1 = opposite, 0 = perpendicular, 1 = identical direction)

### Manual Calculation

```
Embedding A: [1, 2, 3]
Embedding B: [2, 4, 6]

Step 1: Dot product
A · B = (1×2) + (2×4) + (3×6) = 2 + 8 + 18 = 28

Step 2: Magnitudes
||A|| = √(1² + 2² + 3²) = √14 ≈ 3.742
||B|| = √(2² + 4² + 6²) = √56 ≈ 7.483

Step 3: Divide
Cosine Similarity = 28 / (3.742 × 7.483) = 28 / 28 = 1.0

Result: IDENTICAL DIRECTION (B is just A scaled)
```

### Python Implementation

```python
import numpy as np
from scipy.spatial.distance import cosine

# Method 1: Manual calculation
A = np.array([1, 2, 3])
B = np.array([2, 4, 6])

dot_product = np.dot(A, B)
magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)
cosine_sim = dot_product / (magnitude_A * magnitude_B)
print(f"Cosine Similarity: {cosine_sim:.4f}")  # 1.0

# Method 2: Using scipy
similarity = 1 - cosine(A, B)
print(f"Cosine Similarity: {similarity:.4f}")  # 1.0

# Method 3: Normalized vectors (fastest for many comparisons)
A_norm = A / np.linalg.norm(A)
B_norm = B / np.linalg.norm(B)
similarity = np.dot(A_norm, B_norm)
print(f"Cosine Similarity: {similarity:.4f}")  # 1.0

# Method 4: Sklearn
from sklearn.metrics.pairwise import cosine_similarity
similarity_matrix = cosine_similarity([A], [B])
print(f"Cosine Similarity: {similarity_matrix[0][0]:.4f}")  # 1.0
```

### Real Embedding Example

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = [
    "The cat sat on the mat",
    "A cat sitting on a mat",
    "Pizza is delicious"
]

embeddings = model.encode(texts)

# Compare first two (similar)
sim_similar = 1 - cosine(embeddings[0], embeddings[1])
print(f"Similarity (cat sentences): {sim_similar:.4f}")  # ~0.95

# Compare first and third (different)
sim_different = 1 - cosine(embeddings[0], embeddings[2])
print(f"Similarity (cat vs pizza): {sim_different:.4f}")  # ~0.30
```

### When to Use Cosine Similarity

✅ **Best for:**
- Embedding similarity (default for semantic search)
- Text/NLP tasks
- When magnitude doesn't matter (direction matters)
- High-dimensional spaces (embeddings are 384-3072 dims)

❌ **Not for:**
- Geographic distances (lat/lon coordinates)
- Item prices
- When magnitude matters (e.g., user activity levels)

---

## Euclidean Distance

### Intuition

**Euclidean distance measures straight-line distance** between points in space.

```
Think of points on a map:

        Point B (3, 4)
           •
          /│
         / │
        /  │ (vertical distance = 3)
       /   │
      •────────
   Point A (0, 0)
   (horizontal distance = 3)
   
Euclidean distance = √(3² + 3²) = √18 ≈ 4.24
```

### Formula

$$\text{Euclidean Distance} = \sqrt{\sum_{i=1}^{n} (A_i - B_i)^2}$$

Or in 2D:
$$d = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}$$

### Manual Calculation

```
Vector A: [1, 2, 3]
Vector B: [4, 5, 6]

Step 1: Calculate differences
Δx = 4 - 1 = 3
Δy = 5 - 2 = 3
Δz = 6 - 3 = 3

Step 2: Square differences
Δx² = 9
Δy² = 9
Δz² = 9

Step 3: Sum and square root
Distance = √(9 + 9 + 9) = √27 ≈ 5.196

Result: DISTANCE of 5.196 units
```

### Python Implementation

```python
import numpy as np
from scipy.spatial.distance import euclidean

# Method 1: Manual calculation
A = np.array([1, 2, 3])
B = np.array([4, 5, 6])

distance = np.sqrt(np.sum((A - B)**2))
print(f"Euclidean Distance: {distance:.4f}")  # 5.196

# Method 2: Using scipy
distance = euclidean(A, B)
print(f"Euclidean Distance: {distance:.4f}")  # 5.196

# Method 3: Using numpy linalg
distance = np.linalg.norm(A - B)
print(f"Euclidean Distance: {distance:.4f}")  # 5.196

# Method 4: Convert to similarity (0-1 range)
# Closer = higher similarity
max_possible_distance = np.sqrt(len(A) * 100)  # Approximate max
similarity = 1 / (1 + distance / max_possible_distance)
print(f"Euclidean Similarity: {similarity:.4f}")
```

### Batch Distance Calculation

```python
from scipy.spatial.distance import cdist

# Multiple embeddings
query = np.array([1, 2, 3])
corpus = np.array([
    [1, 2, 3],      # Identical
    [2, 3, 4],      # Close
    [10, 20, 30]    # Far
])

# Compute distances from query to all corpus items
distances = cdist([query], corpus, metric='euclidean')[0]
print(f"Distances: {distances}")  # [0.0, 1.732, 30.597]

# Rank by distance
sorted_indices = np.argsort(distances)
print(f"Ranked indices: {sorted_indices}")  # [0, 1, 2]
```

### When to Use Euclidean Distance

✅ **Best for:**
- Spatial/geographic data (lat/lon)
- When magnitude matters (different scales)
- K-Means clustering
- Physical distances

❌ **Not ideal for:**
- High-dimensional embedding spaces (curse of dimensionality)
- When direction matters more than magnitude
- Sparse data

---

## Manhattan Distance

### Intuition

**Manhattan distance measures movement along grid lines** (like NYC blocks).

```
        (1, 3)
           •
           │
           │ (1 block up)
           │
    ──────•─────→ (3 blocks right)
    (0, 0)

Manhattan distance = |1-3| + |0-1| = 2 + 1 = 3 blocks
Euclidean distance = √((1-3)² + (0-1)²) = √5 ≈ 2.236 (direct)
```

### Formula

$$\text{Manhattan Distance} = \sum_{i=1}^{n} |A_i - B_i|$$

Also called: **L1 distance** or **Taxicab distance**

### Python Implementation

```python
import numpy as np
from scipy.spatial.distance import cityblock

A = np.array([1, 2, 3])
B = np.array([4, 5, 6])

# Method 1: Manual
distance = np.sum(np.abs(A - B))
print(f"Manhattan Distance: {distance}")  # 9

# Method 2: Using scipy
distance = cityblock(A, B)
print(f"Manhattan Distance: {distance}")  # 9
```

### When to Use Manhattan Distance

✅ **Best for:**
- Grid-based data (chess, game boards)
- Categorical/discrete changes
- Interpretability (sum of individual differences)
- Robustness to outliers

---

## Other Distance Metrics

### Hamming Distance

Counts differing dimensions (for binary/categorical data).

```
Vector A: [1, 0, 1, 0]
Vector B: [1, 1, 1, 0]

Hamming distance = 1  (only position 1 differs)
```

```python
from scipy.spatial.distance import hamming

A = [1, 0, 1, 0]
B = [1, 1, 1, 0]

distance = hamming(A, B)
print(f"Hamming Distance: {distance}")  # 0.25 (1 out of 4)
```

### Jaccard Distance

For set-based similarity.

```
Set A: {cat, dog, bird}
Set B: {cat, dog, fish}

Intersection: {cat, dog}
Union: {cat, dog, bird, fish}

Jaccard similarity = |A ∩ B| / |A ∪ B| = 2/4 = 0.5
Jaccard distance = 1 - 0.5 = 0.5
```

```python
from scipy.spatial.distance import jaccard

A = [1, 0, 1, 0]  # Binary representation
B = [1, 0, 0, 1]

distance = jaccard(A, B)
```

### Minkowski Distance (Generalization)

$$\text{Minkowski Distance} = \left(\sum_{i=1}^{n} |A_i - B_i|^p\right)^{1/p}$$

- p=1: Manhattan Distance
- p=2: Euclidean Distance
- p=∞: Chebyshev Distance (max absolute difference)

```python
from scipy.spatial.distance import minkowski

A = [1, 2, 3]
B = [4, 5, 6]

# p=1 (Manhattan)
distance = minkowski(A, B, p=1)
print(f"Manhattan: {distance}")  # 9

# p=2 (Euclidean)
distance = minkowski(A, B, p=2)
print(f"Euclidean: {distance}")  # 5.196

# p=3
distance = minkowski(A, B, p=3)
print(f"Minkowski(p=3): {distance}")  # 4.327
```

### Correlation Distance

Measures linear relationship between vectors.

```python
from scipy.spatial.distance import correlation

A = [1, 2, 3, 4, 5]
B = [2, 4, 6, 8, 10]  # Perfect linear relationship

distance = correlation(A, B)
print(f"Correlation Distance: {distance}")  # 0.0 (perfect correlation)
```

---

## Comparison & When to Use

### Visual Comparison

```
Query Point: (0, 0)
Point A: (3, 4)
Point B: (5, 1)

Metric            A      B      Better for
──────────────────────────────────────────
Manhattan        7      6      Grid-based
Euclidean       5.0    5.1     Spatial
Cosine         0.6    0.9      Text/embeddings
```

### Decision Tree

```
                START
                 │
         What's your data?
                 │
    ┌────────────┼────────────┐
    │            │            │
Embeddings    Spatial      Grid/Categorical
(NLP, ML)    (Maps, etc)  (Chess, etc)
    │            │            │
    ▼            ▼            ▼
COSINE      EUCLIDEAN     MANHATTAN
SIMILARITY   DISTANCE     or HAMMING
    │            │            │
Best:        Best:         Best:
• Text      • Physical     • Games
• Images      distances    • Discrete
• Semantic  • K-Means      • Counts
  search                   • Categor.
```

### Detailed Comparison Table

| Metric | Formula | Range | Best For | Speed | Interpretability |
|--------|---------|-------|----------|-------|------------------|
| **Cosine** | A·B/(‖A‖‖B‖) | [-1, 1] | Embeddings | ⭐⭐ Medium | ⭐⭐ Fair |
| **Euclidean** | √Σ(A-B)² | [0, ∞] | Spatial | ⭐⭐ Medium | ⭐⭐⭐ Good |
| **Manhattan** | Σ\|A-B\| | [0, ∞] | Grid | ⭐⭐⭐ Fast | ⭐⭐⭐⭐ Excellent |
| **Hamming** | #differs | [0, n] | Categorical | ⭐⭐⭐ Fast | ⭐⭐⭐⭐ Excellent |
| **Jaccard** | \|A∩B\|/\|A∪B\| | [0, 1] | Sets | ⭐⭐ Medium | ⭐⭐⭐ Good |
| **Correlation** | Pearson r | [-1, 1] | Patterns | ⭐ Slow | ⭐⭐ Fair |

---

## Implementation Guide

### Complete Similarity Search Example

```python
import numpy as np
from scipy.spatial.distance import cosine, euclidean
from sentence_transformers import SentenceTransformer

# 1. Load model and create embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [
    "Machine learning is a subset of AI",
    "Deep learning uses neural networks",
    "Python is a programming language",
    "Artificial intelligence is powerful",
    "Cats are cute animals"
]

embeddings = model.encode(documents)
print(f"Embeddings shape: {embeddings.shape}")  # (5, 384)

# 2. Query embedding
query = "AI and machine learning"
query_embedding = model.encode(query)

# 3. Compare using different metrics
print("\n=== COSINE SIMILARITY ===")
cosine_scores = []
for i, doc_emb in enumerate(embeddings):
    similarity = 1 - cosine(query_embedding, doc_emb)
    cosine_scores.append((i, documents[i], similarity))
    print(f"{i}. {similarity:.4f} - {documents[i]}")

# 4. Compare using Euclidean
print("\n=== EUCLIDEAN DISTANCE ===")
euclidean_scores = []
for i, doc_emb in enumerate(embeddings):
    distance = euclidean(query_embedding, doc_emb)
    # Convert to similarity (closer = higher)
    similarity = 1 / (1 + distance)
    euclidean_scores.append((i, documents[i], similarity))
    print(f"{i}. {similarity:.4f} (dist: {distance:.2f}) - {documents[i]}")

# 5. Rank results
print("\n=== TOP 3 BY COSINE ===")
top_3 = sorted(cosine_scores, key=lambda x: x[2], reverse=True)[:3]
for rank, (idx, doc, score) in enumerate(top_3, 1):
    print(f"{rank}. (score: {score:.4f}) {doc}")
```

### Batch Similarity Computation (Efficient)

```python
import numpy as np
from scipy.spatial.distance import cdist

# Query embedding
query_embedding = model.encode("machine learning")

# Corpus embeddings
corpus_embeddings = model.encode([
    "supervised learning",
    "unsupervised learning",
    "reinforcement learning",
    "transfer learning",
    "feature engineering"
])

# Compute all distances at once
distances = cdist([query_embedding], corpus_embeddings, metric='cosine')[0]
similarities = 1 - distances

# Rank
sorted_idx = np.argsort(similarities)[::-1]  # Descending order

print("Ranked by similarity:")
for rank, idx in enumerate(sorted_idx, 1):
    print(f"{rank}. {similarities[idx]:.4f}")
```

### Performance Optimization

```python
import numpy as np
from time import time

# For large-scale similarity search:

# 1. Normalize embeddings once (for cosine similarity)
embeddings_normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
query_normalized = query_embedding / np.linalg.norm(query_embedding)

# 2. Use dot product instead of cosine (equivalent for normalized vectors)
start = time()
similarities = np.dot(embeddings_normalized, query_normalized)
elapsed = time() - start
print(f"Computed {len(embeddings)} similarities in {elapsed:.4f}s")

# 3. For GPU acceleration (if available)
import torch

embeddings_tensor = torch.from_numpy(embeddings_normalized).cuda()
query_tensor = torch.from_numpy(query_normalized).cuda()

similarities_gpu = torch.mm(embeddings_tensor, query_tensor.unsqueeze(1))
```

---

## Advanced Topics

### 1. Approximate Nearest Neighbors (ANN)

For large-scale similarity search (millions of documents):

```python
import faiss
import numpy as np

# Create FAISS index
embeddings = model.encode(large_document_list)
embeddings = embeddings.astype(np.float32)

# Build index (k=128 means 128 neighbors per cluster)
index = faiss.IndexFlatL2(384)  # L2 = Euclidean distance
index.add(embeddings)

# Search
query_embedding = model.encode("query text").astype(np.float32)
distances, indices = index.search(np.array([query_embedding]), k=10)

print(f"Top 10 nearest: {indices[0]}")
```

Alternatives: Annoy, Locality-Sensitive Hashing (LSH)

### 2. Distance Metric Learning

Train embeddings to optimize specific distance metric:

```python
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers import InputExample
from torch.utils.data import DataLoader

model = SentenceTransformer('all-MiniLM-L6-v2')

# Training data with similarity labels
examples = [
    InputExample(texts=['text1', 'text2'], label=0.9),  # Similar
    InputExample(texts=['text3', 'text4'], label=0.1),  # Dissimilar
]

# Use CosineSimilarityLoss to optimize cosine similarity
loader = DataLoader(examples, batch_size=16, shuffle=True)
loss = losses.CosineSimilarityLoss(model)

model.fit(train_objectives=[(loader, loss)], epochs=1)
```

### 3. Heterogeneous Distance Metrics

Different metrics for different feature types:

```python
from scipy.spatial.distance import cosine, euclidean

# Mix text embedding (cosine) and price distance (euclidean)
text_distance = cosine(text_emb1, text_emb2)
price_distance = euclidean([price1], [price2])[0]

# Weighted combination
combined_distance = 0.8 * text_distance + 0.2 * price_distance
```

---

## Key Takeaways

1. **Cosine similarity** is default for embeddings (semantic search)
2. **Euclidean distance** better for spatial/magnitude-dependent data
3. **Manhattan distance** faster and more interpretable for grid-based data
4. **Distance metric choice significantly impacts results**
5. **Normalize embeddings** to speed up cosine similarity calculations
6. **Use ANN/FAISS** for large-scale searches (>100k documents)
7. **Metric learning** can optimize embeddings for specific tasks

---

## Quick Reference

```python
# Cosine Similarity (Embeddings)
from scipy.spatial.distance import cosine
sim = 1 - cosine(A, B)

# Euclidean Distance
import numpy as np
dist = np.linalg.norm(A - B)

# Manhattan Distance
from scipy.spatial.distance import cityblock
dist = cityblock(A, B)

# Batch computation (fast)
from scipy.spatial.distance import cdist
dists = cdist([query], corpus, metric='cosine')
```
