# Vector Databases: Similarity Search Deep Dive

## Table of Contents
1. [Search Basics](#search-basics)
2. [Similarity Metrics](#similarity-metrics)
3. [Exact vs Approximate Search](#exact-vs-approximate)
4. [Search Algorithms](#search-algorithms)
5. [k-NN Search](#k-nn-search)
6. [Range Search](#range-search)
7. [Search Optimization](#search-optimization)
8. [Common Issues & Solutions](#issues-solutions)

---

## Search Basics

### What is Similarity Search?
Finding vectors that are "closest" to a query vector in a high-dimensional space.

### Core Idea
```
Query Vector: "I want to learn machine learning"
             ↓ (embedding)
Query Vec:   [0.2, 0.5, 0.1, ...]
             ↓ (similarity search)
Results:     Documents about ML, AI, algorithms
             (ranked by similarity)
```

### Why It Works
Embeddings from the same model cluster similar content together.
```
Vector Space Visualization:
                 "AI" ●
                    /|\
                  /  |  \
            "ML" ●   |   ● "Deep Learning"
                  \  |  /
                    \|/
             "Neural Nets" ●
             
Distance = Similarity
Closer = More similar
```

---

## Similarity Metrics

### 1. Cosine Similarity (MOST COMMON)
```
Formula:
         A · B
sim = ────────────
      |A| × |B|

Range: -1 to 1 (or 0 to 1 for normalized)
```

**Intuition**: Measures angle between vectors
- Ignores magnitude, focuses on direction
- Perfect for text embeddings
- Normalized vectors: dot product ≈ cosine

**Example**:
```python
import numpy as np

A = np.array([1, 0, 1])
B = np.array([1, 1, 1])

# Cosine similarity
dot_product = np.dot(A, B)              # 2
magnitude_A = np.linalg.norm(A)         # √2
magnitude_B = np.linalg.norm(B)         # √3
cosine_sim = dot_product / (magnitude_A * magnitude_B)  # ~0.816

# Interpretation: 81.6% similar (high!)
```

**When to Use**:
✓ Text/document similarity
✓ Most LLM embeddings (OpenAI, HuggingFace)
✓ When magnitude doesn't matter

---

### 2. Euclidean Distance (L2)
```
Formula:
         ___________________
dist = √(Σ(aᵢ - bᵢ)²)

Smaller = More similar
```

**Intuition**: Straight-line distance in space
- Most intuitive geometric distance
- Sensitive to magnitude differences
- Commonly used in image/vision tasks

**Example**:
```python
A = np.array([1, 0, 1])
B = np.array([1, 1, 1])

euclidean = np.linalg.norm(A - B)  # √(0² + 1² + 0²) = 1

# Smaller distance = more similar
```

**When to Use**:
✓ Image embeddings
✓ When magnitude matters
✓ Vision/audio tasks

---

### 3. Dot Product (Inner Product)
```
Formula:
sim = A · B = Σ(aᵢ × bᵢ)

For normalized vectors ≈ cosine similarity
```

**Intuition**: Sum of element-wise products
- Fastest to compute
- Best performance with normalized vectors
- Many modern DBs optimize for this

**Example**:
```python
A = np.array([0.5, 0.3, 0.2])  # normalized
B = np.array([0.4, 0.4, 0.2])  # normalized

dot_product = np.dot(A, B)  # 0.33

# Larger = more similar
```

**When to Use**:
✓ When speed is critical
✓ With normalized vectors
✓ Large-scale deployments

---

### 4. Manhattan Distance (L1)
```
Formula:
dist = Σ|aᵢ - bᵢ|

Smaller = More similar
```

**Intuition**: Distance if you can only move up/down/left/right
- Faster than Euclidean
- Less accurate
- Robust to outliers

**Example**:
```python
A = np.array([1, 5, 3])
B = np.array([2, 3, 4])

manhattan = sum(abs(a - b) for a, b in zip(A, B))  # 1 + 2 + 1 = 4
```

**When to Use**:
✓ When speed critical and Euclidean too slow
✓ Data with outliers
✓ Sparse vectors

---

### 5. Hamming Distance
```
Formula:
dist = number of differing bits

Smaller = More similar
```

**Intuition**: Count differences in binary vectors
- Ultra-fast (bit operations)
- For binary/quantized embeddings
- Used with binary-quantized vectors

**Example**:
```python
A = [1, 0, 1, 1, 0]  # binary
B = [1, 0, 0, 1, 1]  # binary

hamming = sum(a != b for a, b in zip(A, B))  # 2 (positions differ)
```

**When to Use**:
✓ Binary embeddings
✓ Extreme speed needed
✓ Quantized/hashed vectors

---

## Similarity Metrics Comparison

```
Metric      │ Speed    │ Accuracy │ Use Case
────────────┼──────────┼──────────┼──────────────────
Cosine      │ Medium   │ Excellent│ Text (most common)
Euclidean   │ Slow     │ Good     │ Images/vision
Dot Prod.   │ Fast     │ V.Good   │ Normalized vecs
Manhattan   │ Medium   │ Okay     │ High dims, outliers
Hamming     │ V.Fast   │ Okay     │ Binary vecs
```

---

## Exact vs Approximate Search

### Exact Search (Brute Force)
```
For each query vector:
  For each stored vector:
    Calculate distance
  Sort by distance
  Return top-K

Time: O(n × d)
n = number of vectors
d = dimensions

Example: 1M vectors, 1536 dims → 1.5B operations ⚠️
```

### Approximate Search (ANN)
```
Use index to narrow down search space:
  Use HNSW/IVF to find candidates
  Calculate distance only for candidates
  Return top-K

Time: O(log n) to O(√n)

Example: Same 1M vectors → 10k-100k operations ✓
```

### Accuracy Trade-off
```
Metric: Recall @ K
= (# of correct results found) / (total correct results)

Exact: 100% recall (all correct)
HNSW:  99%+ recall (nearly perfect)
IVF:   95-99% recall (usually fine)
LSH:   80-90% recall (lower accuracy)

Trade-off: Speed for tiny accuracy loss
```

---

## Search Algorithms

### 1. Greedy Search (HNSW)
```
1. Start at entry point in top layer
2. Move to nearest unvisited neighbor
3. If can't get closer → move to next layer
4. Repeat until at target layer
5. Return top-K

Characteristics:
- Fast: O(log n)
- Greedy: Doesn't backtrack
- Layered: Works through hierarchy
```

### 2. Cluster-Based Search (IVF)
```
1. Find nearest clusters to query
2. Search vectors in those clusters
3. Return top-K

Characteristics:
- Two-phase: Cluster selection + vector search
- Configurable precision: nprobe parameter
- Scales well with massive datasets
```

### 3. Hash-Based Search (LSH)
```
1. Hash query to bucket ID(s)
2. Search in those buckets
3. Return top-K

Characteristics:
- Ultra-fast: O(1) typical
- Lower accuracy: trade-off
- Probabilistic: randomness involved
```

### 4. Tree-Based Search (Annoy)
```
1. Traverse decision trees
2. Find leaf containing query
3. Search nearby leaves
4. Return top-K

Characteristics:
- Good for offline/static data
- Memory efficient (disk-based)
- No dynamic updates
```

---

## k-NN Search

### Definition
**k-Nearest Neighbors Search**: Find the k closest vectors to a query vector.

```
Query vector
     ↓
Find 5 nearest neighbors
     ↓
Return: [vec1, vec2, vec3, vec4, vec5]
Ranked by distance (closest first)
```

### Algorithm (Conceptual)
```python
def knn_search(query_vec, all_vecs, k, metric='cosine'):
    distances = []
    
    # Calculate distance to all vectors
    for vec in all_vecs:
        dist = calculate_distance(query_vec, vec, metric)
        distances.append((vec, dist))
    
    # Sort by distance
    distances.sort(key=lambda x: x[1])
    
    # Return top-k
    return distances[:k]
```

### Parameters
```
k = number of neighbors to return

Small k (k=1-5):
  - Strict relevance
  - Return only most similar
  
Medium k (k=10-50):
  - Balanced
  - Most common in practice
  
Large k (k=100+):
  - Loose relevance
  - Get many similar items
```

### Example: RAG Context Retrieval
```
User Query: "How do I use vector databases?"
     ↓
Query embedding: [0.2, 0.5, ...]
     ↓
k-NN search with k=5
     ↓
Top 5 most relevant documents retrieved
     ↓
LLM uses these for context

If k too small: Missing relevant context
If k too large: Irrelevant documents included
```

---

## Range Search

### Definition
Find all vectors within a certain distance from query.

```
Range Search:
Query + Distance Threshold → All vectors within threshold

Example:
Query = [0.1, 0.2, 0.3]
Threshold = 0.5 (cosine distance)

Result: All vectors with distance < 0.5 to query
Count: Unknown (could be 1 or 1 million)
```

### k-NN vs Range Search
```
k-NN:
- Fixed result count
- Variable distance threshold
- Example: "Get 10 closest"

Range Search:
- Variable result count
- Fixed distance threshold
- Example: "Get all within distance 0.5"
```

### Use Cases
```
k-NN (Fixed k):
  - Recommendations (show 10 items)
  - Search results (show top 5)
  
Range Search (Fixed threshold):
  - Anomaly detection (flag if distance > threshold)
  - Clustering (find all in cluster)
  - Quality filtering (only use high-confidence matches)
```

### Example Implementation
```python
def range_search(query_vec, all_vecs, threshold, metric='cosine'):
    results = []
    
    for vec in all_vecs:
        dist = calculate_distance(query_vec, vec, metric)
        if dist < threshold:  # Within threshold
            results.append((vec, dist))
    
    return sorted(results, key=lambda x: x[1])
```

---

## Search Optimization

### 1. Query-time Parameters
```python
# HNSW
search_params = {
    "ef": 50  # Increase for better recall, slower search
}
# ef=50:  95% recall, 10ms
# ef=100: 97% recall, 15ms
# ef=200: 99% recall, 25ms
```

### 2. Batch Searching
```python
# Search one query: slow
index.search(single_query, k=10)

# Search many queries: faster (vectorized operations)
index.search_batch(queries_batch, k=10)

# Benefit: Better CPU utilization, cache efficiency
```

### 3. Filtering During Search
```python
# Without filtering
results = search(query, k=10)  # Gets 10 closest

# With metadata filtering
results = search(query, k=10, 
                filter={"category": "ML", "year": ">2023"})
# Gets 10 closest that match filter
# More on this in next section!
```

### 4. Reranking
```python
# Step 1: Get candidate set (fast approximate search)
candidates = index.search(query, k=100)

# Step 2: Rerank with more expensive metric (exact cosine, cross-encoder)
reranked = rerank(candidates, query, top_k=10)

# Result: Better accuracy than pure approximate search
```

### 5. Caching
```python
# Popular queries
popular_queries_cache = {
    "machine learning": pre_computed_results,
    "AI basics": pre_computed_results
}

# Check cache before expensive search
if query in popular_queries_cache:
    return cache[query]
```

---

## Common Issues & Solutions

### Issue 1: Low Recall (Missing Relevant Results)
```
Symptom: Search results are not relevant

Solutions:
✓ Increase ef (for HNSW)
✓ Increase nprobe (for IVF)
✓ Use larger k
✓ Check embedding model quality
✓ Verify vector normalization
```

### Issue 2: Slow Search
```
Symptom: Search queries taking too long

Solutions:
✓ Decrease ef (trade for recall)
✓ Decrease k
✓ Use IVF instead of HNSW
✓ Add quantization (PQ, SQ)
✓ Use GPU acceleration
✓ Batch queries together
```

### Issue 3: High Memory Usage
```
Symptom: Index taking too much RAM

Solutions:
✓ Use IVF (lower memory than HNSW)
✓ Apply Product Quantization
✓ Use Scalar Quantization
✓ Reduce vector dimensions
✓ Use disk-based indexes
```

### Issue 4: Inconsistent Results
```
Symptom: Same query returns different results

Solutions:
✓ Check if index is rebuilt frequently
✓ Verify randomness seed (LSH)
✓ Check for vector normalization inconsistency
✓ Verify metric consistency (cosine vs L2)
```

### Issue 5: Embedding Quality Poor
```
Symptom: Even closest vectors not semantically similar

Solutions:
✓ Use better embedding model
✓ Fine-tune embedding model on your domain
✓ Verify text preprocessing (tokenization, cleaning)
✓ Add domain-specific metadata
✓ Use hybrid search (vector + keyword)
```

---

## Advanced: Search Strategies

### 1. Multi-Stage Retrieval
```
Stage 1: Quick filter (large k)
  - Fast approximate search
  - Get 100 candidates
  
Stage 2: Rerank with expensive metric
  - Cross-encoder scoring
  - Get top 10
  
Stage 3: Post-processing
  - Diversity sampling
  - Deduplication
  - Final ranking
```

### 2. Iterative Search
```
First iteration: Get k results
User feedback: "Not relevant enough"
Second iteration: Use same query but different index/metric
```

### 3. Sub-vector Search
```
Split vector into parts:
- Part 1: General similarity
- Part 2: Specific details
- Part 3: Domain-specific

Search independently, combine results
```

---

## Key Takeaways

1. **Cosine** is default for text, **Euclidean** for images
2. **k-NN** for fixed result count, **Range** for distance threshold
3. **Approximate search** (ANN) essential for billions of vectors
4. **Trade-off**: Recall vs Speed (adjust parameters)
5. **Reranking** improves accuracy: get candidates then rerank
6. **Batch searching** faster than single queries
7. **Monitor** recall@K and QPS in production

---

## Next Steps
- Learn about **Metadata Filtering** for conditional searches
- Explore **Hybrid Search** (keyword + vector)
- Study practical implementations with Pinecone, Weaviate, FAISS
