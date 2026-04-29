# Vector Databases: Indexing Methods

## Table of Contents
1. [Why Indexing](#why-indexing)
2. [Index Fundamentals](#index-fundamentals)
3. [HNSW (Hierarchical Navigable Small World)](#hnsw)
4. [IVF (Inverted File Index)](#ivf)
5. [Other Indexing Methods](#other-methods)
6. [Comparison & Trade-offs](#comparison)
7. [Choosing the Right Index](#choosing)

---

## Why Indexing?

### The Problem: Search Complexity
```
Naive approach (brute force):
For every query vector, compute distance to ALL vectors
Time: O(n × d) where n = num vectors, d = dimensions

With 1 million 1536-dim vectors:
1,000,000 × 1,536 = 1.5 BILLION operations per query ❌
Takes minutes!

Solution: Smart indexing for O(log n) or better ✓
```

### Index Trade-offs
```
┌────────────────────────────────────────────┐
│           Search Quality (Recall)           │
│              vs Speed                       │
├────────────────────────────────────────────┤
│  Exact Search:   Slow, perfect accuracy    │
│  HNSW:          Fast, 99%+ accuracy       │
│  IVF:           Very fast, 95%+ accuracy  │
│  LSH:           Ultra-fast, 80%+ accuracy │
└────────────────────────────────────────────┘
```

---

## Index Fundamentals

### What is an Index?
An index is a **data structure** that enables fast retrieval without scanning all vectors.

### Key Properties
```
Index Quality Metrics:

1. Recall @ K:
   - What % of true top-K neighbors are found?
   - Higher = more accurate (95-99%+ for good indexes)
   
2. QPS (Queries Per Second):
   - How many queries can it handle?
   - Higher = better scalability
   
3. Memory Overhead:
   - How much extra memory for the index?
   - Trade-off: more memory = faster search
```

### When to Build Index
```
Small dataset (< 10k vectors): Skip indexing, brute force is fine
Medium (10k - 1M): Lightweight index (IVF, LSH)
Large (> 1M): Advanced index (HNSW)
Huge (> 100M): Specialized index + quantization
```

---

## HNSW (Hierarchical Navigable Small World)

### Overview
HNSW is a **graph-based** approximate nearest neighbor algorithm. It's currently the **most popular** for vector databases.

### How HNSW Works

#### Step 1: Hierarchical Layers
```
        Layer 2: ● ─── ●              (sparse)
                  │     │
        Layer 1: ● ─── ● ─── ●        (medium)
                  │ \   │ /  │
        Layer 0: ● ─ ● ─ ● ─ ●       (dense, all points)
                   \ │   │ /
                    \│   │/
                Entry point
```

- Start from top layer (entry point)
- Work down towards target layer
- Each layer is navigable without global jumps

#### Step 2: Greedy Search
```
1. Start at entry point in top layer
2. Greedily move to nearest neighbor
3. When can't get closer, move down to next layer
4. Repeat until at target layer
5. Return top-K nearest neighbors
```

### HNSW Parameters

```python
hnsw_config = {
    "M": 32,              # Max connections per vertex
                          # Higher = more accurate, more memory
                          # Typical: 16-64
    
    "efConstruction": 200, # Size of dynamic candidate list
                           # Higher = more accurate index
                           # Typical: 200-500
    
    "ef": 50              # Query-time parameter
                          # Higher = more accurate search
                          # Typical: 50-500
}
```

### HNSW Performance
```
Build Time:     O(n log n) - efficient
Search Time:    O(log n) - very fast
Recall:         99%+ - excellent
Memory:         ~1.5-2x vector size
Scalability:    Excellent for 1M-500M vectors
```

### HNSW Example Code
```python
from hnswlib import Index

# Create index
index = Index(space='cosine', dim=1536)
index.init_index(max_elements=1000000, ef_construction=200, M=32)

# Add vectors
index.add_items(vectors, ids)

# Search
labels, distances = index.knn_query(query_vector, k=5)
# labels: [id1, id2, ...] (closest points)
# distances: [0.1, 0.15, ...] (distances)
```

### When to Use HNSW
✓ General-purpose similarity search
✓ When you need 99%+ recall
✓ Medium to large datasets (1M - 500M vectors)
✓ Relatively small memory budget (compared to exact search)

---

## IVF (Inverted File Index)

### Overview
IVF is a **clustering-based** approach. Divide space into clusters, search only relevant clusters.

### How IVF Works

#### Step 1: Training Phase
```
1. Cluster all vectors into K clusters (e.g., K=1000)
   • Use k-means or similar
   • Each cluster has a centroid

2. Assign each vector to nearest cluster
   Vector → Cluster 1, Cluster 5, Cluster 42, ...
```

#### Step 2: Search Phase
```
Query vector → Find nearest clusters (e.g., top 10 clusters)
            → Search only vectors in those clusters
            → Return top-K results
```

### Visual Example
```
Vector space with 4 clusters:

     Cluster A: ●●●    Cluster B: ●●●
       ▲                    ▲
       │ (search here)      │ (maybe search)
       │                    │
       ●●● Cluster C   ● Cluster D
       
Query → Closest cluster = Cluster A
Search only in Cluster A (fast!) + nearby clusters
```

### IVF Parameters
```python
ivf_config = {
    "nlist": 1000,        # Number of clusters
                          # Higher = more precise partitioning
                          # Trade-off with search time
    
    "nprobe": 10,         # How many clusters to search
                          # Higher = more accurate, slower
    
    "metric": "L2"        # Distance metric (L2, Cosine, IP)
}
```

### IVF Performance
```
Build Time:     O(n) - linear, efficient
Search Time:    O(n/k + k*log(k)) where k=nlist
                Much faster with small nprobe
Recall:         95-99% (depends on nprobe)
Memory:         Efficient (original vectors stored)
Scalability:    Very good, especially with GPU acceleration
```

### IVF Example Code
```python
import faiss

# Create and train index
dimension = 1536
nlist = 1000  # clusters
index = faiss.IndexIVFFlat(
    faiss.IndexFlatL2(dimension),  # quantizer
    dimension,
    nlist
)

# Training: build cluster centroids
index.train(training_vectors)

# Add vectors
index.add(vectors)

# Search with nprobe
index.nprobe = 10  # search top-10 clusters
distances, indices = index.search(query_vectors, k=5)
```

### When to Use IVF
✓ Very large datasets (100M+ vectors)
✓ When balanced recall/speed needed
✓ GPU acceleration available
✓ Building time less critical than search time

---

## Other Indexing Methods

### 1. LSH (Locality Sensitive Hashing)
```
Concept: Hash vectors to buckets such that:
         Similar vectors → Same bucket (usually)
         Different vectors → Different buckets

Pros:    Ultra-fast, scales to billions
Cons:    Lower recall (~80-90%)

Use When: Ultra-fast approximate search acceptable
          Huge datasets where even IVF slow
```

### 2. Product Quantization (PQ)
```
Concept: Split vector into segments, compress each segment
         256 values → 1 byte (8x compression)

Pros:    Huge memory savings (10-100x)
Cons:    Accuracy loss
         Need to fine-tune for your data

Use When: Memory is critical constraint
          Billions of vectors
```

### 3. Scalar Quantization (SQ)
```
Concept: Reduce precision: float32 → float16, float8
         Save memory, keep reasonable accuracy

Pros:    Simple, 2-4x memory savings
Cons:    Some accuracy loss

Use When: Memory limited, reasonable recall acceptable
```

### 4. NSW (Navigable Small World)
```
Concept: Simplified HNSW (single layer)
         Like HNSW but without hierarchy

Pros:    Simpler than HNSW
Cons:    HNSW is usually better

Use When: HNSW unavailable, simpler implementation preferred
```

### 5. Annoy (Approximate Nearest Neighbors Oh Yeah)
```
Concept: Random projection trees
         Build trees by recursively splitting space

Pros:    Memory efficient, good for disk-based search
         Static indexes (built once, read many times)

Cons:    No updates without rebuild
         Slower than HNSW for in-memory

Use When: Offline index, no updates needed
          Memory efficiency critical
```

---

## Comparison & Trade-offs

```
Index      │ Recall │ Speed  │ Memory │ Build │ Best For
───────────┼────────┼────────┼────────┼───────┼──────────────
Brute Force│ 100%   │ Slow   │ Low    │ N/A   │ < 100k vecs
HNSW       │ 99%+   │ Fast   │ Medium │ Fast  │ General use
IVF        │ 95-99% │ V.Fast│ Low    │ Med   │ Very large
LSH        │ 80-90% │ Ultra  │ Low    │ Fast  │ Billion+
PQ         │ 90-98% │ Fast   │ V.Low  │ Slow  │ Memory critical
NSW        │ 98%    │ Medium │ Low    │ Med   │ Simple use
Annoy      │ 95%    │ Fast   │ Low    │ Slow  │ Static, offline
```

---

## Choosing the Right Index

### Decision Tree
```
Start: How many vectors?

├─ < 10k vectors
│  └─ No index needed (brute force O(n) acceptable)
│
├─ 10k - 1M vectors
│  └─ Use HNSW
│     • Best for most cases
│     • 99%+ recall
│     • Fast search
│
├─ 1M - 100M vectors
│  ├─ HNSW (if memory available)
│  └─ IVF + GPU (if speed critical)
│
└─ > 100M vectors
   ├─ IVF + Quantization
   ├─ LSH (if ultra-speed needed)
   └─ Consider hybrid (multiple indexes)
```

### Practical Decision Factors

**Choose HNSW if:**
- ✓ Balanced search speed and accuracy needed
- ✓ Can afford memory overhead
- ✓ Building index once or rarely
- ✓ < 500M vectors

**Choose IVF if:**
- ✓ Maximum search speed needed
- ✓ Memory is primary concern
- ✓ Recall < 99% acceptable
- ✓ > 1M vectors
- ✓ GPU available

**Choose LSH if:**
- ✓ Absolute minimal latency needed
- ✓ Billions of vectors
- ✓ Recall < 90% acceptable

**Choose PQ if:**
- ✓ Memory extremely constrained
- ✓ Can sacrifice 5-10% accuracy

---

## Index Tuning Guide

### Improving Recall (if too low)
```python
# HNSW
increase M                # More connections
increase efConstruction   # Better build quality
increase ef              # Better search

# IVF
increase nprobe          # Search more clusters
decrease nlist           # Fewer, larger clusters
```

### Improving Speed (if too slow)
```python
# HNSW
decrease M               # Fewer connections
decrease ef              # Faster search

# IVF
decrease nprobe          # Search fewer clusters
```

### Saving Memory
```python
# Use Quantization
use_scalar_quantization()     # 2-4x savings
use_product_quantization()    # 10-100x savings

# Use IVF instead of HNSW

# Reduce dimensions of vectors (if possible)
```

---

## Key Takeaways

1. **HNSW**: General-purpose winner for 1M-500M vectors
2. **IVF**: For massive scale or when you need extreme speed
3. **Index = Trade-off**: Accuracy vs Speed vs Memory
4. **Start Simple**: Begin with HNSW, optimize if needed
5. **Quantization**: Combine with any index to save memory
6. **Monitor**: Track recall@K and QPS in production

---

## Next Steps
- Learn about **Similarity Search** algorithms in detail
- Explore **Metadata Filtering** for hybrid queries
- Study **Hybrid Search** (keyword + vector)
- Build projects with different indexes
