# Similarity Search and Cosine Similarity (Beginner to Expert)

## What this file covers
- Why similarity search is the heart of RAG retrieval
- Cosine similarity from intuition to implementation
- Beginner, intermediate, and expert practices
- Common mistakes and optimization tips

---

## 1. Why Similarity Search Matters in RAG

In RAG, retrieval quality controls answer quality.

Pipeline position:
1. Ingestion
2. Chunking
3. Embedding
4. Similarity search (this file)
5. Generation

If retrieval is poor, generation will be poor even with a strong LLM.

---

## 2. Cosine Similarity Intuition

Given two vectors $A$ and $B$:

$$
\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\|\|B\|}
$$

Interpretation:
- $1.0$: same direction (very similar meaning)
- $0.0$: orthogonal (unrelated)
- $-1.0$: opposite direction (usually rare in sentence embeddings)

Why cosine is popular:
- Focuses on angle, not magnitude
- Stable for embedding comparison
- Works well with normalized vectors

---

## 3. Beginner Level

### 3.1 Basic Python implementation

```python
import math


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


query = [0.80, 0.10, 0.05]
doc1 = [0.79, 0.12, 0.04]  # close
doc2 = [0.10, 0.85, 0.20]  # far

print(cosine_similarity(query, doc1))
print(cosine_similarity(query, doc2))
```

### 3.2 Top-k retrieval

```python
def top_k_retrieval(query_vec, docs, k=3):
    # docs = list of (doc_id, doc_vec, text)
    scored = []
    for doc_id, doc_vec, text in docs:
        score = cosine_similarity(query_vec, doc_vec)
        scored.append((score, doc_id, text))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:k]
```

Beginner defaults:
- Chunk size: 300-500 tokens
- Top-k: 3 to 5
- Similarity threshold: 0.55 to 0.70

---

## 4. Intermediate Level

### 4.1 Normalization best practice

Pre-normalize vectors once for speed:

```python
import numpy as np


def l2_normalize(v):
    v = np.array(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

# If vectors are normalized, cosine similarity == dot product
# This makes retrieval much faster.
```

### 4.2 Efficient vectorized search

```python
import numpy as np


def vectorized_top_k(query_vec, matrix, ids, k=5):
    # matrix shape: (num_docs, dim), all normalized
    # query_vec shape: (dim,), normalized
    scores = matrix @ query_vec
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [(float(scores[i]), ids[i]) for i in top_indices]
```

### 4.3 Compare similarity metrics

- Cosine similarity: best default for text embeddings
- Dot product: fast when normalized
- Euclidean distance: less common for sentence search in RAG

### 4.4 Good retrieval diagnostics

Track these:
- Recall@k: did relevant chunk appear in top-k?
- MRR: how early relevant chunk appears
- Hit rate: percentage of queries with at least one relevant chunk

---

## 5. Expert Level

### 5.1 Approximate Nearest Neighbor (ANN)

For large datasets, exact search is slow. Use ANN indexes:
- FAISS (local)
- HNSW indexes
- Vector DB services (Pinecone, Weaviate, Qdrant, Milvus)

Concept:
- Slightly approximate candidates
- Big speedup with small quality loss

### 5.2 Two-stage retrieval

1. Dense retrieval with cosine (top-50)
2. Rerank with cross-encoder (top-5)

This often improves answer quality significantly for complex queries.

### 5.3 Dynamic top-k

Instead of fixed k:
- If top score is high and margin is clear, keep fewer chunks
- If scores are close/low, keep more chunks

Example policy:
- top1 > 0.85 and top1-top2 > 0.08 -> k=3
- otherwise -> k=8

### 5.4 Hybrid retrieval

Combine:
- Dense cosine search (semantic)
- Sparse lexical search (BM25)

Final score example:

$$
\text{hybrid} = \alpha \cdot \text{dense} + (1-\alpha) \cdot \text{sparse}
$$

Use this when exact keywords are critical (codes, IDs, errors).

---

## 6. Common Mistakes

1. Using different embedding models for documents and query
2. No chunk overlap causing context breaks
3. Top-k too low for complex questions
4. No metadata filtering (time, source, tenant)
5. Assuming high cosine score always means factual relevance

---

## 7. Practical Tuning Checklist

1. Normalize vectors
2. Start with k=5
3. Evaluate Recall@5 on 20 real queries
4. Try k in [3, 5, 8, 12]
5. Add reranking if quality stalls
6. Add metadata filters
7. Re-evaluate on realistic user questions

---

## 8. Quick Summary

- Cosine similarity is the default similarity metric for RAG text retrieval.
- Retrieval quality drives final generation quality.
- Strong production setup: normalized vectors + ANN + reranking + evaluation.
