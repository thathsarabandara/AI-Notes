# Retrieval Optimization in RAG: Top-k and Reranking (Beginner to Expert)

## What this file covers
- How to pick top-k effectively
- Why reranking improves relevance
- End-to-end retrieval optimization strategy
- Practical evaluation metrics and tuning workflow

---

## 1. Retrieval Optimization Goals

In RAG, optimize for:
- High relevance of retrieved chunks
- High answer faithfulness
- Low latency and cost

Core optimization levers:
1. top-k selection
2. reranking
3. filtering and diversification
4. evaluation feedback loop

---

## 2. Beginner Level

### 2.1 Top-k basics

Top-k means: retrieve the k most similar chunks.

Trade-offs:
- Small k (e.g., 2-3): fast, but may miss important context
- Large k (e.g., 10-20): more recall, but more noise and token cost

Safe starting point:
- k = 5 for general Q&A

### 2.2 Basic retrieval code

```python
def retrieve_top_k(query_vec, docs, similarity_fn, k=5):
    scored = []
    for doc in docs:
        s = similarity_fn(query_vec, doc["embedding"])
        scored.append((s, doc))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [doc for _, doc in scored[:k]]
```

### 2.3 Threshold + top-k

Use both:
- Keep only chunks above score threshold (ex: 0.60)
- Then take top-k

This removes obvious noise.

---

## 3. Intermediate Level

### 3.1 Dynamic top-k

Fixed top-k is often suboptimal.

Example dynamic policy:
- If top score is very strong and score gap is large -> smaller k
- If scores are weak or close -> larger k

```python
def choose_dynamic_k(scores_desc):
    top1 = scores_desc[0]
    top2 = scores_desc[1] if len(scores_desc) > 1 else 0.0

    if top1 > 0.85 and (top1 - top2) > 0.08:
        return 3
    if top1 < 0.70:
        return 10
    return 5
```

### 3.2 Metadata filtering

Before reranking, filter by metadata:
- source type
- language
- department/team
- date range

Benefits:
- Better precision
- Lower latency
- Lower LLM token usage

### 3.3 Max Marginal Relevance (MMR)

MMR balances relevance and diversity.

$$
\text{MMR}(d) = \lambda \cdot \text{rel}(d, q) - (1-\lambda) \cdot \max_{s \in S}\text{sim}(d, s)
$$

Use when top results are too similar/redundant.

---

## 4. Expert Level

### 4.1 Two-stage retrieval with reranking

Recommended production pattern:
1. First-stage retriever: dense vector search (top-30 to top-100)
2. Second-stage reranker: cross-encoder model (pick top-5)

Why reranking works:
- Bi-encoder retrieval compares independently encoded vectors
- Cross-encoder jointly reads query + chunk, so relevance scoring is more accurate

### 4.2 Reranking example

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query, candidates, final_k=5):
    # candidates: list of dicts with "text"
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs)

    ranked = list(zip(scores, candidates))
    ranked.sort(reverse=True, key=lambda x: x[0])
    return [c for _, c in ranked[:final_k]]
```

### 4.3 Query expansion and rewrite

Improve retrieval before rerank:
- Rewrite ambiguous query into clearer search query
- Expand with synonyms/domain terms

Example:
- User query: "auth issue"
- Rewritten: "authentication token expiration and refresh failure"

### 4.4 Multi-query retrieval

Generate multiple search variants, retrieve separately, merge, dedupe, rerank.

Best for:
- broad or ambiguous questions
- long-tail enterprise queries

### 4.5 Latency-aware retrieval

Use latency budgets:
- Fast path: top-5 no rerank for simple queries
- Quality path: top-50 + rerank for hard queries

Trigger quality path when:
- low confidence scores
- user asks complex/multi-part question

---

## 5. Evaluation Metrics (Must-have)

Retrieval metrics:
- Recall@k
- Precision@k
- MRR
- nDCG@k

Generation quality metrics:
- Faithfulness (grounded in context)
- Answer relevance
- Citation accuracy

Business metrics:
- Resolution rate
- Response latency
- Token cost per query

---

## 6. Practical Tuning Workflow

1. Build baseline (k=5, no rerank)
2. Evaluate on 30-50 real queries
3. Sweep top-k values: 3, 5, 8, 12
4. Add threshold and metadata filters
5. Add reranking from top-30 to top-5
6. Compare quality gain vs latency/cost
7. Deploy best config with monitoring

---

## 7. Default Production Recipe

Good default setup:
1. Chunk size: 350-600 tokens, overlap 50-100
2. Dense retrieval: top-40
3. Metadata filtering: active
4. Rerank: cross-encoder -> top-6
5. Prompt: include citations/source IDs
6. Fallback: ask clarifying question if low confidence

---

## 8. Common Failures and Fixes

1. Failure: irrelevant context included
   Fix: higher threshold + rerank + metadata filters

2. Failure: misses critical chunk
   Fix: larger first-stage top-k + better chunking

3. Failure: repeated similar chunks
   Fix: MMR/diversity reranking

4. Failure: high latency
   Fix: ANN index + dynamic path + smaller rerank set

---

## 9. Quick Summary

- top-k controls recall/noise balance.
- reranking gives major precision gains.
- best systems use two-stage retrieval plus evaluation loops.
