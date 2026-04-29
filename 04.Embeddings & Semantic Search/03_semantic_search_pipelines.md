# Semantic Search Pipelines

## Table of Contents
1. [Overview of Semantic Search](#overview-of-semantic-search)
2. [The Pipeline Architecture](#the-pipeline-architecture)
3. [Indexing: Preparing the Knowledge Base](#indexing-preparing-the-knowledge-base)
4. [Retrieval: Finding Candidates](#retrieval-finding-candidates)
5. [Re-ranking: Refining Results](#re-ranking-refining-results)
6. [Vector Databases (The Engine)](#vector-databases-the-engine)
7. [Advanced Pipeline Techniques](#advanced-pipeline-techniques)
8. [Evaluation Metrics](#evaluation-metrics)

---

## Overview of Semantic Search

### What is it?
Unlike keyword search (lexical search) which looks for exact word matches, **Semantic Search** understands the intent and contextual meaning of the query.

**Example:**
- **Keyword Search:** Query "cold beverage" might not find "iced tea".
- **Semantic Search:** Understands "iced tea" is a "cold beverage".

### Why Pipelines?
A simple dot product between a query and 10 million documents is too slow. A pipeline breaks this down into manageable, efficient steps.

---

## The Pipeline Architecture

A standard semantic search pipeline follows the **Retrieve & Re-rank** pattern:

```mermaid
graph LR
    Query[User Query] --> Encoder[Embedding Model]
    Encoder --> Vector[Query Vector]
    Vector --> Retriever[Retriever / Vector DB]
    DB[(Vector Database)] -.-> Retriever
    Retriever --> Candidates[Top-K Candidates]
    Candidates --> Ranker[Cross-Encoder / Re-ranker]
    Ranker --> Results[Final Ranked Results]
```

---

## Indexing: Preparing the Knowledge Base

Before searching, you must transform your documents into a searchable index.

### 1. Pre-processing & Chunking
Long documents must be split into smaller "chunks" because:
- Embedding models have token limits (e.g., 512 tokens).
- Chunks provide more granular search results.

**Chunking Strategies:**
- **Fixed-size:** Split every 500 characters.
- **Semantic:** Split at paragraph/section boundaries.
- **Overlapping:** Include 50 tokens from the previous chunk to maintain context.

### 2. Embedding Generation
Pass every chunk through an embedding model (like `all-MiniLM-L6-v2`) to get vectors.

### 3. Vector Storage
Store the vectors in a specialized data structure (Vector Index) for fast retrieval.

---

## Retrieval: Finding Candidates

This is the "First Stage" of search. The goal is to find the top 50–100 most relevant documents from millions in milliseconds.

### Dense Retrieval (Vector Search)
Uses Approximate Nearest Neighbors (ANN) to find similar vectors.
- **Algorithms:** HNSW (Hierarchical Navigable Small World), IVF (Inverted File Index).
- **Pros:** Captures semantics, handles synonyms.

### Hybrid Search (Dense + Sparse)
Combines Vector Search with Traditional Keyword Search (BM25).
- **Formula:** `Score = α * Vector_Score + (1-α) * Keyword_Score`
- **Why?** Keywords are still better for specific product IDs, names, or rare technical terms.

---

## Re-ranking: Refining Results

The "Second Stage". Since we only have ~100 candidates now, we can use much more expensive models.

### Bi-Encoders vs. Cross-Encoders

| Feature | Bi-Encoder (Retriever) | Cross-Encoder (Re-ranker) |
| :--- | :--- | :--- |
| **Input** | Encodes Query and Doc separately | Encodes Query and Doc **together** |
| **Speed** | ⚡ Extremely Fast (Pre-computed) | 🐌 Slow (Compute at query time) |
| **Accuracy**| ⭐⭐⭐ Good | ⭐⭐⭐⭐⭐ Best |
| **Use Case** | Searching millions of docs | Scoring the top 50 results |

**Why Cross-Encoders are better:** They can attend to interactions between query words and document words simultaneously.

---

## Vector Databases (The Engine)

You don't usually implement the search math yourself. You use a Vector DB.

### Popular Options
1. **ChromaDB / LanceDB:** Lightweight, open-source, great for local/Python projects.
2. **Pinecone:** Managed, serverless, scales to billions of vectors.
3. **Weaviate / Qdrant:** Feature-rich, supports hybrid search and complex filtering.
4. **FAISS (Meta):** A library (not a full DB) for high-performance vector similarity search.

### Key DB Features
- **Metadata Filtering:** "Find similar documents *where category = 'sports'*".
- **Persistence:** Saving the index to disk.
- **CRUD Operations:** Adding/Updating/Deleting documents without rebuilding the whole index.

---

## Advanced Pipeline Techniques

### 1. Query Expansion (HyDE)
**Hypothetical Document Embeddings:**
1. Use an LLM to generate a "fake" answer to the user's query.
2. Use the *embedding of the fake answer* to search the DB.
3. **Result:** Much better retrieval because answer-to-answer similarity is often higher than question-to-answer similarity.

### 2. Self-Querying
Use an LLM to extract filters from the query.
- **Query:** "Show me horror movies from the 90s."
- **LLM Output:** `{"filter": {"genre": "horror", "year": {"$lt": 2000, "$gte": 1990}}, "search_query": "scary movies"}`

---

## Evaluation Metrics

How do you know if your search is good?

1. **Precision@K:** Percentage of relevant results in the top K.
2. **Recall@K:** Percentage of all possible relevant results found in the top K.
3. **MRR (Mean Reciprocal Rank):** How high up the first relevant result appears.
4. **NDCG (Normalized Discounted Cumulative Gain):** Rewards relevant results appearing higher in the list.

---

## Practical Code: Simple Search Pipeline

```python
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

# 1. Setup Models
bi_encoder = SentenceTransformer('multi-qa-MiniLM-L6-dot-v1')
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# 2. Our "Database"
documents = [
    "The capital of France is Paris.",
    "The Eiffel Tower is located in Paris.",
    "London is the capital of the UK.",
    "Paris is a beautiful city in Europe.",
    "The Louvre is a famous museum in Paris."
]
doc_embeddings = bi_encoder.encode(documents)

def search(query, top_k=3):
    # --- Step 1: Retrieval (Bi-Encoder) ---
    query_emb = bi_encoder.encode(query)
    # Simple dot product for retrieval
    scores = np.dot(doc_embeddings, query_emb)
    top_indices = np.argsort(scores)[::-1][:10] # Get top 10 candidates
    
    candidates = [documents[i] for i in top_indices]
    
    # --- Step 2: Re-ranking (Cross-Encoder) ---
    # Score pairs of (query, doc)
    pairs = [[query, doc] for doc in candidates]
    cross_scores = cross_encoder.predict(pairs)
    
    # Sort by cross-encoder score
    ranked_indices = np.argsort(cross_scores)[::-1]
    final_results = [candidates[i] for i in ranked_indices[:top_k]]
    
    return final_results

# Example Run
print(search("Tell me about the capital of France"))
```

---

## Resources
- [Pinecone Learning Center](https://www.pinecone.io/learn/)
- [SBERT.net Semantic Search Guide](https://www.sbert.net/examples/applications/semantic-search/README.html)
- [Weaviate Blog on Hybrid Search](https://weaviate.io/blog/hybrid-search-explained)
