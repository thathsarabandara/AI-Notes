# Vector Databases: Hybrid Search

## Table of Contents
1. [Introduction](#introduction)
2. [Why Hybrid Search](#why-hybrid)
3. [Hybrid Search Approaches](#approaches)
4. [Vector + Keyword Search](#vector-keyword)
5. [Implementation Strategies](#implementation)
6. [Ranking & Fusion](#ranking-fusion)
7. [Performance Optimization](#performance)
8. [Real-world Examples](#real-world)

---

## Introduction

### The Limitation of Pure Vector Search
```
Query: "best machine learning frameworks 2024"

Pure Vector Search:
- Finds semantically similar documents ✓
- But might miss exact keyword matches ✗
- Example: Document mentioning "PyTorch" exactly might rank lower
  if semantically it's discussing "neural network libraries"
```

### The Limitation of Pure Keyword Search
```
Query: "best machine learning frameworks 2024"

Pure Keyword Search (traditional SQL):
- Finds exact keyword matches ✓
- But misses semantic relevance ✗
- Example: Document about "deep learning" might not match
  even though semantically related

Results: Not relevant to the actual intent ✗
```

### Hybrid Search: Best of Both Worlds
```
Query: "best machine learning frameworks 2024"

Hybrid Search:
Step 1: Vector search → Find semantically similar docs
Step 2: Keyword search → Find exact keyword matches
Step 3: Combine & rank results

Result: Relevant AND semantically meaningful ✓✓
```

---

## Why Hybrid Search

### Real-world Problems Solved

#### Problem 1: Entity Specificity
```
Query: "Apple iPhone 15"

Pure Vector Search:
- Returns docs about "apples" (fruit)
- Returns docs about "phones" generically
- May miss specific "Apple iPhone 15" mentions

Hybrid Search:
- Keyword finds exact "iPhone 15" mentions
- Vector finds related phone reviews
- Combined: Exact product + semantically similar content
```

#### Problem 2: Recent Information
```
Query: "COVID-19 updates 2024"

Pure Vector Search:
- Semantically similar docs ranked high
- Recent docs might have lower scores

Hybrid Search:
- Keyword ensures "2024" is present
- Vector ensures relevance
- Combined: Recent AND relevant
```

#### Problem 3: Domain Terminology
```
Query: "BERT transformer model"

Pure Vector Search:
- Generic semantic similarity
- Might miss specialized ML terminology

Hybrid Search:
- Keyword "BERT" ensures technical accuracy
- Vector finds related model discussions
- Combined: Technically accurate + semantically rich
```

#### Problem 4: False Positives
```
Query: "Python programming"

Pure Vector Search:
- Docs about snakes (Python animals) score high!
- False positives from semantic similarity

Hybrid Search:
- Keyword "programming" filters out snake docs
- Vector confirms technical relevance
- Combined: No false positives
```

### When to Use Hybrid Search

| Scenario | Vector | Keyword | Hybrid |
|----------|--------|---------|--------|
| General similarity | ✓ | ✗ | ✓ |
| Exact entity match | ✗ | ✓ | ✓ |
| Technical search | ✗ | ✓ | ✓ |
| Domain-specific | ✗ | ✓ | ✓ |
| Natural language | ✓ | ✗ | ✓ |
| Mixed requirements | ✓ | ✓ | ✓✓ |

---

## Hybrid Search Approaches

### Approach 1: Separate Searches + Merge
```
Simplest approach:

┌────────────────────────────────┐
│     Input Query                 │
├────────────────────────────────┤
│           ↓                     │
├───────────────┬─────────────────┤
│               │                 │
▼               ▼                 ▼
Vector        Keyword         Re-ranking
Search        Search          (combine)
  ↓              ↓               ↓
Top-K         Top-K          Fused
Results       Results        Results
└────────────────────────────────┘
```

**Process:**
```python
# Step 1: Vector search
vector_results = vector_db.search(query_embedding, k=50)

# Step 2: Keyword search
keyword_results = keyword_db.search(query_text, k=50)

# Step 3: Merge & rank
combined = merge_and_rank(vector_results, keyword_results)

# Return top-10
return combined[:10]
```

### Approach 2: Keyword Filter + Vector Search
```
Keyword filter first, then vector search:

Query → Keyword Filter → Candidate Set → Vector Search → Results

Benefits:
- Faster: Fewer vectors to search
- Accurate: Guaranteed keyword match

Example:
Query: "machine learning papers 2023"
Keyword Filter: WHERE year = 2023 AND category = "paper"
Vector Search: Find similar to query embedding in filtered set
```

### Approach 3: Vector Search with Keyword Reranking
```
Vector search first, rerank with keywords:

Query → Vector Search (k=100) → Keyword Reranking → Top-10

Benefits:
- Semantic relevance primary
- Keyword ensures final results are keyword-relevant
- Trade-off: miss some keyword-only matches

Example:
Query: "best Python libraries"
Vector Search: Find semantically similar docs (100 candidates)
Keyword Reranking: Boost docs containing "Python" or "library"
Result: Top-10 that are semantically relevant + keyword-aware
```

---

## Vector + Keyword Search

### Implementation Pattern

#### Step 1: Parse Query
```python
def parse_query(query_text):
    """Extract keywords and generate embedding"""
    
    # Extract keywords (important terms)
    keywords = extract_keywords(query_text)  # ["machine", "learning"]
    
    # Generate embedding
    embedding = embedding_model.embed(query_text)
    
    return keywords, embedding
```

#### Step 2: Execute Both Searches
```python
def hybrid_search(query_text, db, k=10):
    keywords, embedding = parse_query(query_text)
    
    # Search 1: Vector search
    vector_results = db.vector_search(embedding, k=50)
    
    # Search 2: Keyword search
    keyword_results = db.keyword_search(keywords, k=50)
    
    return vector_results, keyword_results
```

#### Step 3: Rank & Combine
```python
def rank_and_combine(vector_results, keyword_results, k=10):
    """Rank by combined scores"""
    
    combined_scores = {}
    
    # Vector scores
    for idx, score in enumerate(vector_results):
        combined_scores[score.id] = {
            'vector_score': 1.0 - (idx / 50),  # Normalize 1.0-0.0
            'keyword_score': 0.0
        }
    
    # Keyword scores (boost if in keyword results)
    for idx, match in enumerate(keyword_results):
        if match.id not in combined_scores:
            combined_scores[match.id] = {
                'vector_score': 0.0,
                'keyword_score': 1.0 - (idx / 50)
            }
        else:
            combined_scores[match.id]['keyword_score'] = 1.0 - (idx / 50)
    
    # Calculate final score (weighted combination)
    final_scores = {}
    for doc_id, scores in combined_scores.items():
        # 60% vector, 40% keyword (tunable)
        final_scores[doc_id] = (
            0.6 * scores['vector_score'] +
            0.4 * scores['keyword_score']
        )
    
    # Sort and return top-k
    ranked = sorted(final_scores.items(), 
                   key=lambda x: x[1], 
                   reverse=True)
    
    return [doc_id for doc_id, _ in ranked[:k]]
```

### Practical Example: Document Search
```python
class HybridSearchEngine:
    def __init__(self, vector_db, keyword_db):
        self.vector_db = vector_db
        self.keyword_db = keyword_db
        self.embedding_model = load_embedding_model()
    
    def search(self, query, k=10):
        # Parse query
        keywords = extract_keywords(query)
        embedding = self.embedding_model.embed(query)
        
        # Execute both searches
        vector_results = self.vector_db.query(embedding, top_k=50)
        keyword_results = self.keyword_db.bm25_search(
            keywords, 
            top_k=50
        )
        
        # Combine with weighted ranking
        final_results = self._rank_and_combine(
            vector_results,
            keyword_results,
            vector_weight=0.6,
            keyword_weight=0.4,
            k=k
        )
        
        return final_results
    
    def _rank_and_combine(self, vector_res, keyword_res, 
                         vector_weight, keyword_weight, k):
        """Combine results with weighted scores"""
        scores = {}
        
        for i, result in enumerate(vector_res):
            score = (1 - i/50) * vector_weight
            scores[result.id] = scores.get(result.id, 0) + score
        
        for i, result in enumerate(keyword_res):
            score = (1 - i/50) * keyword_weight
            scores[result.id] = scores.get(result.id, 0) + score
        
        ranked = sorted(scores.items(), 
                       key=lambda x: x[1], 
                       reverse=True)
        
        return [doc_id for doc_id, _ in ranked[:k]]

# Usage
engine = HybridSearchEngine(vector_db, keyword_db)
results = engine.search("best machine learning frameworks", k=10)
```

---

## Implementation Strategies

### Strategy 1: Single Database with Hybrid Support
```
Databases with built-in hybrid:
- Weaviate (vector + keyword together)
- Elasticsearch (keyword + vector plugin)
- Pinecone (vector + metadata keyword filter)

Advantage: Single query, simple
Disadvantage: Not optimized for both equally
```

### Strategy 2: Dual Database System
```
Vector DB + Keyword DB:
- Vector DB (Pinecone, Weaviate)
- Keyword DB (Elasticsearch, PostgreSQL)

Advantage: Each optimized for its use case
Disadvantage: Complexity, consistency needed
```

### Strategy 3: Approximate Keyword Search
```
BM25 Algorithm for keyword search:
- Well-established for text search
- Probabilistic relevance model
- Works well for keyword ranking

Implementation:
```python
from rank_bm25 import BM25Okapi

corpus = ["doc1 text", "doc2 text", ...]
bm25 = BM25Okapi(corpus)
scores = bm25.get_scores(query_tokens)
```

### Strategy 4: Multi-stage Ranking
```
Stage 1: Candidate generation
  - Combine vector search (broad) + keyword search (specific)
  
Stage 2: Fine-grained ranking
  - Use cross-encoder model
  - Re-score candidates
  
Stage 3: Final ranking
  - Add business logic
  - Personalization
  - Freshness boost
```

---

## Ranking & Fusion

### Weighted Score Fusion
```
Final Score = α × Vector_Score + β × Keyword_Score

α + β = 1.0 (normalized weights)

Common configurations:
- Balanced: α=0.5, β=0.5 (equal importance)
- Vector-first: α=0.7, β=0.3 (semantic priority)
- Keyword-first: α=0.3, β=0.7 (exact match priority)
- Vector-only: α=1.0, β=0.0 (no keyword boost)
```

### Multiplicative Fusion
```
Final Score = Vector_Score × Keyword_Score

Better when: Both scores should be present
Example: "Document should rank high ONLY if 
          both semantically similar AND keyword match"
```

### Rank-based Fusion (Reciprocal Rank Fusion)
```
RRF(d) = 1/(k + rank_vector(d)) + 1/(k + rank_keyword(d))

k = constant (usually 60)

Advantage: Works with heterogeneous ranking systems
Disadvantage: Ignores actual similarity scores
```

### Max Score Fusion
```
Final Score = max(Vector_Score, Keyword_Score)

Use case: Document is good if either score is good
Example: "Find docs that are either semantically similar 
          OR have exact keyword matches"
```

### Comparison of Fusion Methods

```
Method          │ Pros                      │ Cons
────────────────┼───────────────────────────┼──────────────
Weighted Sum    │ Simple, tunable           │ Sensitive to scale
Multiplicative  │ Requires both             │ Harsh penalty
RRF             │ Scale-independent         │ Loses score info
Max             │ Forgiving                 │ May dilute quality
Cross-Encoder   │ Accurate, learned         │ Expensive
```

---

## Performance Optimization

### 1. Query Time Optimization
```
# Slow: Run both searches serially
start = time.time()
vector_results = vector_search(query)    # 50ms
keyword_results = keyword_search(query)  # 50ms
total = time.time() - start              # ~100ms

# Fast: Run both searches in parallel
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor() as executor:
    f1 = executor.submit(vector_search, query)
    f2 = executor.submit(keyword_search, query)
    
    vector_results = f1.result()
    keyword_results = f2.result()
    total ~= 50ms (faster!)
```

### 2. Result Caching
```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_hybrid_search(query, k=10):
    return hybrid_search(query, k)

# Cache hit: < 1ms
# Cache miss: ~100ms
# Good for repeated queries
```

### 3. Pre-computed Keyword Index
```
Build once:
- BM25 index from all documents
- Pre-compute term weights
- Store inverted index

At search time:
- Just look up pre-computed scores
- Much faster than on-the-fly computation
```

### 4. Reduce Candidate Set
```python
# Don't merge 100 + 100 results
# Merge top-k only

vector_results = vector_db.search(k=20)    # Not 100
keyword_results = keyword_db.search(k=20)  # Not 100
# Merge 20+20=40 candidates, pick top-10

# Faster and often better quality
```

### 5. Async Execution
```python
async def hybrid_search_async(query):
    """Async version for web applications"""
    
    # Both searches happen in parallel
    vector_task = asyncio.create_task(vector_search(query))
    keyword_task = asyncio.create_task(keyword_search(query))
    
    vector_results = await vector_task
    keyword_results = await keyword_task
    
    return rank_and_combine(vector_results, keyword_results)
```

---

## Real-world Examples

### Example 1: E-commerce Search
```python
class EcommerceHybridSearch:
    def search(self, query, user_filters=None):
        """
        User searches: "red summer dresses under $50"
        
        Process:
        1. Extract keywords: ["red", "summer", "dresses"]
        2. Vector search: Find visually similar products
        3. Keyword filter: Ensure keywords present, price < $50
        4. Rank: Combined relevance score
        """
        
        # Parse
        keywords = extract_keywords(query)  # red, summer, dresses
        embedding = embed(query)
        
        # Filters from price/category mentioned in query
        filters = parse_filters(query)  # {"price": {"$lt": 50}}
        
        # Vector search (semantic similarity)
        vector_results = vector_db.query(
            embedding,
            filter=filters,
            k=50
        )
        
        # Keyword search (exact matches)
        keyword_results = keyword_db.search(
            keywords,
            filter=filters,
            k=50
        )
        
        # Combine
        final = self.combine_results(
            vector_results,
            keyword_results,
            vector_weight=0.5,
            keyword_weight=0.5,
            k=10
        )
        
        return final
```

### Example 2: Medical Research Literature Search
```python
class MedicalLiteratureSearch:
    def search(self, query):
        """
        Researcher searches: "COVID-19 vaccine efficacy studies 2023-2024"
        
        Challenge: Need exact terminology + semantic relevance
        Solution: Hybrid search
        """
        
        keywords, embedding = parse_query(query)
        
        # Medical terminology matters (keyword search important)
        vector_results = vector_db.query(embedding, k=50)
        
        # Exact matches for disease/treatment/year
        keyword_results = keyword_db.search(keywords, k=50)
        
        # Combine with more weight on keywords (medical precision)
        final = combine_results(
            vector_results,
            keyword_results,
            vector_weight=0.4,      # Less weight
            keyword_weight=0.6,     # More weight (precision matters)
            k=10
        )
        
        return final
```

### Example 3: Stack Overflow Code Search
```python
class CodeSearchEngine:
    def search(self, query):
        """
        Developer searches: "how to handle async errors in Python"
        
        Challenge: Must find both:
        - Semantically similar questions
        - Exact terminology ("async", "Python")
        """
        
        keywords, embedding = parse_query(query)
        
        # Vector: Similar problems/solutions
        vector_results = vector_db.query(embedding, k=50)
        
        # Keyword: Exact tech terms
        keyword_results = keyword_db.search(keywords, k=50)
        
        # Balanced combination
        final = combine_results(
            vector_results,
            keyword_results,
            vector_weight=0.5,
            keyword_weight=0.5,
            k=10
        )
        
        return final
```

---

## Key Takeaways

1. **Hybrid** = Vector (semantic) + Keyword (exact)
2. **Solves**: False positives, entity specificity, domain terminology
3. **Approaches**: Separate searches, keyword filter, re-ranking
4. **Fusion**: Weighted scores, RRF, max score
5. **Performance**: Parallel execution, caching, candidate reduction
6. **Tuning**: Adjust weights for your domain
7. **Real-world**: E-commerce, research, code search all benefit

---

## Next Steps
- Implement with Weaviate, Pinecone, or Elasticsearch
- Build your own hybrid search engine
- Study production implementations
