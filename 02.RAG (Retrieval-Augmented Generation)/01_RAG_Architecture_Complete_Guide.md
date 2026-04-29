# RAG (Retrieval-Augmented Generation) - Complete Architecture Guide

## Table of Contents
1. [What is RAG?](#what-is-rag)
2. [Why RAG Matters](#why-rag-matters)
3. [RAG Architecture Pipeline](#rag-architecture-pipeline)
4. [Beginner Level](#beginner-level)
5. [Intermediate Level](#intermediate-level)
6. [Expert Level](#expert-level)

---

## What is RAG?

**RAG = Retrieval-Augmented Generation**

RAG is a technique that combines information retrieval with language model generation. Instead of relying solely on a language model's pre-trained knowledge, RAG:
1. **Retrieves** relevant documents/information from a knowledge base
2. **Augments** the LLM prompt with this retrieved context
3. **Generates** answers based on both the retrieved context and the LLM's capabilities

### Simple Analogy
Imagine a student taking an exam:
- **Without RAG**: The student relies only on memorized knowledge (LLM's pre-training)
- **With RAG**: The student can look up relevant reference materials before answering (retrieval), then uses both memory and references to write a better answer (generation)

---

## Why RAG Matters

### Problems RAG Solves

| Problem | Without RAG | With RAG |
|---------|-----------|----------|
| **Outdated Information** | Model may use old training data | Always uses latest documents |
| **Hallucinations** | Model makes up facts | Facts grounded in retrieved documents |
| **Domain-Specific Knowledge** | General knowledge only | Can use specialized documents |
| **Cost** | Needs expensive fine-tuning | Works with cheaper APIs |
| **Traceability** | Hard to verify sources | Can show which documents were used |

### Real-World Use Cases
- **Customer Support**: Search knowledge base → Generate personalized response
- **Legal Research**: Search case law database → Generate legal analysis
- **Medical Q&A**: Search medical papers → Generate evidence-based answers
- **Enterprise Search**: Search internal docs → Generate summaries
- **Code Analysis**: Search codebase → Generate documentation

---

## RAG Architecture Pipeline

### The Complete Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    RAG PIPELINE                             │
└─────────────────────────────────────────────────────────────┘

OFFLINE (Preparation Phase)
├─ Ingestion: Raw documents collected
├─ Chunking: Split into manageable pieces
├─ Embedding: Convert chunks to vectors
└─ Storage: Store in vector database

ONLINE (Query Phase)
├─ User Query
├─ Embed Query: Convert query to same vector space
├─ Retrieval: Find similar chunks (using similarity search)
├─ Reranking (optional): Score and reorder results
├─ Prompt Building: Create context + query
├─ LLM Generation: Generate answer
└─ Return: Response to user
```

### Data Flow Example

```
Document: "Paris is the capital of France with 2.1 million people."

OFFLINE:
1. Ingestion → Raw text captured
2. Chunking → ["Paris is the capital of France", "France has 2.1 million people"]
3. Embedding → [vector1, vector2]
4. Storage → Vector DB with metadata

ONLINE:
1. Query: "What is France's capital?"
2. Query Embedding → query_vector
3. Similarity Search → Find closest vectors
4. Retrieve → "Paris is the capital of France"
5. Prompt: "Context: Paris is the capital of France. Question: What is France's capital?"
6. LLM Output: "Paris"
```

---

## Beginner Level

### 1. Understanding the Core Concepts

#### Ingestion
**Definition**: The process of collecting and loading documents into your system.

```python
# Beginner Example: Simple text loading
documents = [
    "Python is a programming language.",
    "Python was created by Guido van Rossum.",
    "Python is popular for data science."
]
```

**Key Points**:
- Can be from files (PDF, TXT, DOCX), databases, APIs
- Preprocessing: Remove duplicates, clean formatting
- Sources: text files, web pages, databases, APIs

#### Chunking
**Definition**: Breaking large documents into smaller pieces that fit LLM context windows.

```python
# Beginner: Fixed-size chunking
def simple_chunk(text, chunk_size=100):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

# Example
text = "Python is a programming language. Python was created by Guido van Rossum. Python is popular for data science."
chunks = simple_chunk(text, chunk_size=50)
# Result: ["Python is a programming language. P", "ython was created by Guido van Rossum", ...]
```

**Why Chunking Matters**:
- LLMs have context limits (e.g., 4k, 8k, 128k tokens)
- Embedding models work better with moderate-length text
- Improves retrieval precision (smaller, focused chunks)

#### Embedding
**Definition**: Converting text into numerical vectors that capture semantic meaning.

```python
# Beginner: Understanding embeddings
# Instead of: "Paris" (text)
# We have:   [0.2, -0.5, 0.8, 0.1, ...] (numbers in vector space)

# Key insight: Similar texts → Similar embeddings
# "Paris is beautiful" and "Paris is lovely" → Close to each other
# "Paris" and "Tokyo" → Closer than "Paris" and "Banana"
```

**Simple Analogy**:
- Text: "red car" → Embedding: [0.9, 0.1, 0.05] (high red, low blue, low green)
- Text: "red apple" → Embedding: [0.85, 0.1, 0.08] (similar to red car)
- Text: "blue car" → Embedding: [0.1, 0.9, 0.05] (different from red car)

#### Similarity Search
**Definition**: Finding documents most similar to a query.

```python
# Beginner: Similarity comparison (Cosine Similarity)
import math

def cosine_similarity(v1, v2):
    """Compare two vectors (0 = different, 1 = same)"""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    mag_v1 = math.sqrt(sum(a**2 for a in v1))
    mag_v2 = math.sqrt(sum(b**2 for b in v2))
    return dot_product / (mag_v1 * mag_v2)

# Example
embedding_paris = [0.8, 0.1, 0.05]
embedding_france = [0.7, 0.2, 0.08]
embedding_banana = [0.1, 0.9, 0.2]

print(cosine_similarity(embedding_paris, embedding_france))  # High (~0.98)
print(cosine_similarity(embedding_paris, embedding_banana))  # Low (~0.25)
```

#### Retrieval
**Definition**: Using similarity search to find top-k most relevant documents.

```python
# Beginner: Simple top-k retrieval
query_embedding = [0.75, 0.15, 0.06]
document_embeddings = [
    ([0.8, 0.1, 0.05], "Paris is the capital of France"),
    ([0.1, 0.9, 0.2], "Bananas are yellow fruit"),
    ([0.7, 0.2, 0.08], "France is in Europe"),
]

# Score each document
scores = []
for emb, text in document_embeddings:
    score = cosine_similarity(query_embedding, emb)
    scores.append((score, text))

# Sort by score and get top-3
top_3 = sorted(scores, reverse=True)[:3]
```

#### Generation
**Definition**: Using retrieved context to generate better answers.

```python
# Beginner: Prompt building with context
query = "What is the capital of France?"
retrieved_context = "Paris is the capital of France with 2.1 million people."

prompt = f"""
You are a helpful assistant. Use the context to answer the question.

Context: {retrieved_context}

Question: {query}

Answer:
"""

# Send to LLM → Better answer with grounded information
```

### 2. Beginner Workflow

```
Input Document → Chunk (e.g., 256 tokens) → Embed (e.g., 1536 dim) 
                                                    ↓
                                            Store in Vector DB
                                                    ↓
User Query → Embed → Search similar → Retrieve top-5 → Build prompt → LLM → Answer
```

---

## Intermediate Level

### 1. Advanced Chunking Strategies

#### Sentence-Based Chunking
```python
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize

def sentence_chunk(text, sentences_per_chunk=3):
    """Split by sentences, group into chunks"""
    sentences = sent_tokenize(text)
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        chunk = " ".join(sentences[i:i+sentences_per_chunk])
        chunks.append(chunk)
    return chunks

# Better than fixed-size: respects sentence boundaries
```

#### Overlapping Chunks
```python
def overlapping_chunks(text, chunk_size=256, overlap=50):
    """Create chunks with overlap to preserve context"""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i+chunk_size]
        if len(chunk) > 0:
            chunks.append(chunk)
    return chunks

# Example:
# Chunk 1: [0:256]      "...text..."
# Chunk 2: [206:462]    "...text..."  (overlap: 50 chars)
# Chunk 3: [412:668]    "...text..."  (overlap: 50 chars)
```

**When to use overlap**:
- Important information might be split across chunk boundary
- Overlap helps preserve context without duplicating too much

#### Recursive Chunking
```python
def recursive_chunk(text, max_chunk_size=1000, 
                   separators=["\n\n", "\n", ". ", " "]):
    """Split recursively with different separators"""
    chunks = []
    
    def split_text(text, separators):
        if len(text) <= max_chunk_size:
            return [text]
        
        # Try first separator
        separator = separators[0]
        if separator in text:
            parts = text.split(separator)
            good_chunks = []
            current = ""
            
            for part in parts:
                if len(current) + len(part) <= max_chunk_size:
                    current += separator + part if current else part
                else:
                    if current:
                        good_chunks.append(current)
                    current = part
            
            if current:
                good_chunks.append(current)
            return good_chunks
        
        # Try next separator
        elif len(separators) > 1:
            return split_text(text, separators[1:])
        else:
            # Last resort: fixed size
            return [text[i:i+max_chunk_size] 
                   for i in range(0, len(text), max_chunk_size)]
    
    return split_text(text, separators)

# Better: respects document structure (paragraphs > sentences > words)
```

### 2. Embedding Models

#### Open-Source Options
```python
# Option 1: Sentence Transformers (Local, Fast)
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')  # 22 MB
embeddings = model.encode("Paris is beautiful")
print(embeddings.shape)  # (384,)

# Option 2: Larger model, better quality
model = SentenceTransformer('all-mpnet-base-v2')  # 430 MB
embeddings = model.encode("Paris is beautiful")
print(embeddings.shape)  # (768,)
```

#### API-Based Options
```python
from openai import OpenAI

client = OpenAI()

response = client.embeddings.create(
    model="text-embedding-3-small",  # Cost-effective
    input="Paris is beautiful"
)
embedding = response.data[0].embedding
print(len(embedding))  # 1536 dimensions
```

#### Key Metrics for Embeddings
- **Dimension**: 384 (small), 768 (medium), 1536 (large)
- **Speed**: Small models faster but lower quality
- **Cost**: Open-source free but need GPU; API models priced per token
- **Domain-Specific**: Legal models, medical models exist

### 3. Advanced Similarity Search

#### Beyond Basic Cosine Similarity
```python
# Euclidean Distance (L2 norm)
def euclidean_distance(v1, v2):
    return math.sqrt(sum((a-b)**2 for a, b in zip(v1, v2)))

# Manhattan Distance (L1 norm)
def manhattan_distance(v1, v2):
    return sum(abs(a-b) for a, b in zip(v1, v2))

# Dot Product (Fast with normalized vectors)
def dot_product(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))
```

#### Top-K Retrieval with Filtering
```python
def retrieve_with_filtering(query_embedding, documents, 
                           similarity_threshold=0.5, top_k=5,
                           filter_fn=None):
    """Retrieve with filtering and threshold"""
    scores = []
    
    for doc in documents:
        if filter_fn and not filter_fn(doc):
            continue
        
        similarity = cosine_similarity(query_embedding, doc['embedding'])
        
        if similarity >= similarity_threshold:
            scores.append((similarity, doc))
    
    # Sort and get top-k
    top_results = sorted(scores, reverse=True)[:top_k]
    return [(text, score) for score, text in top_results]

# Example usage
def is_recent(doc):
    return doc['date'] > '2024-01-01'

results = retrieve_with_filtering(
    query_vec, 
    documents, 
    similarity_threshold=0.6,
    filter_fn=is_recent
)
```

### 4. Vector Database Options

```python
# 1. Faiss (Local, Fast)
import faiss
index = faiss.IndexFlatL2(768)  # L2 distance, 768 dimensions
index.add(embeddings)  # Add vectors
distances, indices = index.search(query_embedding, k=5)

# 2. Pinecone (Cloud, Managed)
from pinecone import Pinecone
pc = Pinecone(api_key="xxx")
index = pc.Index("my-index")
results = index.query(vector=query_vec, top_k=5)

# 3. Chroma (Python, Simple)
import chromadb
client = chromadb.Client()
collection = client.create_collection(name="docs")
collection.add(ids=["1"], embeddings=[emb], documents=["text"])
results = collection.query(query_embeddings=[query_emb], n_results=5)

# 4. Weaviate (Open-source, GraphQL)
import weaviate
client = weaviate.Client("http://localhost:8080")
```

### 5. Intermediate RAG Flow

```
┌─────────────────────────────────────────────┐
│ Ingestion Phase (Offline)                   │
├─────────────────────────────────────────────┤
│ 1. Load diverse sources (PDF, web, DB)      │
│ 2. Clean & preprocess                       │
│ 3. Recursive chunking (256-512 tokens)      │
│ 4. Embed with sentence-transformers         │
│ 5. Store in Faiss/Pinecone with metadata    │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│ Query Phase (Online)                        │
├─────────────────────────────────────────────┤
│ 1. Embed query (same model as chunks)       │
│ 2. Search top-20 candidates                 │
│ 3. Filter by metadata (date, category)      │
│ 4. Rerank with cross-encoder                │
│ 5. Take top-5 for prompt                    │
│ 6. Build context + query → prompt           │
│ 7. LLM generates with RAG context           │
└─────────────────────────────────────────────┘
```

---

## Expert Level

### 1. Query Expansion & Optimization

#### Query Expansion
```python
def expand_query(query, llm_client):
    """Generate alternative phrasings of the same query"""
    prompt = f"""Generate 3 alternative ways to phrase this question:
    Original: {query}
    
    Alternatives:
    """
    
    response = llm_client.completions.create(
        model="gpt-3.5-turbo",
        prompt=prompt,
        max_tokens=100
    )
    
    alternatives = response.choices[0].text.strip().split('\n')
    return [query] + alternatives

# Now retrieve for all versions and combine results
queries = expand_query("What are transformer architectures?", client)
all_results = []
for q in queries:
    all_results.extend(retrieve(q, embedding_model, vector_db))
```

#### Query Rewriting
```python
def rewrite_complex_query(query, llm_client):
    """Rewrite vague queries to be more specific"""
    prompt = f"""Rewrite this question to be more specific and searchable:
    Question: {query}
    
    Rewritten:
    """
    
    response = llm_client.completions.create(
        model="gpt-3.5-turbo",
        prompt=prompt,
        max_tokens=50
    )
    
    return response.choices[0].text.strip()

# Example
# Input: "Tell me about machine learning"
# Output: "What are the fundamentals of machine learning algorithms and their applications?"
```

### 2. Advanced Reranking

#### Cross-Encoder Reranking
```python
from sentence_transformers import CrossEncoder

# Load reranker model
reranker = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')

def rerank_results(query, retrieved_docs, top_k=5):
    """Rerank using cross-encoder (slower but more accurate)"""
    pairs = [[query, doc['text']] for doc in retrieved_docs]
    scores = reranker.predict(pairs)
    
    # Sort by rerank scores
    ranked = sorted(zip(scores, retrieved_docs), 
                   reverse=True, key=lambda x: x[0])
    
    return ranked[:top_k]

# Why cross-encoder?
# Bi-encoder (retrieval): Encodes query and docs separately (Fast)
# Cross-encoder (reranking): Jointly encodes query+doc (Slower, more accurate)
```

#### Diversity-Aware Reranking
```python
def rerank_with_diversity(query, retrieved_docs, 
                         top_k=5, diversity_weight=0.3):
    """Rerank considering diversity of results"""
    selected = []
    remaining = list(retrieved_docs)
    
    # Select highest scoring first
    top = max(remaining, key=lambda x: x['score'])
    selected.append(top)
    remaining.remove(top)
    
    # Select diverse results
    for _ in range(top_k - 1):
        best_doc = None
        best_score = -float('inf')
        
        for doc in remaining:
            # Score: relevance - diversity_penalty
            relevance_score = doc['score']
            
            # Calculate similarity to already selected
            diversity_penalty = 0
            for selected_doc in selected:
                similarity = cosine_similarity(
                    doc['embedding'], 
                    selected_doc['embedding']
                )
                diversity_penalty += similarity
            
            final_score = relevance_score - (
                diversity_weight * diversity_penalty / len(selected)
            )
            
            if final_score > best_score:
                best_score = final_score
                best_doc = doc
        
        if best_doc:
            selected.append(best_doc)
            remaining.remove(best_doc)
    
    return selected
```

### 3. Adaptive Chunking

```python
def adaptive_chunk(text, embedding_model, target_similarity=0.85):
    """Chunk text so adjacent chunks have high similarity"""
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_embedding = None
    
    for sentence in sentences:
        current_chunk.append(sentence)
        test_text = " ".join(current_chunk)
        new_embedding = embedding_model.encode(test_text)
        
        if current_embedding is not None:
            similarity = cosine_similarity(current_embedding, new_embedding)
            
            # Start new chunk if similarity drops below threshold
            if similarity < target_similarity and len(current_chunk) > 1:
                chunks.append(" ".join(current_chunk[:-1]))
                current_chunk = [sentence]
        
        current_embedding = new_embedding
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

# Result: Chunks maintain semantic cohesion
```

### 4. Hybrid Search (Dense + Sparse)

```python
from BM25 import BM25Okapi
import numpy as np

def hybrid_search(query, documents, embedding_model, 
                 alpha=0.7):  # 0.7 for dense, 0.3 for sparse
    """Combine dense (semantic) and sparse (keyword) search"""
    
    # Dense search (embedding similarity)
    query_embedding = embedding_model.encode(query)
    dense_scores = []
    
    for doc in documents:
        score = cosine_similarity(query_embedding, doc['embedding'])
        dense_scores.append(score)
    
    # Sparse search (BM25)
    bm25 = BM25Okapi([doc['text'].split() for doc in documents])
    sparse_scores = bm25.get_scores(query.split())
    
    # Normalize scores to 0-1
    dense_scores = np.array(dense_scores)
    sparse_scores = np.array(sparse_scores)
    
    dense_scores = (dense_scores - dense_scores.min()) / (
        dense_scores.max() - dense_scores.min() + 1e-10
    )
    sparse_scores = (sparse_scores - sparse_scores.min()) / (
        sparse_scores.max() - sparse_scores.min() + 1e-10
    )
    
    # Combine with alpha weighting
    final_scores = alpha * dense_scores + (1 - alpha) * sparse_scores
    
    # Sort and return
    ranked = sorted(
        zip(final_scores, documents),
        reverse=True
    )
    
    return [(score, doc) for score, doc in ranked]

# When to use hybrid?
# Dense: Semantic/conceptual queries ("What is love?")
# Sparse: Exact keyword searches ("error 404", "Python 3.11")
# Hybrid: Best of both worlds
```

### 5. Long-Context RAG

```python
def long_context_rag(query, retrieved_docs, llm_client, 
                    context_budget=6000):  # tokens
    """Build prompt that fits within context window"""
    
    # Estimate token count (rough: 1 token ≈ 4 chars)
    query_tokens = len(query) / 4
    max_doc_tokens = (context_budget - query_tokens - 100) / len(retrieved_docs)
    
    # Truncate docs to fit
    context_docs = []
    for doc in retrieved_docs:
        max_chars = int(max_doc_tokens * 4)
        truncated = doc['text'][:max_chars]
        context_docs.append(truncated)
    
    # Build prompt with structured format
    context = "\n---\n".join([
        f"[Document {i}]\n{doc}"
        for i, doc in enumerate(context_docs, 1)
    ])
    
    prompt = f"""You are an expert assistant. Answer based on the documents provided.

Documents:
{context}

Question: {query}

Answer:
"""
    
    response = llm_client.completions.create(
        model="gpt-3.5-turbo",
        prompt=prompt,
        max_tokens=500
    )
    
    return response.choices[0].text
```

### 6. Feedback Loop & Optimization

```python
class RAGOptimizer:
    def __init__(self):
        self.relevance_feedback = []
        self.generation_feedback = []
    
    def log_retrieval_feedback(self, query, retrieved, 
                              user_liked):
        """User indicates if retrieved docs were relevant"""
        self.relevance_feedback.append({
            'query': query,
            'docs': retrieved,
            'relevant': user_liked
        })
    
    def log_generation_feedback(self, response, user_rating):
        """User rates generated response (1-5 stars)"""
        self.generation_feedback.append({
            'response': response,
            'rating': user_rating
        })
    
    def optimize_retrieval(self):
        """Learn what documents lead to good responses"""
        # Analyze patterns in feedback
        # Adjust similarity threshold, reranking, chunk size
        pass
    
    def optimize_generation(self):
        """Learn what prompts produce better responses"""
        # Analyze response ratings
        # Adjust prompt templates, system instructions
        pass
```

### 7. Monitoring & Evaluation

```python
def evaluate_rag(test_queries, ground_truth_docs, rag_system):
    """Evaluate RAG performance"""
    
    metrics = {
        'retrieval_precision': [],
        'retrieval_recall': [],
        'answer_relevance': [],
        'answer_correctness': []
    }
    
    for query, expected_docs in zip(test_queries, ground_truth_docs):
        # Retrieve with RAG
        retrieved = rag_system.retrieve(query, top_k=5)
        
        # Retrieval metrics
        retrieved_texts = {doc['id'] for doc in retrieved}
        expected_texts = {doc['id'] for doc in expected_docs}
        
        # Precision: % of retrieved that were relevant
        if retrieved_texts:
            precision = len(retrieved_texts & expected_texts) / len(retrieved_texts)
            metrics['retrieval_precision'].append(precision)
        
        # Recall: % of relevant that were retrieved
        if expected_texts:
            recall = len(retrieved_texts & expected_texts) / len(expected_texts)
            metrics['retrieval_recall'].append(recall)
        
        # Generation
        answer = rag_system.generate(query)
        
        # Could use LLM to score answer relevance
        relevance = score_answer_relevance(query, answer)
        metrics['answer_relevance'].append(relevance)
    
    # Average metrics
    return {
        'avg_precision': np.mean(metrics['retrieval_precision']),
        'avg_recall': np.mean(metrics['retrieval_recall']),
        'avg_relevance': np.mean(metrics['answer_relevance'])
    }
```

### 8. Production Deployment Patterns

```
┌──────────────────────────────────────────────────────┐
│ Enterprise RAG Architecture                          │
├──────────────────────────────────────────────────────┤
│                                                      │
│  ┌─────────────┐         ┌──────────────┐           │
│  │ Multi-modal │         │ Cache Layer  │           │
│  │ Documents   │         │ (Redis)      │           │
│  └──────┬──────┘         └──────────────┘           │
│         │                       ↑                    │
│    ┌────▼──────────────────────┘                    │
│    │                                                 │
│  ┌─▼───────────┐  ┌──────────────┐                 │
│  │ Ingestion   │→ │ Vector DB    │                 │
│  │ Pipeline    │  │ (Pinecone)   │                 │
│  └─────────────┘  └──────────────┘                 │
│         ↑                ↑                          │
│    (Offline)        (Indexed)                       │
│                                                      │
│  ┌──────────────────────────────────┐              │
│  │ Query Processing                 │              │
│  ├──────────────────────────────────┤              │
│  │ • Expand query                   │              │
│  │ • Retrieve (k=20)                │              │
│  │ • Rerank (cross-encoder)         │              │
│  │ • Diversify results              │              │
│  │ • Take top-5                     │              │
│  └────────────┬─────────────────────┘              │
│               │                                    │
│  ┌────────────▼──────────────────────┐            │
│  │ Prompt Building & Generation      │            │
│  ├───────────────────────────────────┤            │
│  │ • Add system context              │            │
│  │ • Inject retrieved docs           │            │
│  │ • LLM inference (streaming)       │            │
│  │ • Post-process response           │            │
│  └────────────┬──────────────────────┘            │
│               │                                   │
│  ┌────────────▼──────────────────────┐           │
│  │ Monitoring & Logging              │           │
│  ├───────────────────────────────────┤           │
│  │ • Track latency                   │           │
│  │ • Collect user feedback           │           │
│  │ • Log retrieval quality           │           │
│  │ • Monitor hallucinations          │           │
│  └───────────────────────────────────┘           │
│                                                   │
└──────────────────────────────────────────────────┘
```

---

## Key Takeaways

| Level | Focus | What You'll Do |
|-------|-------|----------------|
| **Beginner** | Understand concepts | Build simple RAG with open models |
| **Intermediate** | Optimize performance | Advanced chunking, multiple models, vector DB |
| **Expert** | Production systems | Query expansion, reranking, hybrid search, monitoring |

## Next Steps
1. Build the mini-project to solidify understanding
2. Experiment with different embedding models
3. Benchmark retrieval quality on your domain
4. Implement feedback loops
5. Deploy to production with monitoring
