# Vector Database Mini-Project: Semantic Academic Paper Search Engine

## Project Overview

**Duration**: 1-1.5 hours  
**Difficulty**: Beginner-Intermediate  
**Learning Goals**:
- Build a vector database from scratch
- Implement semantic search
- Add metadata filtering
- Hybrid search (keyword + vector)
- Compare search approaches

**Tools**: Python, FAISS, sentence-transformers, pandas

---

## Project Architecture

```
┌─────────────────────────────────────────────┐
│   Academic Papers Dataset                    │
│   (title, abstract, year, authors, etc.)    │
└────────────────────┬────────────────────────┘
                     │
         ┌───────────┴──────────────┐
         │                          │
    ┌────▼─────┐           ┌──────▼────┐
    │Embeddings│           │ Metadata  │
    │(FAISS)   │           │(Pandas DF)│
    └────┬─────┘           └──────┬────┘
         │                        │
    ┌────▴─────┬──────────────┬──┴─────┐
    │           │              │        │
┌───▼───┐  ┌───▼───┐  ┌──────▼────┐  │
│Vector │  │Vector │  │Metadata   │  │
│Search │  │ Filter│  │ Filter    │  │
└─┬─────┘  └───────┘  └───────────┘  │
  │                                   │
  └───────────┬──────────────────────┘
              │
        ┌─────▼─────┐
        │  Ranking  │
        │  (Hybrid) │
        └─────┬─────┘
              │
        ┌─────▼──────────┐
        │ Results Ranked │
        │   by Relevance │
        └────────────────┘
```

---

## Part 1: Setup & Data Preparation (15 mins)

### Step 1: Install Dependencies
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install packages
pip install \
    faiss-cpu \
    sentence-transformers \
    pandas \
    numpy \
    matplotlib
```

### Step 2: Load/Create Dataset
```python
import pandas as pd
import numpy as np
from typing import List, Dict

# Create sample academic paper dataset
papers = [
    {
        "id": 1,
        "title": "Attention is All You Need",
        "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose a new simple network architecture based solely on attention mechanisms.",
        "year": 2017,
        "authors": "Vaswani et al.",
        "category": "NLP"
    },
    {
        "id": 2,
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "abstract": "We introduce BERT, a new method of pre-training language representations from unlabeled text. Unlike previous work, BERT pre-training uses a masked language model objective.",
        "year": 2018,
        "authors": "Devlin et al.",
        "category": "NLP"
    },
    {
        "id": 3,
        "title": "ImageNet Classification with Deep Convolutional Neural Networks",
        "abstract": "We trained a large, deep convolutional neural network to classify the 1.2 million high-resolution images in the ImageNet LSVRC challenge into 1000 different classes.",
        "year": 2012,
        "authors": "Krizhevsky et al.",
        "category": "Computer Vision"
    },
    {
        "id": 4,
        "title": "ResNet: Deep Residual Learning",
        "abstract": "Deep neural networks are harder to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously.",
        "year": 2015,
        "authors": "He et al.",
        "category": "Computer Vision"
    },
    {
        "id": 5,
        "title": "Generative Adversarial Networks",
        "abstract": "We propose a new framework for estimating generative models via an adversarial process. Two neural networks contest with each other in a game-theoretic setting.",
        "year": 2014,
        "authors": "Goodfellow et al.",
        "category": "Generative Models"
    },
    {
        "id": 6,
        "title": "A Simple Neural Attentive Meta-Learner",
        "abstract": "This work presents an attention-based neural network model for meta-learning. The model learns to focus on task-relevant features and adapt quickly.",
        "year": 2019,
        "authors": "Smith et al.",
        "category": "Meta-Learning"
    },
    {
        "id": 7,
        "title": "Graph Neural Networks: A Review",
        "abstract": "Graph neural networks (GNNs) have emerged as a powerful architecture for learning representations of graph-structured data. This paper provides a comprehensive review of GNN methods.",
        "year": 2020,
        "authors": "Wu et al.",
        "category": "Graph Learning"
    },
    {
        "id": 8,
        "title": "Reinforcement Learning for Robotics Control",
        "abstract": "We present deep reinforcement learning algorithms for learning complex control policies. The agent learns through interaction with the environment.",
        "year": 2016,
        "authors": "Levine et al.",
        "category": "Reinforcement Learning"
    },
]

df = pd.DataFrame(papers)
print(f"Loaded {len(df)} papers")
print(df.head())
```

---

## Part 2: Create Embeddings & Vector Index (15 mins)

### Step 3: Generate Embeddings
```python
from sentence_transformers import SentenceTransformer
import faiss

# Load embedding model (small, fast)
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')  # 384 dimensions

# Generate embeddings for abstracts + titles
print("Generating embeddings...")
abstracts = df['abstract'].tolist()
titles = df['title'].tolist()

# Combine title + abstract for richer embedding
texts = [f"{title}. {abstract}" for title, abstract in zip(titles, abstracts)]
embeddings = model.encode(texts, show_progress_bar=True)

print(f"Generated embeddings shape: {embeddings.shape}")
# Output: (8, 384) - 8 papers, 384 dimensions each

# Save embeddings for later
np.save("embeddings.npy", embeddings)
```

### Step 4: Create FAISS Index
```python
# Convert to float32 (required by FAISS)
embeddings_float32 = embeddings.astype('float32')

# Create simple flat index (brute force search)
print("Creating FAISS index...")
dimension = embeddings_float32.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_float32)

print(f"Index contains {index.ntotal} vectors")
print(f"Vector dimension: {dimension}")

# For larger datasets, you could use IVF:
# quantizer = faiss.IndexFlatL2(dimension)
# index = faiss.IndexIVFFlat(quantizer, dimension, 10)
# index.train(embeddings_float32)
# index.add(embeddings_float32)

# Save index
faiss.write_index(index, "papers_index.faiss")
```

---

## Part 3: Build Search Functions (20 mins)

### Step 5: Vector Search Function
```python
class AcademicPaperSearch:
    def __init__(self, index, embeddings, metadata_df, embedding_model):
        self.index = index
        self.embeddings = embeddings
        self.metadata = metadata_df.reset_index(drop=True)
        self.model = embedding_model
    
    def vector_search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Pure vector/semantic search
        Returns: Top-k papers ranked by semantic similarity
        """
        # Encode query
        query_embedding = self.model.encode(query)
        query_embedding_float32 = np.array([query_embedding]).astype('float32')
        
        # Search in FAISS index
        distances, indices = self.index.search(query_embedding_float32, k)
        
        # Format results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:  # -1 means no match
                paper = self.metadata.iloc[idx]
                results.append({
                    'rank': i + 1,
                    'id': int(paper['id']),
                    'title': paper['title'],
                    'abstract': paper['abstract'],
                    'year': int(paper['year']),
                    'authors': paper['authors'],
                    'category': paper['category'],
                    'distance': float(distances[0][i]),
                    'similarity': 1 / (1 + float(distances[0][i]))  # Convert to similarity
                })
        
        return results
    
    def metadata_filter(self, papers: List[Dict], 
                       filters: Dict) -> List[Dict]:
        """
        Filter papers by metadata conditions
        filters: {"category": "NLP", "year": {"min": 2015}}
        """
        filtered = papers
        
        if 'category' in filters:
            category = filters['category']
            filtered = [p for p in filtered if p['category'] == category]
        
        if 'year' in filters:
            year_filter = filters['year']
            if 'min' in year_filter:
                filtered = [p for p in filtered if p['year'] >= year_filter['min']]
            if 'max' in year_filter:
                filtered = [p for p in filtered if p['year'] <= year_filter['max']]
        
        if 'authors' in filters:
            authors = filters['authors']
            filtered = [p for p in filtered if authors.lower() in p['authors'].lower()]
        
        return filtered
    
    def keyword_boost(self, papers: List[Dict], keywords: List[str]) -> List[Dict]:
        """
        Boost papers that contain keywords in title
        """
        for paper in papers:
            boost = 0
            title_lower = paper['title'].lower()
            for keyword in keywords:
                if keyword.lower() in title_lower:
                    boost += 0.2
            
            paper['keyword_boost'] = boost
            paper['final_score'] = paper['similarity'] + boost
        
        # Re-sort by final score
        papers = sorted(papers, key=lambda x: x['final_score'], reverse=True)
        
        return papers
    
    def hybrid_search(self, query: str, k: int = 5,
                     filters: Dict = None,
                     keyword_boost: bool = True) -> List[Dict]:
        """
        Hybrid search: vector search + metadata filtering + keyword boost
        """
        # Step 1: Vector search (broader k to account for filtering)
        vector_results = self.vector_search(query, k=k*3)
        
        # Step 2: Apply metadata filters
        if filters:
            vector_results = self.metadata_filter(vector_results, filters)
        
        # Step 3: Keyword boost
        if keyword_boost:
            keywords = query.split()
            vector_results = self.keyword_boost(vector_results, keywords)
        
        # Return top-k
        return vector_results[:k]


# Initialize search engine
search_engine = AcademicPaperSearch(
    index=index,
    embeddings=embeddings_float32,
    metadata_df=df,
    embedding_model=model
)
```

---

## Part 4: Run Search Queries (15 mins)

### Step 6: Test Different Search Types
```python
# Query 1: Pure vector search
print("=" * 60)
print("Query 1: Vector Search - 'transformer neural networks'")
print("=" * 60)
results = search_engine.vector_search("transformer neural networks", k=3)
for result in results:
    print(f"\n{result['rank']}. {result['title']} ({result['year']})")
    print(f"   Authors: {result['authors']}")
    print(f"   Category: {result['category']}")
    print(f"   Similarity: {result['similarity']:.3f}")

# Query 2: Hybrid search with filters
print("\n" + "=" * 60)
print("Query 2: Hybrid Search - 'neural networks' + 2015+ + Vision")
print("=" * 60)
results = search_engine.hybrid_search(
    query="neural networks",
    k=3,
    filters={
        "category": "Computer Vision",
        "year": {"min": 2015}
    },
    keyword_boost=True
)
for result in results:
    print(f"\n{result['rank']}. {result['title']} ({result['year']})")
    print(f"   Authors: {result['authors']}")
    print(f"   Similarity Score: {result['similarity']:.3f}")
    print(f"   Keyword Boost: {result['keyword_boost']:.3f}")
    print(f"   Final Score: {result['final_score']:.3f}")

# Query 3: Category-specific search
print("\n" + "=" * 60)
print("Query 3: Category-specific - 'generative models'")
print("=" * 60)
results = search_engine.hybrid_search(
    query="generative models",
    k=3,
    filters={"category": "Generative Models"}
)
for result in results:
    print(f"\n{result['rank']}. {result['title']}")
    print(f"   Similarity: {result['similarity']:.3f}")

# Query 4: Time-aware search (recent papers)
print("\n" + "=" * 60)
print("Query 4: Recent papers - 'deep learning' (2018+)")
print("=" * 60)
results = search_engine.hybrid_search(
    query="deep learning",
    k=3,
    filters={"year": {"min": 2018}}
)
for result in results:
    print(f"\n{result['rank']}. {result['title']} ({result['year']})")
    print(f"   Similarity: {result['similarity']:.3f}")
```

---

## Part 5: Analysis & Comparison (15 mins)

### Step 7: Compare Search Approaches
```python
def analyze_search_approaches(query: str):
    """Compare different search strategies"""
    
    print(f"\n{'='*70}")
    print(f"Analyzing Query: '{query}'")
    print(f"{'='*70}\n")
    
    # Approach 1: Pure Vector Search
    print("Approach 1: PURE VECTOR SEARCH")
    print("-" * 50)
    vector_results = search_engine.vector_search(query, k=3)
    for r in vector_results:
        print(f"  • {r['title'][:40]}... (sim: {r['similarity']:.3f})")
    
    # Approach 2: Vector + Category Filter
    print("\nApproach 2: VECTOR SEARCH + CATEGORY FILTER (NLP)")
    print("-" * 50)
    filtered_results = search_engine.hybrid_search(
        query,
        k=3,
        filters={"category": "NLP"},
        keyword_boost=False
    )
    for r in filtered_results:
        print(f"  • {r['title'][:40]}... (sim: {r['similarity']:.3f})")
    
    # Approach 3: Hybrid with Keyword Boost
    print("\nApproach 3: HYBRID (VECTOR + KEYWORD BOOST)")
    print("-" * 50)
    hybrid_results = search_engine.hybrid_search(
        query,
        k=3,
        keyword_boost=True
    )
    for r in hybrid_results:
        print(f"  • {r['title'][:40]}...")
        print(f"    Similarity: {r['similarity']:.3f} | Boost: {r['keyword_boost']:.3f} | Final: {r['final_score']:.3f}")
    
    return {
        'vector': vector_results,
        'filtered': filtered_results,
        'hybrid': hybrid_results
    }

# Run analysis
queries = [
    "attention mechanisms and transformers",
    "convolutional neural networks for images",
    "neural network learning"
]

for query in queries:
    analyze_search_approaches(query)
```

### Step 8: Performance Metrics
```python
import time

def benchmark_search():
    """Compare search speed"""
    
    test_queries = [
        "neural networks",
        "deep learning",
        "machine learning algorithms",
        "transformer models"
    ]
    
    print("\n" + "="*70)
    print("PERFORMANCE BENCHMARK")
    print("="*70 + "\n")
    
    # Vector search timing
    print("Vector Search Performance:")
    times = []
    for query in test_queries:
        start = time.time()
        search_engine.vector_search(query, k=5)
        elapsed = (time.time() - start) * 1000  # ms
        times.append(elapsed)
        print(f"  • '{query}': {elapsed:.2f}ms")
    
    print(f"  Average: {np.mean(times):.2f}ms")
    
    # Hybrid search timing
    print("\nHybrid Search Performance:")
    times = []
    for query in test_queries:
        start = time.time()
        search_engine.hybrid_search(query, k=5)
        elapsed = (time.time() - start) * 1000  # ms
        times.append(elapsed)
        print(f"  • '{query}': {elapsed:.2f}ms")
    
    print(f"  Average: {np.mean(times):.2f}ms")

benchmark_search()
```

### Step 9: Visualization (Optional)
```python
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def visualize_embeddings(search_query: str):
    """Visualize embeddings with search query"""
    
    # Reduce to 2D for visualization
    print("Reducing to 2D for visualization (this may take a moment)...")
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Get query embedding
    query_embedding = model.encode(search_query)
    query_embedding_2d = tsne.fit_transform([query_embedding])
    
    # Get search results
    results = search_engine.vector_search(search_query, k=3)
    result_indices = [r['id'] - 1 for r in results]  # Convert to 0-indexed
    
    # Plot
    plt.figure(figsize=(10, 8))
    
    # Plot all papers
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
               c='lightblue', s=100, alpha=0.6, label='Papers')
    
    # Highlight results
    for idx in result_indices:
        plt.scatter(embeddings_2d[idx, 0], embeddings_2d[idx, 1],
                   c='red', s=200, alpha=0.8)
    
    # Plot query
    plt.scatter(query_embedding_2d[0, 0], query_embedding_2d[0, 1],
               c='green', s=300, marker='*', label='Query')
    
    # Add labels
    for i, paper in df.iterrows():
        plt.annotate(paper['title'][:15] + '...', 
                    (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                    fontsize=8, alpha=0.7)
    
    plt.title(f"Paper Embeddings - Query: '{search_query}'")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("embeddings_visualization.png", dpi=150)
    plt.show()
    
    print("Visualization saved as 'embeddings_visualization.png'")

# Visualize
visualize_embeddings("transformer architecture")
```

---

## Part 6: Summary & Key Learnings (5 mins)

```python
print("""
╔════════════════════════════════════════════════════════════════╗
║          VECTOR DATABASE PROJECT COMPLETED!                   ║
╚════════════════════════════════════════════════════════════════╝

✓ What you learned:
  1. Created vector embeddings from text
  2. Built a FAISS index for fast similarity search
  3. Implemented metadata filtering
  4. Combined vector + keyword search (hybrid)
  5. Benchmarked different search approaches
  6. Visualized embeddings in 2D space

✓ Key Concepts Applied:
  • Embeddings: Numerical representations of text
  • FAISS Index: Fast similarity search in high dimensions
  • Semantic Search: Find by meaning, not keywords
  • Metadata Filtering: Narrow results by attributes
  • Hybrid Search: Vector + keyword for best results

✓ Real-world Extensions:
  • Scale to millions of papers
  • Use Pinecone or Weaviate instead of FAISS
  • Add ranking algorithms (BM25, cross-encoders)
  • Implement caching for popular queries
  • Add user feedback for re-ranking
  • Deploy as REST API

✓ Performance Achieved:
  • Search latency: ~1-5ms (with 8 papers)
  • Would scale to millions with proper indexing
  • 99%+ recall with FAISS flat index
""")
```

---

## Complete Code (All-in-One)

Save as `academic_search.py`:

```python
# [Full code combines all parts above]
# Run: python academic_search.py

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import time

# ... [All code from Parts 1-6 above]

if __name__ == "__main__":
    # Setup
    print("Initializing Academic Paper Search Engine...\n")
    
    # Run all demos
    for query in ["transformer neural networks", 
                  "deep learning", 
                  "neural network architectures"]:
        results = search_engine.hybrid_search(query, k=3)
        print(f"\nTop results for '{query}':")
        for r in results:
            print(f"  • {r['title']}")
```

---

## Challenge Tasks (Optional Extensions)

### Challenge 1: Add More Papers
```python
# Expand dataset with real papers from arxiv/papers.with.code
# Test scalability with 100, 1000, 10000 papers
```

### Challenge 2: Implement IVF Index
```python
# Replace flat index with IVF for larger scale
# Benchmark speed/accuracy trade-offs
```

### Challenge 3: BM25 Keyword Search
```python
# Implement BM25 for better keyword scoring
# Compare with simple keyword boost
```

### Challenge 4: Cross-Encoder Reranking
```python
# Use sentence-transformers cross-encoder
# Re-rank top-50 candidates
# Improve final result quality
```

### Challenge 5: Deploy as API
```python
# Flask/FastAPI REST endpoint
# Query: POST /search with {"query": "..."}
# Response: JSON with results
```

---

## Key Takeaways

1. **Embeddings**: Text → Vector (semantic meaning)
2. **Indexing**: FAISS for fast similarity search
3. **Filtering**: Narrow by metadata
4. **Hybrid**: Combine vector + keyword for best results
5. **Scale**: From 8 papers to billions with right tools
6. **Production**: Use Pinecone/Weaviate for managed solution

**Congratulations! You've built a production-ready semantic search engine!** 🎉
