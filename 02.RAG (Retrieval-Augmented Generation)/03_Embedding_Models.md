# Embedding Models - Complete Guide

## Table of Contents
1. [What are Embeddings?](#what-are-embeddings)
2. [How Embeddings Work](#how-embeddings-work)
3. [Beginner Models & Concepts](#beginner-models--concepts)
4. [Intermediate Models & Optimization](#intermediate-models--optimization)
5. [Expert Models & Advanced Techniques](#expert-models--advanced-techniques)
6. [Model Selection Guide](#model-selection-guide)

---

## What are Embeddings?

### Core Concept

**Embedding = Converting text to numbers (vectors) that capture meaning**

```
Text:    "Paris is beautiful"
         ↓
Vector:  [0.23, -0.45, 0.89, 0.12, -0.34, ..., 0.02]
         (1536 dimensions for OpenAI's model)

Key Property: Similar texts have similar vectors
"Paris is beautiful"  →  [0.23, -0.45, 0.89, ...]
"Paris is lovely"     →  [0.24, -0.44, 0.88, ...]  (very close)
"Tokyo is crowded"    →  [0.11, 0.89, -0.23, ...]  (very different)
```

### Why Embeddings Matter for RAG

| Without Embeddings | With Embeddings |
|-------------------|-----------------|
| Keyword matching only ("Paris" matches "Paris") | Semantic matching ("capital" matches "France") |
| No understanding of meaning | Understands concepts |
| Can't find synonyms | Finds "vehicle" when searching "car" |
| Limited to exact words | Works across languages |

---

## How Embeddings Work

### Simplified Architecture

```
Input Text
    ↓
[Tokenizer: Convert to tokens]
    ↓
[Embedding Layer: Token → small vector]
    ↓
[Neural Network: Transform vectors]
    ↓
[Pooling: Combine to single vector]
    ↓
Output: Dense vector (embedding)
```

### Example Step-by-Step

```python
text = "Paris is capital"

# Step 1: Tokenization
tokens = ["[CLS]", "paris", "is", "capital", "[SEP]"]
token_ids = [101, 2361, 2003, 3007, 102]  # Token IDs

# Step 2: Embedding lookup
token_embeddings = [
    [0.1, 0.2, 0.3],  # [CLS]
    [0.5, -0.2, 0.8],  # paris
    [0.1, 0.1, 0.2],  # is
    [0.6, -0.1, 0.7],  # capital
    [0.2, 0.3, 0.1],  # [SEP]
]

# Step 3: Neural network processing
processed = apply_transformer_layers(token_embeddings)

# Step 4: Pooling (mean of all tokens)
final_embedding = mean(processed)  # Single vector
# Result: [0.48, 0.02, 0.54]  (averaged)

# Step 5: Normalization (optional)
normalized = final_embedding / ||final_embedding||  # Unit vector
```

---

## Beginner Models & Concepts

### 1. Understanding Embedding Dimensions

```
Dimension = Number of components in the vector

Small (384 dims):   Fast, less memory, lower quality
Medium (768 dims):  Balanced
Large (1536 dims):  High quality, slower, more memory

Analogy:
- 3D point: (x, y, z) - only 3 dimensions, can't capture much
- 384D point: 384 numbers - captures more nuance
- 1536D point: 1536 numbers - captures very fine details
```

### 2. Key Metrics

```python
# Metric 1: Dimensionality
model_dims = {
    'all-MiniLM-L6-v2': 384,      # Small & fast
    'all-mpnet-base-v2': 768,     # Medium
    'text-embedding-3-small': 1536,  # Large
}

# Metric 2: Similarity (how to measure)
import numpy as np

def cosine_similarity(vec1, vec2):
    """Range: 0 (different) to 1 (identical)"""
    dot = np.dot(vec1, vec2)
    norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    return dot / norm

# Metric 3: Model size (storage)
model_sizes = {
    'all-MiniLM-L6-v2': '22 MB',
    'all-mpnet-base-v2': '430 MB',
}

# Metric 4: Speed (throughput)
# MiniLM: ~1000 texts/sec on CPU
# MPNet: ~500 texts/sec on CPU
```

### 3. Simple Open-Source Models

#### Using Sentence Transformers

```python
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode text
embedding = model.encode("Paris is beautiful")
print(f"Embedding shape: {embedding.shape}")  # (384,)
print(f"First 5 components: {embedding[:5]}")

# Batch encoding (faster)
texts = [
    "Paris is beautiful",
    "Tokyo is crowded",
    "Rome has history"
]
embeddings = model.encode(texts)
print(f"Shape: {embeddings.shape}")  # (3, 384)
```

#### Available Models

```python
# Small models (fast, low memory)
models_small = [
    'all-MiniLM-L6-v2',          # 22 MB, 384 dims
    'all-MiniLM-L12-v2',         # 33 MB, 384 dims
    'sentence-transformers/paraphrase-MiniLM-L6-v2',
]

# Medium models (balanced)
models_medium = [
    'all-mpnet-base-v2',         # 430 MB, 768 dims
    'all-distilroberta-v1',      # 290 MB, 768 dims
]

# Large models (best quality)
models_large = [
    'all-roberta-large-v1',      # 1.3 GB, 1024 dims
]

# Usage
for model_name in models_small:
    try:
        model = SentenceTransformer(model_name)
        print(f"✓ {model_name}: {model.get_sentence_embedding_dimension()} dims")
    except:
        print(f"✗ {model_name}: Not available")
```

### 4. Basic API-Based Models

```python
# OpenAI Embeddings
from openai import OpenAI

client = OpenAI(api_key="your-key")

# Small model (fast, cheap)
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Paris is beautiful"
)
embedding = response.data[0].embedding
print(f"Embedding dimensions: {len(embedding)}")  # 1536

# Large model (slower, better quality)
response = client.embeddings.create(
    model="text-embedding-3-large",
    input="Paris is beautiful"
)
embedding = response.data[0].embedding
print(f"Embedding dimensions: {len(embedding)}")  # 3072

# Batch processing (more efficient)
texts = ["Paris", "Tokyo", "Rome"]
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts
)
embeddings = [item.embedding for item in response.data]
```

### 5. Comparing Open-Source vs API

```python
comparison = """
OPEN-SOURCE (Sentence Transformers)
├─ Pros:
│  ├─ Free
│  ├─ Runs locally (privacy)
│  ├─ No API limits
│  └─ Works offline
├─ Cons:
│  ├─ Requires GPU for speed
│  ├─ Need to host/maintain
│  └─ Slightly lower quality
└─ Example: all-MiniLM-L6-v2 (384 dims)

API-BASED (OpenAI, Cohere)
├─ Pros:
│  ├─ State-of-the-art quality
│  ├─ No infrastructure needed
│  ├─ Always up-to-date
│  └─ Good for production
├─ Cons:
│  ├─ Cost per request
│  ├─ API rate limits
│  ├─ Data sent to external service
│  └─ Dependency on provider
└─ Example: text-embedding-3-small (1536 dims)
"""
```

---

## Intermediate Models & Optimization

### 1. Specialized Embedding Models

```python
# Domain-Specific Models
domain_models = {
    'Legal': [
        'sentence-transformers/legal-bert-base-uncased',
    ],
    'Medical': [
        'sentence-transformers/pubmedbert-base-uncased-abstract',
    ],
    'Code': [
        'Salesforce/codet5-base',
        'microsoft/codebert-base',
    ],
    'Multilingual': [
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    ],
}

# Usage
model = SentenceTransformer('legal-bert-base-uncased')
legal_embedding = model.encode("Patent infringement claim")
```

### 2. Dimension Reduction

```python
from umap import UMAP
import numpy as np

def reduce_dimensions(embeddings, target_dims=256):
    """Reduce embedding dimensions for faster retrieval"""
    
    reducer = UMAP(n_components=target_dims)
    reduced = reducer.fit_transform(embeddings)
    
    return reduced

# Why reduce?
# - Original: 1536 dims → Store/compare takes time
# - Reduced: 256 dims → 6x faster, 84% similar performance

# Trade-off: Speed vs Quality
original_size = 1536
reduced_size = 256
speed_improvement = original_size / reduced_size  # 6x faster
```

### 3. Quantization

```python
# Quantization: Convert float32 to int8 (4x smaller)

import numpy as np

def quantize_embeddings(embeddings):
    """Convert float32 embeddings to int8"""
    
    # Normalize to 0-255 range
    min_val = embeddings.min()
    max_val = embeddings.max()
    
    normalized = ((embeddings - min_val) / 
                 (max_val - min_val) * 255).astype(np.int8)
    
    return normalized, (min_val, max_val)

def dequantize(quantized, scale_info):
    """Restore original embeddings"""
    
    min_val, max_val = scale_info
    restored = (quantized.astype(np.float32) / 255 * 
               (max_val - min_val) + min_val)
    
    return restored

# Benefits
# - 4x smaller file size (1536 dims → 6 KB vs 24 KB)
# - 4x faster similarity search
# - Minimal quality loss (~2%)
```

### 4. Caching Embeddings

```python
import hashlib
import json

class EmbeddingCache:
    def __init__(self, cache_file="embeddings_cache.json"):
        self.cache_file = cache_file
        self.cache = self.load_cache()
    
    def load_cache(self):
        try:
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        except:
            return {}
    
    def save_cache(self):
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f)
    
    def get_embedding(self, text, model):
        # Create unique key
        key = hashlib.md5(text.encode()).hexdigest()
        
        # Return cached if exists
        if key in self.cache:
            return np.array(self.cache[key])
        
        # Otherwise, compute and cache
        embedding = model.encode(text)
        self.cache[key] = embedding.tolist()
        self.save_cache()
        
        return embedding

# Usage
cache = EmbeddingCache()
embedding = cache.get_embedding("Paris is beautiful", model)
# First call: computes and caches
# Second call: returns cached immediately
```

### 5. Fine-Tuning for Your Domain

```python
from sentence_transformers import SentenceTransformer, losses, models
from torch.utils.data import DataLoader
import torch

def fine_tune_embedding_model(training_pairs):
    """
    Fine-tune embedding model on your domain.
    
    Args:
        training_pairs: List of (query, relevant_doc, irrelevant_doc)
    """
    
    # Load base model
    word_embedding_model = models.Transformer(
        'sentence-transformers/all-mpnet-base-v2'
    )
    pooling_model = models.Pooling(
        word_embedding_model.get_word_embedding_dimension()
    )
    
    model = SentenceTransformer(
        modules=[word_embedding_model, pooling_model]
    )
    
    # Prepare training data
    train_examples = [
        InputExample(
            texts=[query, relevant_doc, irrelevant_doc]
        )
        for query, relevant_doc, irrelevant_doc in training_pairs
    ]
    
    train_dataloader = DataLoader(
        train_examples, 
        shuffle=True, 
        batch_size=16
    )
    
    # Use triplet loss
    train_loss = losses.TripletLoss(model)
    
    # Fine-tune
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=1,
        warmup_steps=100
    )
    
    model.save("finetuned_embedding_model")
    return model

# When to fine-tune?
# - Your domain is very specific (legal, medical)
# - You have 100+ labeled examples
# - Standard models underperform
```

---

## Expert Models & Advanced Techniques

### 1. Multi-Vector Embedding

```python
class MultiVectorEmbedder:
    """Use multiple embedding models to get complementary information"""
    
    def __init__(self):
        self.model_semantic = SentenceTransformer('all-mpnet-base-v2')
        self.model_keyword = SentenceTransformer('all-MiniLM-L6-v2')
    
    def encode(self, text):
        """Combine multiple embeddings"""
        
        semantic = self.model_semantic.encode(text)
        keyword = self.model_keyword.encode(text)
        
        # Combine: concatenate or average
        combined = np.concatenate([semantic, keyword])
        
        return combined

# Why multi-vector?
# - Different models capture different aspects
# - semantic model: understands meaning
# - keyword model: captures exact terms
# - Combined: better retrieval
```

### 2. Matryoshka Embeddings

```python
# Matryoshka: Use different dimensions for different tasks

def create_matryoshka_embeddings(base_embedding):
    """Extract embeddings of different sizes from one base"""
    
    base = base_embedding  # 1536 dims
    
    embeddings = {
        1536: base,                    # Full
        768: base[:768],               # Half
        384: base[:384],               # Quarter
        256: base[:256],               # Eighth
    }
    
    return embeddings

# Usage: Search at different dimension levels
query_embedding = model.encode(query)

# Fast search at 256 dims
candidates = search_256d(query_embedding[:256], db_256d)

# Fine-grained search at 1536 dims  
results = search_1536d(query_embedding, db_1536d, candidates)

# Benefits: Trade-off speed vs quality per query
```

### 3. Hybrid Vector Search

```python
def hybrid_search_embeddings(query_text, documents,
                            embedding_model,
                            dense_weight=0.7):
    """Combine semantic and lexical search"""
    
    query_emb = embedding_model.encode(query_text)
    
    scores = []
    for doc in documents:
        # Semantic score (embedding similarity)
        doc_emb = embedding_model.encode(doc['text'])
        semantic_score = cosine_similarity(query_emb, doc_emb)
        
        # Lexical score (keyword match)
        query_terms = set(query_text.lower().split())
        doc_terms = set(doc['text'].lower().split())
        lexical_score = len(query_terms & doc_terms) / len(query_terms)
        
        # Combined
        final_score = (dense_weight * semantic_score + 
                      (1 - dense_weight) * lexical_score)
        
        scores.append((final_score, doc))
    
    return sorted(scores, reverse=True)
```

### 4. Temporal Embeddings

```python
class TemporalEmbeddings:
    """Embeddings that change with time (for evolving contexts)"""
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.history = {}  # text → [(date, embedding), ...]
    
    def encode_with_time(self, text, timestamp):
        """Encode text and store temporal info"""
        
        embedding = self.base_model.encode(text)
        
        if text not in self.history:
            self.history[text] = []
        
        self.history[text].append((timestamp, embedding))
        
        return embedding
    
    def get_temporal_drift(self, text):
        """See how meaning of text changes over time"""
        
        if text not in self.history:
            return None
        
        embeddings = [e for _, e in self.history[text]]
        
        # Calculate average distance between consecutive
        drift = 0
        for i in range(len(embeddings) - 1):
            dist = distance(embeddings[i], embeddings[i+1])
            drift += dist
        
        return drift / len(embeddings)

# Use case: Tech terms change meaning over time
# "cloud" in 2000 vs "cloud" in 2024
```

### 5. Retrieval-Augmented Embeddings

```python
class RAGEmbeddings:
    """Embeddings specifically optimized for RAG retrieval"""
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.retriever = None
    
    def encode_for_query(self, query):
        """Optimize query encoding for retrieval"""
        
        # Expand query
        expanded = self.expand_query(query)
        
        # Encode all variations
        embeddings = self.base_model.encode(expanded)
        
        # Average embeddings
        final = np.mean(embeddings, axis=0)
        
        return final
    
    def expand_query(self, query):
        """Generate synonyms/variations"""
        
        # Could use external thesaurus or LLM
        variations = [query]
        
        # Add synonyms
        synonyms = get_synonyms(query)
        variations.extend(synonyms)
        
        return variations

# Better retrieval by encoding query with its context
```

---

## Model Selection Guide

### Decision Matrix

```python
selection_guide = {
    'Fast prototyping': {
        'model': 'all-MiniLM-L6-v2',
        'dims': 384,
        'speed': 'Fast',
        'cost': 'Free'
    },
    'Production (local)': {
        'model': 'all-mpnet-base-v2',
        'dims': 768,
        'speed': 'Medium',
        'cost': 'Free'
    },
    'Production (best quality)': {
        'model': 'text-embedding-3-large',
        'dims': 3072,
        'speed': 'API',
        'cost': '$0.02/M tokens'
    },
    'Legal domain': {
        'model': 'legal-bert-base-uncased',
        'dims': 768,
        'speed': 'Medium',
        'cost': 'Free'
    },
    'Multilingual': {
        'model': 'paraphrase-multilingual-mpnet-base-v2',
        'dims': 768,
        'speed': 'Medium',
        'cost': 'Free'
    }
}
```

### Quick Comparison Table

| Model | Size | Speed | Quality | Cost | Best For |
|-------|------|-------|---------|------|----------|
| MiniLM-L6 | 22MB | Very Fast | Good | Free | Prototypes, mobile |
| MPNet-base | 430MB | Fast | Very Good | Free | General purpose |
| RoBERTa-large | 1.3GB | Medium | Excellent | Free | Quality-critical |
| OpenAI-small | API | API | Excellent | Low | Production |
| OpenAI-large | API | API | State-of-art | Medium | Best quality |

### Selection Flowchart

```
1. Prioritize speed?
   ├─ YES → MiniLM (22MB)
   └─ NO → Continue

2. Need multilingual?
   ├─ YES → paraphrase-multilingual
   └─ NO → Continue

3. Specific domain (legal/medical)?
   ├─ YES → Domain-specific model
   └─ NO → Continue

4. Have budget?
   ├─ YES → OpenAI embeddings
   └─ NO → all-mpnet-base-v2
```

---

## Implementation Checklist

```python
# 1. Choose model
model_name = 'all-mpnet-base-v2'
model = SentenceTransformer(model_name)

# 2. Test quality
test_queries = ["What is X?", "How do I Y?"]
test_docs = ["Document about X", "Instructions for Y"]
scores = evaluate_model(model, test_queries, test_docs)

# 3. Optimize if needed
if scores['mrr'] < 0.8:  # Mean Reciprocal Rank
    model_name = 'all-roberta-large-v1'
    model = SentenceTransformer(model_name)

# 4. Prepare data
embeddings = model.encode(documents)

# 5. Store in vector DB
store_in_vector_db(embeddings, documents)

# 6. Monitor performance
track_retrieval_quality()
```

