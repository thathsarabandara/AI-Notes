# Embeddings Fundamentals

## Table of Contents
1. [What are Embeddings?](#what-are-embeddings)
2. [Why Embeddings Matter](#why-embeddings-matter)
3. [How Embeddings are Generated](#how-embeddings-are-generated)
4. [Types of Embeddings](#types-of-embeddings)
5. [Popular Embedding Models](#popular-embedding-models)
6. [Vector Spaces & Geometry](#vector-spaces--geometry)
7. [Advanced Concepts](#advanced-concepts)

---

## What are Embeddings?

### Definition
**Embeddings** are numerical representations of text, images, or other data as fixed-size vectors in a continuous vector space. They convert discrete, high-dimensional data into dense, low-dimensional vectors (typically 256-3072 dimensions).

### Simple Example
```
Text: "cat"
Embedding: [0.2, -0.5, 0.8, 0.1, -0.3, ...]  # 768-dimensional vector
```

### Key Characteristics
- **Dense**: Nearly all values are non-zero (unlike sparse one-hot encodings)
- **Continuous**: Values exist on a spectrum, not discrete categories
- **Semantic**: Preserve semantic relationships (similar words → similar vectors)
- **Compact**: Reduce dimensionality while preserving meaning

---

## Why Embeddings Matter

### Problem They Solve
Traditional text representations fail at capturing meaning:
```
One-hot encoding: "cat" = [0, 0, 1, 0, 0, 0, ...]  # No semantic info
                  "dog" = [0, 0, 0, 1, 0, 0, ...]  # No similarity signal
```

Embeddings capture meaning:
```
cat  ≈ [0.2, 0.5, 0.8, ...]
dog  ≈ [0.25, 0.48, 0.82, ...]  # Similar!
tree ≈ [-0.3, 0.1, -0.5, ...]   # Different!
```

### Use Cases
- **Search**: Find similar documents without keyword matching
- **Clustering**: Group similar items together
- **Recommendation**: Suggest related products
- **Classification**: Train ML models on semantic features
- **Anomaly Detection**: Identify outliers in vector space

---

## How Embeddings are Generated

### 1. Traditional Approach: Word2Vec (Skip-gram)

#### Concept
Predict context words from target word or vice versa.

```
Input: "The quick brown fox"
Training task: Given "quick", predict "the", "brown"

Neural Network:
Input layer (one-hot) → Hidden layer (300 dim) → Output layer (one-hot)
                       ↑ This is the embedding!
```

#### Process
1. **Initialize**: Random 300-dimensional vectors for each word
2. **Train**: Adjust vectors using SGD to maximize prediction accuracy
3. **Extract**: Use hidden layer activations as embeddings

#### Code Example
```python
from gensim.models import Word2Vec

# Training data
sentences = [
    ["the", "quick", "brown", "fox"],
    ["a", "lazy", "dog"],
    ["the", "fox", "is", "quick"]
]

# Generate embeddings
model = Word2Vec(
    sentences=sentences,
    vector_size=100,     # Embedding dimension
    window=2,            # Context window size
    min_count=1,
    workers=4
)

# Access embeddings
embedding = model.wv['fox']  # [0.2, -0.5, 0.8, ...]
print(embedding.shape)  # (100,)

# Find similar words
similar = model.wv.most_similar('fox', topn=3)
# [('quick', 0.89), ('brown', 0.87), ('dog', 0.76)]
```

### 2. Modern Approach: Transformer-based (BERT, GPT)

#### Concept
Use attention mechanisms to understand context bidirectionally.

```
"The quick brown fox jumps over the lazy dog"

BERT processes entire sentence simultaneously:
- Each word token gets 768-dimensional representation
- Attention layers capture long-range dependencies
- Final representation encodes full context
```

#### Architecture
```
Input: "fox" in context "The quick brown fox jumps"
                    ↓
Token Embedding + Position Embedding + Segment Embedding
                    ↓
Stack of Transformer Layers (12 layers in BERT-base)
- Each layer: Multi-head attention + Feed-forward
- Refines representations based on context
                    ↓
Output: 768-dimensional contextualized embedding
```

#### Code Example
```python
from transformers import AutoTokenizer, AutoModel
import torch

# Load pretrained model
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Encode text
text = "The quick brown fox jumps over the lazy dog"
inputs = tokenizer(text, return_tensors="pt", padding=True)
outputs = model(**inputs)

# Get embeddings
embeddings = outputs.last_hidden_state
print(embeddings.shape)  # (1, 11, 384)  # [batch, tokens, dim]

# Mean pooling over tokens
sentence_embedding = embeddings.mean(dim=1)
print(sentence_embedding.shape)  # (1, 384)
```

### 3. Sentence-Level Embeddings (Semantic Search)

#### Problem with Token Embeddings
- Variable length for different sentences
- Don't capture sentence-level semantics well

#### Solution: Siamese Networks with Triplet Loss

```
          Input 1              Input 2             Input 3
        "good movie"         "great film"      "terrible food"
             ↓                    ↓                   ↓
        Encoder 1            Encoder 2          Encoder 3
        (shared weights)
             ↓                    ↓                   ↓
        Embedding 1          Embedding 2        Embedding 3
      768-dimensional        768-dimensional    768-dimensional
             ↓                    ↓                   ↓
        ────────────────────────────────────────────────
        
        Loss Function (Triplet Loss):
        - Minimize distance(E1, E2)      # Positive pair (similar)
        - Maximize distance(E1, E3)      # Negative pair (dissimilar)
```

#### Code Example
```python
from sentence_transformers import SentenceTransformer

# Load sentence transformer
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode sentences
sentences = [
    "This is a positive example",
    "This is a negative example",
    "Completely different topic about cats"
]

embeddings = model.encode(sentences, convert_to_tensor=True)
print(embeddings.shape)  # (3, 384)

# Each sentence has single 384-dim embedding
for sent, emb in zip(sentences, embeddings):
    print(f"{sent}: {emb[:5].tolist()}")
```

---

## Types of Embeddings

### 1. **Word Embeddings**
- Represent individual words
- Dimensions: typically 100-300
- Models: Word2Vec, GloVe, FastText
- Limitation: Don't account for context

```python
# Same word, same embedding (context-agnostic)
"bank" (financial) → [0.2, 0.5, ...]
"bank" (river)     → [0.2, 0.5, ...]  # SAME!
```

### 2. **Contextualized Word Embeddings**
- Represent words based on context
- Dimensions: typically 768-1024
- Models: BERT, ELMo, GPT
- Advantage: Same word, different contexts = different embeddings

```python
# Same word, different embeddings based on context
"bank" (financial) in context → [0.2, 0.5, 0.8, ...]
"bank" (river) in context     → [0.15, 0.52, 0.75, ...]  # DIFFERENT!
```

### 3. **Sentence Embeddings**
- Represent entire sentences/documents
- Dimensions: typically 384-768
- Models: Sentence-BERT, Universal Sentence Encoder
- Use case: Semantic search, clustering

### 4. **Dense Passage Embeddings**
- Specialized for long documents/passages
- Trained with information retrieval objectives
- Models: DPR (Dense Passage Retriever)
- Use case: RAG systems, document retrieval

### 5. **Multimodal Embeddings**
- Represent both text and images in shared space
- Models: CLIP, ALIGN
- Enables cross-modal search

```python
# Text and image in same space
text_embedding    = [0.2, 0.5, 0.8, ...]
image_embedding   = [0.22, 0.48, 0.79, ...]  # Similar!
# Image of cat and text "cat" are close in space
```

---

## Popular Embedding Models

### Comparison Table

| Model | Dimensions | Training Data | Speed | Quality | Use Case |
|-------|-----------|---------------|-------|---------|----------|
| **Word2Vec** | 100-300 | Wikipedia | ⚡⚡⚡ Very Fast | ⭐⭐ Basic | Simple text analysis |
| **GloVe** | 100-300 | Wikipedia + Web | ⚡⚡⚡ Very Fast | ⭐⭐ Basic | Word similarity |
| **FastText** | 100-300 | Wikipedia | ⚡⚡⚡ Very Fast | ⭐⭐⭐ Good | OOV handling |
| **BERT** | 768 | BookCorpus + Wikipedia | ⚡⚡ Medium | ⭐⭐⭐⭐ Excellent | Fine-tuning, classification |
| **Sentence-BERT** | 384 | STS + NLI datasets | ⚡⚡ Medium | ⭐⭐⭐⭐⭐ Excellent | **Semantic search** |
| **All-MiniLM-L6** | 384 | Large corpus | ⚡⚡⚡ Fast | ⭐⭐⭐⭐ Excellent | Production semantic search |
| **CLIP** | 512 | 400M image-text pairs | ⚡ Slow | ⭐⭐⭐⭐⭐ Excellent | Image-text search |
| **OpenAI text-embedding-3** | 1536 | Proprietary | ⚡⚡ Medium | ⭐⭐⭐⭐⭐ State-of-art | Professional applications |

### When to Use Each

**Word2Vec**: ✓ Educational, simple tasks
```python
from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=100)
```

**Sentence-BERT**: ✓ Most use cases, good balance of speed & quality
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
```

**CLIP**: ✓ Image + text search
```python
from sentence_transformers import CLIP
model = CLIP('clip-ViT-B-32')
```

**OpenAI Embeddings**: ✓ Production, highest quality, commercial
```python
import openai
response = openai.Embedding.create(
    model="text-embedding-3-small",
    input="text"
)
```

---

## Vector Spaces & Geometry

### Understanding Vector Space

Each dimension represents a learned feature:

```
       Dimension 1: "Formality"
       ↑
       │
    2.0├─ "Good morning, sir"
       │
    1.0├─ "Hey there"
       │     ✓ Different formality
    0.0├─ "yo"
       │
   -1.0├─
       └─────────────────────────→ Dimension 2: "Positivity"
      -2.0        0          2.0
```

### Vector Properties

```python
import numpy as np

# Create embedding vectors
v1 = np.array([0.2, 0.8])  # Formal, positive
v2 = np.array([0.1, 0.7])  # Similar to v1
v3 = np.array([-0.9, -0.5]) # Informal, negative

# Magnitude (length of vector)
magnitude_v1 = np.linalg.norm(v1)
print(f"Magnitude: {magnitude_v1:.2f}")

# Direction (normalized vector)
direction_v1 = v1 / magnitude_v1
print(f"Direction: {direction_v1}")

# Angle between vectors
dot_product = np.dot(v1, v2)
angle_radians = np.arccos(dot_product / (magnitude_v1 * magnitude_v2))
```

### Geometric Relationships

**Property**: Similar content → Close vectors
```
Document A: "Machine learning is a subset of AI"
Document B: "Deep learning uses neural networks"
Document C: "Cooking recipes for beginners"

Vector space:
        [A]---[B]       [C] is far away
         close to each other
        
Distance(A, B) < Distance(A, C)
```

---

## Advanced Concepts

### 1. Dimensionality Reduction (Why embeddings work)

**Manifold Hypothesis**: High-dimensional data lies on lower-dimensional manifold

```
Original: 10,000 word vocabulary → sparse 10,000-dim vectors
Embedding: Information compressed → dense 384-dim vectors

Why it works:
- Not all 10,000 dimensions are independent
- Most variance explained by ~384 dimensions
- Semantic relationships preserved in lower dims
```

### 2. Anisotropy Problem

**Issue**: Embeddings concentrated in narrow cone of vector space
```python
# Most embeddings point in similar direction
# Reduces discriminative power

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(['text1', 'text2', 'text3', ...])

# Check anisotropy
mean_embedding = embeddings.mean(axis=0)
similarity_to_mean = np.dot(embeddings, mean_embedding) / np.linalg.norm(mean_embedding)
print(f"Average similarity to mean: {similarity_to_mean.mean():.3f}")
# High value (>0.5) = anisotropic problem
```

**Solution**: Normalization or whitening

```python
# L2 normalization
embeddings_normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
```

### 3. Embedding Space Properties

**Linearity**: Algebraic operations have semantic meaning
```
embedding("king") - embedding("man") + embedding("woman") 
≈ embedding("queen")
```

**Compositionality**: Embeddings combine semantically
```
embedding("not good") 
≈ embedding("not") + embedding("good")
```

### 4. Domain-Specific Embeddings

Train on specialized data for better performance:

```python
# Legal documents
model = SentenceTransformer('sentence-transformers/legal-distilroberta-base')

# Scientific papers
model = SentenceTransformer('sentence-transformers/sciBERT')

# Code snippets
model = SentenceTransformer('microsoft/codebert-base')
```

---

## Practical Implementation Guide

### Quick Start: Using Pretrained Embeddings

```python
from sentence_transformers import SentenceTransformer

# 1. Load model
model = SentenceTransformer('all-MiniLM-L6-v2')  # 384 dims, fast

# 2. Encode text
texts = [
    "I love machine learning",
    "Deep learning is fascinating",
    "Pizza is delicious"
]
embeddings = model.encode(texts)

# 3. Calculate similarity
from scipy.spatial.distance import cosine
distance = cosine(embeddings[0], embeddings[1])
similarity = 1 - distance
print(f"Similarity: {similarity:.2f}")  # High (similar topics)

distance = cosine(embeddings[0], embeddings[2])
similarity = 1 - distance
print(f"Similarity: {similarity:.2f}")  # Low (different topics)
```

### Fine-tuning for Custom Domain

```python
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers import losses
from torch.utils.data import DataLoader

# Load pretrained
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create training examples
train_examples = [
    InputExample(texts=["This is a positive pair 1", "This is a positive pair 2"], label=0.9),
    InputExample(texts=["This is a positive pair", "This is negative pair"], label=0.1),
]

# Train
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.CosineSimilarityLoss(model)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,
    warmup_steps=100
)
```

### Storing & Retrieving Embeddings

```python
import json
import numpy as np

# Store embeddings
embeddings_dict = {
    "text1": embeddings[0].tolist(),
    "text2": embeddings[1].tolist(),
}

with open("embeddings.json", "w") as f:
    json.dump(embeddings_dict, f)

# Retrieve and use
with open("embeddings.json", "r") as f:
    loaded = json.load(f)
    
retrieved_embedding = np.array(loaded["text1"])
```

---

## Key Takeaways

1. **Embeddings convert text/data to numerical vectors** that preserve semantic meaning
2. **Transformer-based embeddings (BERT, Sentence-BERT)** are modern, contextual approach
3. **Sentence-BERT** is best balance for most semantic search tasks
4. **Vector space geometry** enables similarity calculations
5. **Dimensionality reduction** is key to embedding efficiency
6. **Pretrained models work well**; fine-tune only if domain-specific data available
7. **Embeddings enable semantic understanding** beyond keyword matching

---

## Resources

- **Official Docs**: [Sentence-Transformers](https://www.sbert.net/)
- **Paper**: BERT: [Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- **Paper**: Sentence-BERT: [Sentence Embeddings using Siamese BERT Networks](https://arxiv.org/abs/1908.10084)
- **Tutorial**: [Understanding Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings/video-lecture)
