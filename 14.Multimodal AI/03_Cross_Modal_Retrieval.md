# Cross-Modal Retrieval: Complete Guide
## Searching Across Vision and Text

---

## Table of Contents
1. [Fundamentals](#fundamentals)
2. [Core Concepts](#core-concepts)
3. [Retrieval Methods](#retrieval-methods)
4. [Building Systems](#building-systems)
5. [Optimization](#optimization)
6. [Real-World Applications](#real-world-applications)
7. [Advanced Techniques](#advanced-techniques)

---

## Fundamentals

### What is Cross-Modal Retrieval?

Cross-modal retrieval is the ability to search across different data modalities:

```
Modality 1: Image    ← Query here
Modality 2: Text     ← Get results here (or vice versa)
```

**Examples**:
- 🔍 "fluffy orange cat" → Retrieve matching images
- 🔍 [image of cat] → Retrieve matching text descriptions
- 🔍 "recipe for chocolate cake" → Find relevant cooking videos/images
- 🔍 [bedroom photo] → Get furniture recommendations

### Why It's Powerful

**Real-world search is multimodal**:
```
Traditional search (text-only):
  User: "cat"
  Result: Wikipedia article, product listing
  Problem: May not show actual cat images

Cross-modal search:
  User: "fluffy orange cat playing with yarn"
  Result: Exact images matching description + relevant text
  Benefit: Richer, more intuitive results
```

### The Shared Embedding Space

Cross-modal retrieval works because:
1. Both modalities embedded in same space
2. Similar content → close embeddings
3. Distance ↔ relevance

```
Text embedding space:
[embedding: "fluffy cat"] → 
      [0.234, -0.891, 0.045, ..., 0.567]
              ↑ very close ↑
[embedding: "cute kitten"] → 
      [0.238, -0.889, 0.043, ..., 0.569]

Image embedding space:
[embedding: cat photo 1] → 
      [0.240, -0.885, 0.047, ..., 0.570]
              ↑ very close ↑
[embedding: cat photo 2] → 
      [0.236, -0.892, 0.042, ..., 0.568]

Cross-modal:
Text and image embeddings are in same space!
"fluffy cat" (text) ≈ cat photo (image)
```

---

## Core Concepts

### 1. Embedding Alignment

Both modalities must be embedded into the **same coordinate space**:

```python
# During training (not shown here), model learns:

# Text encoder learns: "cat" → [0.2, 0.8, 0.1, ...]
#                      "dog" → [0.7, 0.1, 0.6, ...]

# Image encoder learns: [cat photo] → [0.22, 0.78, 0.12, ...]
#                       [dog photo] → [0.68, 0.12, 0.62, ...]

# Notice they're close!
# Model enforces: matching pairs should have similar embeddings
```

**This is achieved through**:
- **Contrastive training**: Matching pairs attracted, non-matching pairs repelled
- **Shared architecture**: Same dimensionality and normalization
- **Careful design**: Both encoders project to same space

### 2. Query Embedding

Convert query to embedding:

```python
# Text query
query_text = "a cat playing with toys"
query_embedding = text_encoder(query_text)  # [512,]

# Or image query
query_image = Image.open("cat.jpg")
query_embedding = image_encoder(query_image)  # [512,]

# Both are now in same space and can be compared
```

### 3. Similarity Scoring

Compare query with database:

```
Query: text "a cat"
Database: 1000 images
Compute similarity with each:

similarity[0] = 0.92 (image 0: cat photo) ✓ Top-1
similarity[1] = 0.45 (image 1: dog photo)
similarity[2] = 0.88 (image 2: another cat photo) ✓ Top-2
...

Rank by score → Return top-k
```

### 4. Reciprocal Ranking

Can query from either direction:

```
Text → Image (find images for text)
  Query: "fluffy cat"
  Results: [cat_image_1, cat_image_2, cat_image_3]

Image → Text (find text for image)
  Query: [image of cat]
  Results: ["fluffy orange tabby", "playful kitten", ...]

Both work because same embedding space!
```

---

## Retrieval Methods

### Method 1: Brute Force (All-vs-All)

Simplest approach: compare query with every item in database.

**Pros**:
- ✅ Guaranteed to find best matches
- ✅ Simple to implement
- ✅ Works well for small databases (<100K items)

**Cons**:
- ❌ O(N) for each query
- ❌ Slow for large databases
- ❌ Must embed entire database in memory

**Implementation**:
```python
import torch
import torch.nn.functional as F
import numpy as np

class BruteForceRetriever:
    def __init__(self, embeddings, paths):
        """
        embeddings: (N, 512) tensor
        paths: list of N paths
        """
        # Normalize for cosine similarity
        self.embeddings = F.normalize(embeddings, p=2, dim=-1)
        self.paths = paths
    
    def search(self, query_embedding, top_k=10):
        """
        query_embedding: (512,) tensor or array
        Returns: list of (path, score) tuples
        """
        # Normalize query
        query = F.normalize(query_embedding.unsqueeze(0), p=2, dim=-1)
        
        # Compute all similarities (matrix-vector product)
        similarities = torch.mm(query, self.embeddings.t())  # (1, N)
        scores = similarities[0]  # (N,)
        
        # Get top-k
        top_scores, top_indices = torch.topk(scores, k=min(top_k, len(scores)))
        
        results = []
        for idx, score in zip(top_indices, top_scores):
            results.append({
                'path': self.paths[idx],
                'score': score.item(),
                'index': idx.item()
            })
        
        return results

# Usage
embeddings = torch.randn(10000, 512)
paths = [f"image_{i}.jpg" for i in range(10000)]

retriever = BruteForceRetriever(embeddings, paths)

# Search
query_text = "a cute cat"
query_embedding = text_encoder(query_text)
results = retriever.search(query_embedding, top_k=10)

for result in results:
    print(f"{result['path']}: {result['score']:.4f}")
```

**Complexity**:
- Time: O(N × D) where N=items, D=dimension
- Space: O(N × D)
- For 100K items, 512 dims: ~200MB

### Method 2: Approximate Nearest Neighbors (ANN)

Trade accuracy for speed by using approximate methods.

**Popular libraries**:
- FAISS (Facebook AI Similarity Search)
- Annoy (Spotify)
- HNSW (Hierarchical Navigable Small World)
- Hnswlib
- ScaNN (Google)

**Concept**: Build index structure that allows fast lookup without comparing all items.

**FAISS Example**:
```python
import faiss
import numpy as np

class FAISSRetriever:
    def __init__(self, embeddings):
        """
        embeddings: (N, 512) numpy array
        """
        self.embeddings = embeddings.astype('float32')
        
        # Create index
        # faiss.IndexFlatL2: exact L2 distance
        # faiss.IndexIVFFlat: inverted file index (approximate)
        # faiss.IndexHNSW: Hierarchical Navigable Small World
        
        # Use HNSW for good balance of speed and accuracy
        dimension = embeddings.shape[1]
        self.index = faiss.IndexHNSWFlat(dimension, 32)
        self.index.add(self.embeddings)
    
    def search(self, query_embedding, top_k=10):
        """
        query_embedding: (512,) numpy array or tensor
        """
        if isinstance(query_embedding, torch.Tensor):
            query_embedding = query_embedding.cpu().numpy()
        
        query = query_embedding.astype('float32').reshape(1, -1)
        
        # Search
        distances, indices = self.index.search(query, k=top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            results.append({
                'index': int(idx),
                'distance': float(distance),
                'score': 1 / (1 + distance)  # Convert distance to similarity
            })
        
        return results

# Usage
embeddings = np.random.randn(100000, 512).astype('float32')
retriever = FAISSRetriever(embeddings)

query = np.random.randn(512).astype('float32')
results = retriever.search(query, top_k=10)
```

**Speed Comparison**:
- Brute force: 1000ms for 100K items
- FAISS HNSW: 5-10ms for 100K items
- **100x faster!**

### Method 3: Vector Databases

Purpose-built systems for similarity search.

**Examples**:
- Weaviate
- Pinecone
- Milvus
- Qdrant
- Chroma

**Advantages**:
- ✅ Handles persistence automatically
- ✅ Scaling built-in
- ✅ Metadata filtering
- ✅ Distributed queries
- ✅ No code needed for index management

**Example with Weaviate**:
```python
import weaviate

class WeaviateRetriever:
    def __init__(self, weaviate_url="http://localhost:8080"):
        self.client = weaviate.Client(weaviate_url)
        self.class_name = "ImageEmbedding"
        
        # Create class (schema)
        class_obj = {
            "class": self.class_name,
            "properties": [
                {"name": "image_path", "dataType": ["string"]},
                {"name": "text_description", "dataType": ["text"]},
            ]
        }
        
        try:
            self.client.schema.create_class(class_obj)
        except:
            pass  # Already exists
    
    def add_item(self, embedding, path, description=None):
        """Add single item"""
        obj = {
            "image_path": path,
            "text_description": description or ""
        }
        
        self.client.data_object.create(
            data_object=obj,
            class_name=self.class_name,
            vector=embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
        )
    
    def search(self, query_embedding, top_k=10):
        """Search by embedding"""
        query_vector = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
        
        results = self.client.query.get(
            self.class_name,
            ["image_path", "text_description", "_additional {distance}"]
        ).with_near_vector({
            "vector": query_vector,
            "distance": 0.3  # Optional: only results within distance
        }).with_limit(top_k).do()
        
        return results['data']['Get'][self.class_name]

# Usage
retriever = WeaviateRetriever()

# Add items
for embedding, path in zip(embeddings, paths):
    retriever.add_item(embedding, path)

# Search
results = retriever.search(query_embedding, top_k=10)
```

### Comparison Table

| Method | Speed | Accuracy | Memory | Best For |
|--------|-------|----------|--------|----------|
| Brute Force | Slow | ⭐⭐⭐ | High | <100K items |
| FAISS | ⚡⚡⚡ | ⭐⭐ | Medium | <100M items, single machine |
| Vector DB | ⚡⚡ | ⭐⭐⭐ | Medium | Any scale, production |

---

## Building Systems

### Complete Cross-Modal Retrieval System

```python
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from pathlib import Path
import json

class CrossModalRetriever:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        self.embeddings = None
        self.paths = []
        self.metadata = {}
    
    def embed_image(self, image):
        """Image → embedding"""
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        with torch.no_grad():
            embedding = self.model.get_image_features(**inputs)
        return F.normalize(embedding, p=2, dim=-1)[0]
    
    def embed_text(self, text):
        """Text → embedding"""
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            embedding = self.model.get_text_features(**inputs)
        return F.normalize(embedding, p=2, dim=-1)[0]
    
    def add_images_from_folder(self, folder_path, description_file=None):
        """Add all images from folder"""
        folder = Path(folder_path)
        embeddings_list = []
        
        # Load descriptions if available
        descriptions = {}
        if description_file and Path(description_file).exists():
            with open(description_file, 'r') as f:
                descriptions = json.load(f)
        
        for image_path in folder.glob("*.jpg") + folder.glob("*.png"):
            try:
                image = Image.open(image_path).convert('RGB')
                embedding = self.embed_image(image)
                embeddings_list.append(embedding)
                
                path_str = str(image_path)
                self.paths.append(path_str)
                
                if path_str in descriptions:
                    self.metadata[path_str] = descriptions[path_str]
            
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        # Stack embeddings
        if embeddings_list:
            self.embeddings = torch.stack(embeddings_list)
        
        print(f"Loaded {len(embeddings_list)} images")
    
    def search_by_text(self, query_text, top_k=5):
        """Find images matching text description"""
        query_embedding = self.embed_text(query_text)
        
        # Compute similarities
        similarities = torch.mm(query_embedding.unsqueeze(0), self.embeddings.t())[0]
        
        # Get top-k
        top_scores, top_indices = torch.topk(similarities, k=min(top_k, len(similarities)))
        
        results = []
        for idx, score in zip(top_indices, top_scores):
            results.append({
                'path': self.paths[idx],
                'score': score.item(),
                'description': self.metadata.get(self.paths[idx], "")
            })
        
        return results
    
    def search_by_image(self, image_path, top_k=5):
        """Find similar images"""
        image = Image.open(image_path).convert('RGB')
        query_embedding = self.embed_image(image)
        
        # Compute similarities
        similarities = torch.mm(query_embedding.unsqueeze(0), self.embeddings.t())[0]
        
        # Get top-k (skip first which is the query itself if it's in database)
        top_scores, top_indices = torch.topk(similarities, k=min(top_k + 1, len(similarities)))
        
        results = []
        for idx, score in zip(top_indices, top_scores):
            if self.paths[idx] != image_path:  # Skip query itself
                results.append({
                    'path': self.paths[idx],
                    'score': score.item(),
                    'similarity': f"{score.item():.2%}"
                })
        
        return results[:top_k]
    
    def batch_search(self, queries, mode='text', top_k=5):
        """Search multiple queries"""
        results = []
        
        for query in queries:
            if mode == 'text':
                result = self.search_by_text(query, top_k)
            else:  # mode == 'image'
                result = self.search_by_image(query, top_k)
            
            results.append({
                'query': query,
                'results': result
            })
        
        return results

# Usage
retriever = CrossModalRetriever()

# Load images
retriever.add_images_from_folder("./images")

# Search by text
text_results = retriever.search_by_text("a fluffy cat", top_k=5)
print("Text search results:")
for r in text_results:
    print(f"  {r['path']}: {r['score']:.4f}")

# Search by image
image_results = retriever.search_by_image("./images/cat1.jpg", top_k=5)
print("\nImage search results:")
for r in image_results:
    print(f"  {r['path']}: {r['similarity']}")
```

---

## Optimization

### 1. Batch Processing

```python
def embed_images_batch(model, processor, image_paths, batch_size=32):
    """Embed multiple images efficiently"""
    all_embeddings = []
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = [Image.open(p).convert('RGB') for p in batch_paths]
        
        # Process batch
        inputs = processor(images=images, return_tensors="pt").to(device)
        
        with torch.no_grad():
            embeddings = model.get_image_features(**inputs)
        
        all_embeddings.append(embeddings)
    
    return torch.cat(all_embeddings, dim=0)
```

### 2. Caching

```python
import pickle
from pathlib import Path

class CachedRetriever:
    def __init__(self, cache_file="embeddings.pkl"):
        self.cache_file = cache_file
        self.embeddings_cache = {}
    
    def embed_with_cache(self, key, embed_fn):
        """Cache embeddings to avoid recomputation"""
        if key in self.embeddings_cache:
            return self.embeddings_cache[key]
        
        embedding = embed_fn(key)
        self.embeddings_cache[key] = embedding
        return embedding
    
    def save_cache(self):
        """Persist cache"""
        with open(self.cache_file, 'wb') as f:
            pickle.dump(self.embeddings_cache, f)
    
    def load_cache(self):
        """Load cache"""
        if Path(self.cache_file).exists():
            with open(self.cache_file, 'rb') as f:
                self.embeddings_cache = pickle.load(f)
```

### 3. GPU Optimization

```python
import torch

# Use mixed precision for faster inference
from torch.cuda.amp import autocast

@autocast()  # Automatically use lower precision where possible
def embed_with_amp(model, inputs):
    return model.get_image_features(**inputs)

# Profile code
import torch.profiler

with torch.profiler.profile(on_trace_ready=torch.profiler.tensorboard_trace_handler('./logs'),
                            activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    embedding = embed_with_amp(model, inputs)
    prof.step()
```

### 4. Index Optimization

For large-scale retrieval:

```python
import faiss

def create_optimized_index(embeddings, nlist=100):
    """Create FAISS index optimized for 1M+ items"""
    
    embeddings = embeddings.astype('float32')
    dimension = embeddings.shape[1]
    
    # For very large-scale: use IVF (Inverted File Index)
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
    
    # Train the index
    index.train(embeddings)
    
    # Add vectors
    index.add(embeddings)
    
    # Set nprobe for speed-accuracy trade-off
    index.nprobe = 10  # More = more accurate but slower
    
    return index
```

---

## Real-World Applications

### 1. Image Search Engine

```python
# User uploads image or writes description
# System finds matching images from database

class ImageSearchEngine:
    def __init__(self, db_path):
        self.retriever = CrossModalRetriever()
        self.retriever.add_images_from_folder(db_path)
    
    def search(self, query, query_type='text', top_k=10):
        if query_type == 'text':
            return self.retriever.search_by_text(query, top_k)
        else:
            return self.retriever.search_by_image(query, top_k)
    
    def web_interface(self):
        # Would be integrated with Flask/FastAPI
        pass
```

### 2. E-commerce Product Recommendation

```python
class ProductRecommender:
    def __init__(self, product_db):
        self.retriever = CrossModalRetriever()
        # Load product images and descriptions
        for product in product_db:
            embedding = self.retriever.embed_image(product['image'])
            self.retriever.add_embedding(embedding, product['id'], product['description'])
    
    def recommend_similar(self, product_id, top_k=5):
        """Find similar products"""
        query_embedding = self.retriever.embeddings[product_id]
        return self.retriever.search_by_embedding(query_embedding, top_k)
    
    def recommend_by_text(self, description, top_k=5):
        """Find products matching description"""
        return self.retriever.search_by_text(description, top_k)
```

### 3. Content Moderation

```python
class ContentModerator:
    def __init__(self, policy_descriptions):
        self.retriever = CrossModalRetriever()
        self.policies = policy_descriptions
        
        # Embed policy descriptions once
        self.policy_embeddings = [
            self.retriever.embed_text(desc) 
            for desc in policy_descriptions
        ]
    
    def check_content(self, image):
        """Check if image violates policies"""
        img_embedding = self.retriever.embed_image(image)
        
        violations = []
        for policy, policy_emb in zip(self.policies, self.policy_embeddings):
            similarity = torch.dot(img_embedding, policy_emb).item()
            
            if similarity > 0.7:  # Threshold
                violations.append({
                    'policy': policy,
                    'similarity': similarity,
                    'action': 'review' if similarity < 0.8 else 'remove'
                })
        
        return violations
```

### 4. Scientific Paper Recommendation

```python
class PaperRecommender:
    def __init__(self, paper_db):
        self.retriever = CrossModalRetriever()
        
        # Embed paper titles and abstracts
        for paper in paper_db:
            text = f"{paper['title']} {paper['abstract']}"
            embedding = self.retriever.embed_text(text)
            self.retriever.add_embedding(embedding, paper['id'])
    
    def recommend_papers(self, query, top_k=10):
        """Find papers matching research query"""
        return self.retriever.search_by_text(query, top_k)
    
    def find_related_papers(self, paper_id, top_k=10):
        """Find papers similar to given paper"""
        query_embedding = self.retriever.embeddings[paper_id]
        return self.retriever.search_by_embedding(query_embedding, top_k)
```

---

## Advanced Techniques

### 1. Ensemble Retrieval

Combine results from multiple models:

```python
class EnsembleRetriever:
    def __init__(self):
        self.models = [
            CLIPModel.from_pretrained("openai/clip-vit-base-patch32"),
            CLIPModel.from_pretrained("openai/clip-vit-large-patch14"),
        ]
        self.processors = [CLIPProcessor.from_pretrained(m) for m in ["base-patch32", "large-patch14"]]
    
    def search_ensemble(self, query_text, database, top_k=10, weights=None):
        """Combine results from multiple models"""
        if weights is None:
            weights = [1/len(self.models)] * len(self.models)
        
        combined_scores = None
        
        for model, processor, weight in zip(self.models, self.processors, weights):
            # Get embedding from each model
            embedding = self.embed_text(query_text, model, processor)
            
            # Score all database items
            scores = database @ embedding
            
            if combined_scores is None:
                combined_scores = weight * scores
            else:
                combined_scores += weight * scores
        
        # Return top-k
        top_indices = torch.topk(combined_scores, k=top_k)[1]
        return [database_paths[i] for i in top_indices]
```

### 2. Re-ranking

Initial retrieval + refinement:

```python
class RerankingRetriever:
    def __init__(self):
        # Use lighter model for initial retrieval
        self.retriever = CrossModalRetriever("openai/clip-vit-base-patch32")
        
        # Use heavier model for reranking
        self.reranker = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    
    def search(self, query, top_k=10, initial_k=50):
        """Retrieve with reranking"""
        # Initial retrieval (fast)
        candidates = self.retriever.search_by_text(query, top_k=initial_k)
        
        # Rerank with better model (slower but more accurate)
        query_embedding = self.embed_with_reranker(query)
        
        reranked = []
        for candidate in candidates:
            embedding = self.embed_with_reranker(candidate['path'])
            score = torch.dot(query_embedding, embedding).item()
            reranked.append({'path': candidate['path'], 'score': score})
        
        # Sort and return top-k
        reranked.sort(key=lambda x: x['score'], reverse=True)
        return reranked[:top_k]
```

### 3. Hybrid Search

Combine semantic search with keyword search:

```python
class HybridRetriever:
    def __init__(self):
        self.semantic_retriever = CrossModalRetriever()
        self.database = {}  # {'image_path': {'keywords': [...], 'tags': [...]}}
    
    def search(self, query, top_k=10, semantic_weight=0.7, keyword_weight=0.3):
        """Combine semantic + keyword search"""
        
        # Semantic search
        semantic_results = self.semantic_retriever.search_by_text(query, top_k=top_k*2)
        
        # Keyword search
        keyword_results = self.keyword_search(query, top_k=top_k*2)
        
        # Combine scores
        combined = {}
        for result in semantic_results:
            path = result['path']
            combined[path] = semantic_weight * result['score']
        
        for result in keyword_results:
            path = result['path']
            if path not in combined:
                combined[path] = 0
            combined[path] += keyword_weight * result['score']
        
        # Sort and return
        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
    
    def keyword_search(self, query, top_k=10):
        """Simple keyword matching"""
        query_keywords = set(query.lower().split())
        results = []
        
        for path, data in self.database.items():
            db_keywords = set(data.get('keywords', []))
            overlap = len(query_keywords & db_keywords)
            
            if overlap > 0:
                results.append({
                    'path': path,
                    'score': overlap / len(query_keywords)
                })
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
```

---

## Key Takeaways

1. **Cross-modal retrieval** searches across image and text using shared embeddings
2. **Brute force** works for small databases, **FAISS** for medium, **Vector DB** for large
3. **Similarity metrics** (cosine, L2) determine what "close" means
4. **Ranking** is crucial: top results should be most relevant
5. **Optimization** techniques: batching, caching, index structures, GPU
6. **Real-world systems** combine multiple techniques for best results

---

## Next: Build the Mini-Project!

You now understand:
- ✅ Vision-text models (CLIP, BLIP, etc.)
- ✅ Image embeddings and similarity
- ✅ Cross-modal retrieval methods

→ Go to `04_Mini_Project_Image_Search_System.md` to build a complete system!

