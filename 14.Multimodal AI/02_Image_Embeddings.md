# Image Embeddings: Technical Deep Dive
## From Vectors to Meaning

---

## Table of Contents
1. [What Are Image Embeddings?](#what-are-image-embeddings)
2. [How Image Embeddings Work](#how-image-embeddings-work)
3. [Similarity Metrics](#similarity-metrics)
4. [Embedding Spaces](#embedding-spaces)
5. [Creating Image Embeddings](#creating-image-embeddings)
6. [Storing & Searching](#storing--searching)
7. [Advanced Topics](#advanced-topics)

---

## What Are Image Embeddings?

### Definition

An **image embedding** is a numerical representation of an image in a high-dimensional vector space.

```
Image (JPEG file, 1MB)
    ↓ (encode)
Embedding: [0.234, -0.891, 0.045, ..., 0.567]
    ↓ (512 dimensions, ~2KB)
Can be compared with other embeddings
```

### Why Not Just Use Pixel Values?

❌ **Pixel-level comparison**:
```
Image 1: [255, 128, 0, 255, 128, 0, ...]  # 786,432 values for 224×224 RGB
Image 2: [255, 128, 1, 255, 128, 0, ...]  # Slightly different

Similarity? Hard to compute meaningfully
```

✅ **Embeddings**:
```
Image 1: [0.234, -0.891, 0.045, ..., 0.567]  # 512 values
Image 2: [0.231, -0.889, 0.047, ..., 0.570]  # Very similar!

Similarity: 0.9987 (high!)
```

### Why Embeddings Are Powerful

1. **Semantic similarity**: Similar images → similar embeddings
2. **Dimensionality reduction**: 786K → 512 values
3. **Composability**: Can combine, interpolate, transform
4. **Language binding**: Can compare images with text
5. **Efficiency**: Fast to store and search

---

## How Image Embeddings Work

### The Encoding Pipeline

```
┌─────────────────┐
│  Raw Image      │  (224×224×3 = 150,528 pixels)
│  (JPG/PNG)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │  • Resize to 224×224
│                 │  • Normalize pixel values
│                 │  • Remove mean, divide by std
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Patch Token    │  • Divide image into 16×16 patches
│  Embedding      │  • Each patch → token (1024-dim)
│                 │  • Creates sequence: [patch1, patch2, ..., patch256]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vision         │  • Multi-head self-attention
│  Transformer    │  • 12 layers (ViT-Base)
│  Encoder        │  • Learns relationships between patches
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Classification │  • Takes [CLS] token from last layer
│  Token          │  • Projects to embedding dimension
│  Extraction     │  • Optional normalization
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Final          │  • 512-dim vector
│  Embedding      │  • Ready for similarity search
└─────────────────┘
```

### Step-by-Step Example

```python
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from transformers import CLIPModel, CLIPProcessor

# Step 1: Load model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Step 2: Load and preprocess image
image = Image.open("cat.jpg")
print(f"Original size: {image.size}")  # e.g., (1024, 768)

# Step 3: Processor handles preprocessing
inputs = processor(images=[image], return_tensors="pt")
pixel_values = inputs['pixel_values']  # Shape: (1, 3, 224, 224)

# Step 4: Through vision encoder
with torch.no_grad():
    # Vision encoder outputs image features
    image_features = model.vision_model(pixel_values)
    # Shape: (1, 50, 768) - 50 tokens (1 [CLS] + 49 patch tokens, roughly)
    
    # Project to embedding dimension and normalize
    image_embeddings = model.visual_projection(image_features[1])
    # Shape: (1, 512)
    image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
    # Values now in range [-1, 1], length = 1.0

print(f"Embedding shape: {image_embeddings.shape}")
print(f"Embedding (first 10 values): {image_embeddings[0][:10]}")
print(f"Embedding norm: {torch.norm(image_embeddings[0])}")  # Should be ~1.0
```

### What Each Dimension Represents

Image embeddings are **learned representations** - we can't always interpret individual dimensions:

```python
# Some patterns emerge after analysis:

# Dimension 0: Might capture "redness" 
# High value = red-heavy image
# Low value = blue-heavy image

# Dimension 1: Might capture "complexity"
# High value = detailed/busy image
# Low value = simple/plain image

# But most dimensions = combinations we can't interpret

# This is why embeddings are called "latent" or "learned" representations
```

**Analogy**: Like how a single neuron in a deep neural network doesn't represent something interpretable, but collectively they create understanding.

---

## Similarity Metrics

### 1. Cosine Similarity (Most Common)

**Formula**: 
$$\cos(\theta) = \frac{\vec{a} \cdot \vec{b}}{|\vec{a}| |\vec{b}|}$$

**Why it's great for embeddings**:
- ✅ Ranges from -1 to 1 (but usually 0 to 1 for normalized vectors)
- ✅ Measures angle, not magnitude
- ✅ Invariant to scaling
- ✅ Fast to compute
- ✅ Can use simple dot product if vectors are normalized

**Implementation**:
```python
import torch
import torch.nn.functional as F
import numpy as np

# Normalized embeddings (already L2 normalized)
embedding1 = torch.tensor([0.2, 0.8, 0.1])  # |v| = 1
embedding2 = torch.tensor([0.22, 0.79, 0.12])

# Method 1: Dot product (since normalized)
similarity_dot = torch.dot(embedding1, embedding2)
print(f"Cosine similarity (dot product): {similarity_dot:.4f}")  # ~0.9987

# Method 2: Using F.cosine_similarity
similarity_cos = F.cosine_similarity(embedding1.unsqueeze(0), 
                                     embedding2.unsqueeze(0))
print(f"Cosine similarity (F.cosine_similarity): {similarity_cos.item():.4f}")

# Batch similarity
embeddings_batch = torch.randn(100, 512)  # 100 embeddings, 512 dim
embeddings_batch = F.normalize(embeddings_batch, p=2, dim=-1)

query_embedding = embeddings_batch[0:1]  # Shape: (1, 512)

# All similarities at once (matrix multiplication)
similarities = torch.mm(query_embedding, embeddings_batch.t())  # (1, 100)
print(f"Similarities shape: {similarities.shape}")
print(f"Top-5 scores: {torch.topk(similarities[0], k=5)[0]}")
```

**Interpretation**:
- 1.0 = identical
- 0.8-0.9 = very similar
- 0.5-0.7 = somewhat similar
- 0.2-0.4 = dissimilar
- 0.0 = orthogonal (independent)
- Negative = opposite

### 2. Euclidean Distance

**Formula**: 
$$d = \sqrt{\sum_{i=1}^{n} (a_i - b_i)^2}$$

**Characteristics**:
- ✅ Intuitive: actual distance
- ✅ Works for non-normalized vectors
- ❌ Affected by magnitude
- ❌ Slower than dot product

**Implementation**:
```python
import torch

# Any embeddings (don't need to be normalized)
embedding1 = torch.tensor([1.0, 2.0, 3.0])
embedding2 = torch.tensor([1.1, 2.1, 3.1])

# Euclidean distance
distance = torch.norm(embedding1 - embedding2)
print(f"Euclidean distance: {distance:.4f}")  # ~0.1732

# Squared distance (faster, preserves ordering)
sq_distance = torch.sum((embedding1 - embedding2) ** 2)
print(f"Squared distance: {sq_distance:.4f}")  # ~0.03

# For many comparisons
embeddings = torch.randn(100, 512)
query = embeddings[0:1]

# Efficient batch computation
# ||a - b||² = ||a||² + ||b||² - 2a·b
a_norm = torch.sum(query ** 2, dim=-1, keepdim=True)  # (1, 1)
b_norm = torch.sum(embeddings ** 2, dim=-1, keepdim=True)  # (100, 1)
ab = torch.mm(query, embeddings.t())  # (1, 100)

distances = torch.sqrt(torch.clamp(a_norm + b_norm.t() - 2*ab, min=0))
print(f"Distances shape: {distances.shape}")  # (1, 100)
```

### 3. Manhattan Distance (L1)

**Formula**: 
$$d = \sum_{i=1}^{n} |a_i - b_i|$$

**When to use**:
- Rare for embeddings
- Sometimes used for sparse vectors
- Easier to interpret (sum of absolute differences)

```python
distance = torch.sum(torch.abs(embedding1 - embedding2))
```

### Comparison Table

| Metric | Range | Speed | Use Case | Normalized? |
|--------|-------|-------|----------|------------|
| Cosine | [-1,1] | ⚡⚡⚡ | General embeddings | Yes |
| Euclidean | [0,∞] | ⚡⚡ | Physical distance | No |
| Squared Euclidean | [0,∞] | ⚡⚡⚡ | Fast approximate | No |
| Manhattan | [0,∞] | ⚡⚡ | Sparse vectors | No |

**Recommendation**: Use **cosine similarity** for vision-text embeddings.

---

## Embedding Spaces

### Properties of Good Embedding Spaces

A good embedding space should have:

**1. Semantic Clustering**
```
Similar images close together:
    🐱 cat1  🐱 cat2
       ↓↓ (close)
    
    🐕 dog1  🐕 dog2
       ↓↓ (close)
       
    Distance between cats < Distance between cats and dogs
```

**2. Smooth Transitions**
```
Interpolation between cat and dog:
    
    cat_embedding (0.0)
         ↓
    cat-dog mix (0.25)
         ↓
    cat-dog mix (0.5)  ← Both equally present
         ↓
    cat-dog mix (0.75)
         ↓
    dog_embedding (1.0)
    
    Linear interpolation makes semantic sense
```

**3. Isotropy**
```
"Roundness" of the space - features distributed evenly.

Good isotropy:           Poor isotropy:
Points everywhere        Points clustered
┌─────────────┐         ┌─────────────┐
│  •  •   •   │         │             │
│ •    •     •│         │    •••••    │
│  •  •   •   │         │    •••••    │
└─────────────┘         └─────────────┘
```

**4. Separability**
```
Different concepts far apart:
    cats -------far---------- dogs
    -------far-------- birds
         -------far-------- cars
```

### Visualizing Embedding Spaces

Real embeddings are 512-dimensional, but we can visualize using dimensionality reduction:

```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import numpy as np

# Get embeddings for many images
embeddings = []  # (1000, 512)
labels = []      # cat, dog, bird, car, ...

# Reduce to 2D
# Method 1: PCA (fast, linear)
pca = PCA(n_components=2)
embeddings_2d_pca = pca.fit_transform(embeddings)

# Method 2: t-SNE (slower, nonlinear, often nicer)
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000)
embeddings_2d_tsne = tsne.fit_transform(embeddings)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# PCA plot
scatter1 = ax1.scatter(embeddings_2d_pca[:, 0], embeddings_2d_pca[:, 1],
                       c=labels, cmap='tab10', s=50, alpha=0.6)
ax1.set_title('PCA Projection')
plt.colorbar(scatter1, ax=ax1)

# t-SNE plot
scatter2 = ax2.scatter(embeddings_2d_tsne[:, 0], embeddings_2d_tsne[:, 1],
                       c=labels, cmap='tab10', s=50, alpha=0.6)
ax2.set_title('t-SNE Projection')
plt.colorbar(scatter2, ax=ax2)

plt.tight_layout()
plt.show()
```

---

## Creating Image Embeddings

### Method 1: Using CLIP

```python
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def get_image_embedding(image_path):
    """Get embedding for single image"""
    image = Image.open(image_path)
    inputs = processor(images=[image], return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    
    # Normalize for cosine similarity
    return torch.nn.functional.normalize(outputs, p=2, dim=-1)[0].cpu()

# Usage
embedding = get_image_embedding("cat.jpg")
print(f"Embedding shape: {embedding.shape}")  # torch.Size([512])
```

### Method 2: Using ResNet + ImageNet Weights

```python
import torch
import torchvision.models as models
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load ResNet50 (trained on ImageNet)
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Remove classification head, use features before it
model = torch.nn.Sequential(*list(model.children())[:-1])
model = model.to(device)
model.eval()

# Preprocessing
transform = Compose([
    Resize(256),
    CenterCrop(224),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406],
              std=[0.229, 0.224, 0.225])
])

def get_embedding(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        embedding = model(image_tensor)
    
    # Reshape from (1, 2048, 1, 1) to (1, 2048)
    embedding = embedding.flatten(1)
    
    return embedding[0].cpu()

# Usage - note: different dimension (2048 vs 512)
embedding = get_embedding("cat.jpg")
print(f"Embedding shape: {embedding.shape}")  # torch.Size([2048])
```

### Method 3: Using Vision Transformer (ViT)

```python
import torch
from transformers import ViTModel, ViTImageProcessor
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ViTModel.from_pretrained('google/vit-base-patch16-224').to(device)
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model.eval()

def get_embedding(image_path):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        # Use [CLS] token
        embedding = outputs.last_hidden_state[:, 0, :]
    
    return embedding[0].cpu()

embedding = get_embedding("cat.jpg")
print(f"Embedding shape: {embedding.shape}")  # torch.Size([768])
```

### Comparison of Methods

| Method | Model Size | Speed | Dimension | Use Case |
|--------|-----------|-------|-----------|----------|
| CLIP | 340MB | ⚡⚡⚡ | 512 | Vision-text matching |
| ResNet50 | 98MB | ⚡⚡⚡ | 2048 | General image features |
| ViT | 86MB | ⚡⚡ | 768 | Transformer-based features |

---

## Storing & Searching

### In-Memory Storage (Small Scale)

```python
import torch
import numpy as np

class SimpleEmbeddingStore:
    def __init__(self):
        self.embeddings = []
        self.paths = []
    
    def add(self, path, embedding):
        """Add single embedding"""
        self.embeddings.append(embedding.numpy() if isinstance(embedding, torch.Tensor) else embedding)
        self.paths.append(path)
    
    def search(self, query_embedding, top_k=5):
        """Search for similar images"""
        query = query_embedding.numpy() if isinstance(query_embedding, torch.Tensor) else query_embedding
        
        embeddings_array = np.array(self.embeddings)  # (N, 512)
        
        # Cosine similarity: dot product (all embeddings are normalized)
        similarities = embeddings_array @ query
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'path': self.paths[idx],
                'score': similarities[idx],
                'index': idx
            })
        
        return results

# Usage
store = SimpleEmbeddingStore()

# Add images
for image_path in image_paths:
    embedding = get_image_embedding(image_path)
    store.add(image_path, embedding)

# Search
query_embedding = get_image_embedding("query.jpg")
results = store.search(query_embedding, top_k=10)

for result in results:
    print(f"{result['path']}: {result['score']:.4f}")
```

### Persistent Storage with Numpy

```python
import numpy as np
import json

class PersistentEmbeddingStore:
    def __init__(self, storage_file="embeddings.npz"):
        self.storage_file = storage_file
        self.embeddings = None
        self.paths = []
    
    def add_batch(self, image_paths, embeddings_list):
        """Add multiple embeddings"""
        embeddings_array = np.array(embeddings_list)
        
        # Convert tensors to numpy if needed
        if isinstance(embeddings_array[0], torch.Tensor):
            embeddings_array = np.array([e.numpy() for e in embeddings_list])
        
        if self.embeddings is None:
            self.embeddings = embeddings_array
            self.paths = image_paths
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings_array])
            self.paths.extend(image_paths)
    
    def save(self):
        """Save to disk"""
        np.savez_compressed(self.storage_file, embeddings=self.embeddings)
        
        # Save paths separately as JSON
        with open(self.storage_file.replace('.npz', '.json'), 'w') as f:
            json.dump({'paths': self.paths}, f)
    
    def load(self):
        """Load from disk"""
        data = np.load(self.storage_file)
        self.embeddings = data['embeddings']
        
        with open(self.storage_file.replace('.npz', '.json'), 'r') as f:
            metadata = json.load(f)
            self.paths = metadata['paths']
    
    def search(self, query_embedding, top_k=5):
        """Search stored embeddings"""
        query = query_embedding.numpy() if isinstance(query_embedding, torch.Tensor) else query_embedding
        
        similarities = self.embeddings @ query
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [
            {
                'path': self.paths[idx],
                'score': float(similarities[idx]),
                'index': idx
            }
            for idx in top_indices
        ]

# Usage
store = PersistentEmbeddingStore()

# Add data
embeddings = [get_image_embedding(p) for p in image_paths]
store.add_batch(image_paths, embeddings)

# Save
store.save()

# Later, load and search
store2 = PersistentEmbeddingStore()
store2.load()
results = store2.search(query_embedding, top_k=10)
```

### Using Vector Databases (Scalable)

See the **Vector Database module** for detailed coverage. Quick example:

```python
import weaviate

# Connect to Weaviate
client = weaviate.Client("http://localhost:8080")

# Create schema
class_obj = {
    "class": "Image",
    "properties": [
        {
            "name": "path",
            "dataType": ["string"]
        },
        {
            "name": "embedding",
            "dataType": ["number[]"]
        }
    ]
}

client.schema.create_class(class_obj)

# Add images
for image_path in image_paths:
    embedding = get_image_embedding(image_path).tolist()
    
    data_obj = {
        "path": image_path,
        "embedding": embedding
    }
    
    client.data_object.create(data_obj, "Image")

# Search
query_embedding = get_image_embedding("query.jpg").tolist()

results = client.query.get("Image", ["path"]).with_near_vector({
    "vector": query_embedding,
    "distance": 0.2
}).with_limit(10).do()

for result in results['data']['Get']['Image']:
    print(result['path'])
```

---

## Advanced Topics

### Embedding Interpolation

```python
import torch
import torch.nn.functional as F

# Interpolate between two image embeddings
embedding1 = torch.randn(512)
embedding2 = torch.randn(512)

# Normalize
embedding1 = F.normalize(embedding1, p=2)
embedding2 = F.normalize(embedding2, p=2)

# Linear interpolation
steps = 5
interpolated = []

for t in np.linspace(0, 1, steps):
    # Linear mix
    mixed = (1 - t) * embedding1 + t * embedding2
    # Renormalize
    mixed = F.normalize(mixed, p=2)
    interpolated.append(mixed)

# Each interpolated embedding is semantically between the two originals
```

### Embedding Arithmetic

```python
import torch

# Given embeddings for concepts:
# embedding_cat, embedding_dog, embedding_with_hat

# Find "dog with hat":
# dog_with_hat ≈ dog + (with_hat - cat) + cat
# This sometimes works but is imprecise

cat_embedding = ...
dog_embedding = ...
cat_with_hat = ...

dog_with_hat = dog_embedding + (cat_with_hat - cat_embedding)

# Search for closest image to this computed embedding
# Results often show dogs wearing hats!
```

### Dimensionality Reduction

For visualization or efficiency:

```python
from sklearn.decomposition import PCA, UMAP
import numpy as np

embeddings = np.array(embeddings)  # (N, 512)

# PCA: Fast, linear, maintains structure
pca = PCA(n_components=64)
embeddings_64d = pca.fit_transform(embeddings)
print(f"Explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# UMAP: Slower, nonlinear, great for visualization
umap = UMAP(n_components=64)
embeddings_umap = umap.fit_transform(embeddings)

# Trade-off: accuracy vs. speed
# Usually for search, keep full dimension (512)
# For visualization, reduce to 2-3D
```

---

## Key Takeaways

1. **Image embeddings** are learned vector representations
2. **Cosine similarity** is the standard metric
3. **Normalization** ensures meaningful comparisons
4. **High-dimensional spaces** have unintuitive properties
5. **Multiple methods** exist (CLIP, ResNet, ViT) with different trade-offs
6. **Scale matters**: small datasets → in-memory, large datasets → vector DB

---

## Next Steps

1. ✅ You understand image embeddings deeply
2. → Go to `03_Cross_Modal_Retrieval.md` for applications
3. → Build the mini-project for hands-on experience

