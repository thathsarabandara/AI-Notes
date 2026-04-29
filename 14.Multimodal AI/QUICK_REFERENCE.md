# Multimodal AI - Quick Reference

## One-Page Cheat Sheet

---

## Vision + Text Models

### CLIP (Most Common)
```python
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Embed image
img_emb = model.get_image_features(**processor(images=[img], return_tensors="pt"))

# Embed text
txt_emb = model.get_text_features(**processor(text=["a cat"], return_tensors="pt"))

# Similarity
sim = torch.mm(img_emb, txt_emb.t()).item()  # 0-1
```

### BLIP (Generate Captions)
```python
from transformers import BlipProcessor, BlipForConditionalGeneration

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

inputs = processor(images=[image], text="a picture of", return_tensors="pt")
outputs = model.generate(**inputs)
caption = processor.decode(outputs[0], skip_special_tokens=True)
```

### LLaVA (Reasoning)
```python
from transformers import AutoProcessor, LlavaForConditionalGeneration

processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
model = LlavaForConditionalGeneration.from_pretrained("llava-1.5-7b-hf")

inputs = processor(text="<image>\nWhat's in this image?", images=image, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200)
response = processor.decode(outputs[0], skip_special_tokens=True)
```

---

## Image Embeddings

### Create Embeddings
```python
import torch.nn.functional as F

# Normalize for cosine similarity
embedding = F.normalize(embedding, p=2, dim=-1)

# Shape: (512,) for CLIP base-32
# Shape: (1024,) for larger models
```

### Similarity Metrics
```python
# Cosine Similarity (L2 normalized vectors)
sim = torch.dot(emb1, emb2)  # Range: [-1, 1], typically [0, 1]

# Euclidean Distance
dist = torch.norm(emb1 - emb2)  # Range: [0, ∞]

# Squared Euclidean (faster)
dist = torch.sum((emb1 - emb2) ** 2)
```

### Batch Embeddings
```python
# Many images
embeddings = []
for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    inputs = processor(images=batch, return_tensors="pt")
    embs = model.get_image_features(**inputs)
    embeddings.append(embs.cpu())
embeddings = torch.cat(embeddings, dim=0)
```

---

## Cross-Modal Retrieval

### Brute Force Search
```python
# Query embedding: (512,)
# Database: (N, 512)

similarities = torch.mm(query_emb.unsqueeze(0), db_embeddings.t())  # (1, N)
top_scores, top_indices = torch.topk(similarities[0], k=5)
```

### FAISS Search
```python
import faiss

# Create index
index = faiss.IndexHNSWFlat(512, 32)
index.add(embeddings.astype('float32'))

# Search
distances, indices = index.search(query.astype('float32').reshape(1, -1), k=5)
```

### Vector Database (Weaviate)
```python
import weaviate

client = weaviate.Client("http://localhost:8080")

# Add
obj = {"path": "image.jpg"}
client.data_object.create(obj, "Image", vector=emb.tolist())

# Search
results = client.query.get("Image", ["path"]).with_near_vector({
    "vector": query_emb.tolist()
}).with_limit(5).do()
```

---

## Complete Workflow

### 1. Initialize
```python
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
```

### 2. Embed Images
```python
images = [Image.open(p).convert('RGB') for p in image_paths]
inputs = processor(images=images, return_tensors="pt").to(device)

with torch.no_grad():
    embeddings = model.get_image_features(**inputs)
    embeddings = F.normalize(embeddings, p=2, dim=-1)
```

### 3. Query by Text
```python
query = "a fluffy cat"
inputs = processor(text=[query], return_tensors="pt").to(device)

with torch.no_grad():
    query_emb = model.get_text_features(**inputs)
    query_emb = F.normalize(query_emb, p=2, dim=-1)

similarities = torch.mm(query_emb, embeddings.t())[0]
top_scores, top_indices = torch.topk(similarities, k=5)
```

### 4. Query by Image
```python
query_img = Image.open("query.jpg").convert('RGB')
inputs = processor(images=[query_img], return_tensors="pt").to(device)

with torch.no_grad():
    query_emb = model.get_image_features(**inputs)
    query_emb = F.normalize(query_emb, p=2, dim=-1)

similarities = torch.mm(query_emb, embeddings.t())[0]
top_scores, top_indices = torch.topk(similarities, k=5)
```

---

## Model Comparison

| Model | Size | Speed | Dimension | Best For |
|-------|------|-------|-----------|----------|
| CLIP ViT-B/32 | 340MB | ⚡⚡⚡ | 512 | General retrieval |
| CLIP ViT-L/14 | 860MB | ⚡⚡ | 768 | Better accuracy |
| BLIP | 990MB | ⚡⚡ | 256 | Generation + retrieval |
| LLaVA 7B | 13GB | ⚡ | Varies | Complex reasoning |
| ResNet50 | 98MB | ⚡⚡⚡ | 2048 | General features |

---

## Common Patterns

### Caching
```python
import pickle

# Save
with open('embeddings.pkl', 'wb') as f:
    pickle.dump({
        'embeddings': embeddings,
        'paths': image_paths
    }, f)

# Load
with open('embeddings.pkl', 'rb') as f:
    data = pickle.load(f)
    embeddings = data['embeddings']
```

### Batch Processing
```python
def embed_batch(images, batch_size=32):
    all_embs = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            embs = model.get_image_features(**inputs)
        all_embs.append(embs.cpu())
    return torch.cat(all_embs, dim=0)
```

### Error Handling
```python
try:
    image = Image.open(path).convert('RGB')
    inputs = processor(images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
except Exception as e:
    print(f"Error processing {path}: {e}")
    embedding = None
```

### GPU Management
```python
# Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"

# Clear cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Mixed precision (faster)
from torch.cuda.amp import autocast
@autocast()
def embed(inputs):
    return model.get_image_features(**inputs)
```

---

## Performance Checklist

- ✅ Use GPU (`cuda`)
- ✅ Batch processing (32-64 images)
- ✅ Cache embeddings (pickle, numpy)
- ✅ Normalize embeddings (L2 normalization)
- ✅ Use FAISS for large DB (>100K images)
- ✅ Profile code (identify bottlenecks)
- ✅ Use FP16 if memory-constrained
- ✅ Precompute embeddings offline

---

## Debugging

### Low Similarities
```python
# Check: are embeddings normalized?
print(torch.norm(embedding))  # Should be ~1.0

# Re-normalize
embedding = F.normalize(embedding, p=2, dim=-1)
```

### Wrong Results
```python
# Check: same preprocessing?
# Same model for both modalities?
# Same normalization?

# Debug with known pair
text = "a cat"
image = Cat.jpg
txt_emb = embed_text(text)
img_emb = embed_image(image)
sim = torch.dot(txt_emb, img_emb)
print(sim)  # Should be high (>0.8)
```

### Slow Inference
```python
# Check batch size
# Use GPU
# Profile: torch.profiler.profile()
# Consider ONNX export for inference
```

---

## Common Commands

```bash
# Install core libraries
pip install torch torchvision transformers pillow

# GPU support
pip install torch torchvision torcuda11.8

# Search libraries
pip install faiss-cpu  # or faiss-gpu
pip install hnswlib weaviate-client

# Web interface
pip install streamlit gradio fastapi

# Data processing
pip install numpy scikit-learn

# Download model (first run)
python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"
```

---

## Resources in This Module

| File | Topics | Time |
|------|--------|------|
| 00_START_HERE.md | Overview | 5 min |
| 01_Vision_Text_Models | Architectures, implementation | 45 min |
| 02_Image_Embeddings | Technical details | 40 min |
| 03_Cross_Modal_Retrieval | Methods, optimization | 40 min |
| 04_Mini_Project | Hands-on practice | 60-90 min |

---

## Quick Decision Trees

### Which Model?
```
Do you need generation?
├─ Yes → BLIP, LLaVA
└─ No → CLIP (faster)

Do you need reasoning?
├─ Yes → LLaVA, GPT-4V
└─ No → CLIP

Do you have unlimited compute?
├─ Yes → CLIP large, LLaVA 7B
└─ No → CLIP base-32 (or ResNet50)
```

### Which Retrieval Method?
```
How many images?
├─ <100K → Brute force
├─ <100M → FAISS
└─ Any scale → Vector database

Need filtering/metadata?
├─ Yes → Vector database
└─ No → FAISS/brute force

Can build infrastructure?
├─ Yes → Vector database (Weaviate, Milvus)
└─ No → FAISS or brute force
```

---

**Need more details?** Check the full modules or the mini-project!
