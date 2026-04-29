# Vision + Text Models: Complete Guide
## From Foundations to Advanced Applications

---

## Table of Contents
1. [Fundamentals](#fundamentals)
2. [Core Concepts](#core-concepts)
3. [Major Architectures](#major-architectures)
4. [Technical Deep Dive](#technical-deep-dive)
5. [Practical Implementation](#practical-implementation)
6. [Advanced Topics](#advanced-topics)

---

## Fundamentals

### What Are Vision + Text Models?

Vision + text models are neural networks designed to process and understand **both images and text simultaneously**. They learn a shared representation space where:
- Similar images and text descriptions are close together
- Different modalities can be compared using the same metrics
- Information flows bidirectionally between vision and language

### Why Combine Vision and Text?

#### 1. **Richer Understanding**
```
Image alone: "I see a dog"
Text alone: "A golden retriever playing in a park"
Combined: Specific understanding of the scene, context, and details
```

#### 2. **Cross-Modal Applications**
- Search images using text descriptions
- Search for text using images
- Image captioning
- Visual question answering
- Product recommendations

#### 3. **Better Representations**
When trained on both modalities:
- Images learn semantic meaning from descriptions
- Text learns visual context from images
- Representations capture both "what" and "how"

### The Shared Embedding Space

The key innovation is learning a **shared embedding space**:

```
Image 1 (photo of cat)     →  [0.2, 0.8, 0.1, ..., -0.3]
Text: "fluffy orange cat"  →  [0.25, 0.75, 0.12, ..., -0.28]
                              (very close in space!)

Image 2 (photo of dog)     →  [0.7, 0.1, 0.6, ..., 0.5]
Text: "fluffy orange cat"  →  [0.2, 0.8, 0.1, ..., -0.3]
                              (far apart in space)
```

When images and text are semantically similar, their embeddings are **close in high-dimensional space**.

---

## Core Concepts

### 1. Embedding Space

An embedding space is a continuous vector space where:
- Each point represents a data item (image or text)
- Distance between points reflects semantic similarity
- Operations in the space preserve meaning

**Example dimensions**: 512, 768, 1024, or 2048 dimensions

### 2. Contrastive Learning

The training approach most vision-text models use:

```
For each image-text pair:
  1. Encode image → vector V_img
  2. Encode text → vector V_text
  3. Compute similarity between them (should be HIGH)
  4. Compute similarity to other pairs (should be LOW)
  5. Minimize loss to maximize correct matches
```

**Loss function**: Contrastive loss encourages matching pairs to be similar and non-matching pairs to be dissimilar.

### 3. Tokenization for Text

Just like LLMs, vision-text models tokenize text:
- Text: "A cat on a windowsill" → [1024, 3920, 1093, 2819, 8402]
- Each token becomes an embedding
- Multiple tokens are processed by attention mechanisms

### 4. Patch Embedding for Images

Images are divided into patches and embedded:
- Image (224×224) → 16×16 = 256 patches
- Each patch → token embedding
- Similar to treating image as a "sequence" of patches

### 5. Cross-Attention

Mechanisms that allow vision tokens to interact with text tokens:
- Vision encoder processes image patches
- Text encoder processes text tokens
- Cross-attention lets them influence each other

---

## Major Architectures

### Architecture #1: CLIP (Contrastive Language-Image Pre-training)

**Creators**: OpenAI (2021)

**Overview**: 
- Trained on 400M image-text pairs from internet
- Learned to map images and text to shared space
- Simple but powerful: two separate encoders + shared space

**Architecture**:
```
Image → Vision Transformer (ViT) → 512-dim embedding
                                        ↓
                                   Compute similarity
                                        ↓
Text → Text Transformer (BERT-like) → 512-dim embedding
```

**Key Features**:
- Uses contrastive loss during training
- Can do zero-shot classification (no fine-tuning needed)
- Very efficient inference
- Open source models available

**Typical Results**:
- ImageNet zero-shot accuracy: ~76%
- Cross-modal retrieval: >80% recall@1

**Code Example**:
```python
import torch
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Prepare inputs
image = Image.open("photo.jpg")
text = "a photo of a cat"

inputs = processor(text=[text], images=image, 
                   return_tensors="pt", padding=True)

# Get embeddings
with torch.no_grad():
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    image_embedding = outputs.image_embeds
    text_embedding = outputs.text_embeds

# Similarity score
similarity = logits_per_image.item()
```

**Strengths**:
✅ Zero-shot capabilities
✅ Extremely efficient
✅ Well-understood and documented
✅ Works well for general use cases

**Limitations**:
❌ Lower performance than specialized models
❌ Less effective for fine-grained tasks
❌ Cannot generate text or captions

---

### Architecture #2: BLIP (Bootstrapping Language-Image Pre-training)

**Creators**: Salesforce Research (2022)

**Overview**:
- More sophisticated than CLIP
- Can do retrieval AND generation
- Better at understanding visual scenes

**Key Differences from CLIP**:
- Can generate captions (not just match)
- Better visual understanding through architecture design
- Handles complex queries better

**Architecture**:
```
Image → Vision Transformer → Multimodal Fusion Module
                                       ↓
                          Can generate text output
                          Or embed for retrieval
```

**Capabilities**:
- Image-to-text: Generate captions
- Text-to-image: Retrieve matching images
- Visual question answering
- Better for dense descriptions

**Code Example**:
```python
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

image = Image.open("photo.jpg")

# Conditional image captioning
inputs = processor(image, text="a picture of", return_tensors="pt")
out = model.generate(**inputs)
caption = processor.decode(out[0], skip_special_tokens=True)
# Output: "a picture of a cat sitting on a couch"
```

**When to Use**:
- Need both retrieval and generation
- Working with complex scenes
- Want more contextual understanding

---

### Architecture #3: ViLBERT (Vision-and-Language BERT)

**Creators**: Facebook AI Research (2019)

**Overview**:
- Early influential architecture
- Separate encoders with cross-modal attention
- Strong foundation for understanding multimodal fusion

**Architecture**:
```
Image Patches → Visual BERT Encoder ←→ Cross-Attention ←→ Text BERT Encoder ← Text Tokens
        (self-attention within vision)      (between modalities)    (self-attention within text)
```

**Key Innovation**: Co-attentional Transformer Layers
- Both modalities attend to each other
- Enables joint understanding

**Used For**:
- Visual question answering (VQA)
- Image-text retrieval
- Scene understanding

---

### Architecture #4: LLaVA (Large Language and Vision Assistant)

**Overview**:
- Connects vision encoder with LLM
- Can do multimodal reasoning
- Excellent for complex visual reasoning

**Architecture**:
```
Image → Vision Encoder (CLIP) → Projection → LLM (LLaMA/Mistral)
                                              ↓
                                          Text Output
                                   (can reason over image)
```

**Example**:
```
User: "What's in this image? Describe it in detail."
Image: [uploaded photo]

LLaVA: "This image shows a busy street market..."
```

**Capabilities**:
- Complex visual reasoning
- Answering detailed questions about images
- Multi-image understanding
- Context-aware descriptions

**When to Use**:
- Need reasoning beyond simple classification
- Want conversational multimodal AI
- Working on VQA tasks

---

### Comparison Table

| Model | Training | Speed | Reasoning | Generation | Best For |
|-------|----------|-------|-----------|------------|----------|
| CLIP | Contrastive | ⚡⚡⚡ | Basic | ❌ | Fast retrieval, zero-shot |
| BLIP | Dual task | ⚡⚡ | Good | ✅ | Balanced, general purpose |
| ViLBERT | Contrastive | ⚡⚡ | Good | Limited | VQA, retrieval |
| LLaVA | LLM-based | ⚡ | Excellent | ✅ | Complex reasoning |
| GPT-4V | Proprietary | Slow | ⭐⭐⭐ | ✅ | State-of-art (closed API) |

---

## Technical Deep Dive

### Image Encoding

#### Vision Transformer (ViT)

Modern vision-text models use Vision Transformers:

**Process**:
```
Original Image (224×224×3)
    ↓
Patch Embedding (16×16 patches = 256 patches)
    ↓
Linear projection to embedding dimension
    ↓
Add positional encoding (where patches came from)
    ↓
Pass through transformer encoder blocks
    ↓
Take [CLS] token output
    ↓
Final image embedding (512 dims)
```

**Code Example**:
```python
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
import torch

# Typical preprocessing
transform = Compose([
    Resize(224),
    CenterCrop(224),
    ToTensor(),
    Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
              std=[0.26862954, 0.26130258, 0.27577711])
])

image = Image.open("photo.jpg")
image_tensor = transform(image)  # Shape: (3, 224, 224)
image_tensor = image_tensor.unsqueeze(0)  # Add batch dim: (1, 3, 224, 224)

# Through ViT
image_embedding = vision_model(image_tensor)  # Output: (1, 512)
```

**Why Patches?**
- ✅ More efficient than pixel-level processing
- ✅ Parallels natural language tokenization
- ✅ Captures both local and global features
- ✅ Handles different resolutions

### Text Encoding

#### BERT-like Text Encoders

```
Text: "a fluffy orange cat"
    ↓
Tokenization: [101, 1037, 16592, 2582, 4937, 102]
(101=CLS, 102=SEP)
    ↓
Token embeddings (768 dims each)
    ↓
Add positional embeddings
    ↓
Transformer encoder blocks with self-attention
    ↓
Take [CLS] token representation
    ↓
Final text embedding (512 dims after projection)
```

**Key Differences from Vision**:
- Text is sequential (order matters)
- Uses different positional encoding
- Attention mechanism sees all tokens at once (unlike RNNs)

### Similarity Computation

Once both modalities are embedded, we compute similarity:

```python
# L2 normalized embeddings
image_embed = F.normalize(image_embedding, p=2, dim=-1)  # (1, 512)
text_embed = F.normalize(text_embedding, p=2, dim=-1)    # (1, 512)

# Cosine similarity (dot product of normalized vectors)
similarity = torch.mm(image_embed, text_embed.t())  # (1, 1)
similarity_score = similarity.item()

# Typical range: [0, 1]
# 1.0 = identical
# 0.5 = neutral
# 0.0 = opposite
```

### Loss Functions

#### Contrastive Loss (Used in CLIP)

```python
import torch.nn.functional as F

# Batch of N images and N texts (matched pairs)
image_embeddings = model.encode_images(images)  # (N, 512)
text_embeddings = model.encode_text(texts)      # (N, 512)

# Normalize
image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)

# Compute similarity matrix (N×N)
logits = torch.matmul(image_embeddings, text_embeddings.t())

# Temperature scaling (makes model more confident)
logits = logits / temperature  # temperature = 0.07 typically

# Create labels: diagonal should have high scores
labels = torch.arange(N)

# Loss: make diagonal elements high, off-diagonal low
loss_img = F.cross_entropy(logits, labels)           # image-to-text
loss_txt = F.cross_entropy(logits.t(), labels)       # text-to-image
loss = (loss_img + loss_txt) / 2
```

**How it works**:
- Positive pair (image and its text): Should have high similarity ✅
- Negative pairs (image with other texts): Should have low similarity ✅
- Model is pushed to learn meaningful representations

---

## Practical Implementation

### Setup

```bash
# Install required libraries
pip install torch torchvision
pip install transformers pillow
pip install numpy scipy

# Optional: GPU support
pip install torch torchvision torcuda11.8
```

### Example 1: Simple Image-Text Matching

```python
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load image
image = Image.open("cat.jpg")

# Compare with multiple descriptions
descriptions = [
    "a cat sitting on a couch",
    "a dog running in a park",
    "a bird flying in the sky",
    "a fluffy tabby cat"
]

# Process
inputs = processor(text=descriptions, images=[image]*len(descriptions), 
                   return_tensors="pt", padding=True).to(device)

# Get predictions
with torch.no_grad():
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image

# Softmax to get probabilities
probabilities = F.softmax(logits_per_image[0], dim=-1)

# Display results
for desc, prob in zip(descriptions, probabilities):
    print(f"{desc}: {prob.item():.2%}")

# Output:
# a cat sitting on a couch: 98.5%
# a fluffy tabby cat: 0.8%
# a dog running in a park: 0.5%
# a bird flying in the sky: 0.2%
```

### Example 2: Batch Processing

```python
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import glob

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load multiple images
image_paths = glob.glob("images/*.jpg")
images = [Image.open(path) for path in image_paths]

# Text query
query = "a cat"

# Process batch
inputs = processor(text=[query]*len(images), images=images,
                   return_tensors="pt", padding=True).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    image_embeddings = outputs.image_embeds     # (N, 512)
    text_embedding = outputs.text_embeds[0]     # (512,)

# Compute similarities
image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
text_embedding = F.normalize(text_embedding, p=2, dim=-1)

similarities = torch.matmul(image_embeddings, text_embedding)

# Sort and display top matches
sorted_indices = torch.argsort(similarities, descending=True)
for rank, idx in enumerate(sorted_indices[:5]):
    score = similarities[idx].item()
    print(f"{rank+1}. {image_paths[idx]}: {score:.3f}")
```

### Example 3: Custom Embedding Storage

```python
import torch
import numpy as np
import pickle
from transformers import CLIPModel, CLIPProcessor

class ImageEmbeddingStore:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.embeddings = {}
        self.paths = {}
    
    def add_image(self, path):
        """Add image and store its embedding"""
        image = Image.open(path)
        inputs = self.processor(images=[image], return_tensors="pt").to(device)
        
        with torch.no_grad():
            embedding = self.model.get_image_features(**inputs)
            embedding = F.normalize(embedding, p=2, dim=-1)
        
        # Store
        key = path
        self.embeddings[key] = embedding.cpu().numpy()
        self.paths[key] = path
    
    def add_batch(self, paths):
        """Add multiple images"""
        for path in paths:
            self.add_image(path)
    
    def search(self, text_query, top_k=5):
        """Search images by text"""
        inputs = self.processor(text=[text_query], return_tensors="pt").to(device)
        
        with torch.no_grad():
            text_embedding = self.model.get_text_features(**inputs)
            text_embedding = F.normalize(text_embedding, p=2, dim=-1)
        
        # Compare with all stored embeddings
        text_embedding = text_embedding.cpu().numpy()
        similarities = []
        
        for key, img_emb in self.embeddings.items():
            similarity = np.dot(text_embedding[0], img_emb[0])
            similarities.append((key, similarity))
        
        # Sort and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def save(self, filename):
        """Persist embeddings"""
        with open(filename, 'wb') as f:
            pickle.dump({
                'embeddings': self.embeddings,
                'paths': self.paths
            }, f)
    
    def load(self, filename):
        """Load embeddings"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.embeddings = data['embeddings']
            self.paths = data['paths']

# Usage
store = ImageEmbeddingStore()
store.add_batch(glob.glob("images/*.jpg"))

# Search
results = store.search("a cat", top_k=3)
for path, score in results:
    print(f"{path}: {score:.3f}")

# Save for later
store.save("image_embeddings.pkl")
```

---

## Advanced Topics

### 1. Fine-tuning for Specific Domains

```python
import torch
from torch.optim import Adam
from torch.nn import CrossEntropyLoss

def fine_tune_clip(model, processor, train_loader, num_epochs=3):
    """Fine-tune CLIP on domain-specific data"""
    
    optimizer = Adam(model.parameters(), lr=1e-5)
    loss_fn = CrossEntropyLoss()
    
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        
        for images, texts in train_loader:
            # Process
            inputs = processor(text=texts, images=images, 
                             return_tensors="pt", padding=True)
            
            # Forward
            outputs = model(**inputs)
            logits = outputs.logits_per_image
            
            # Labels: diagonal elements
            labels = torch.arange(len(images))
            
            # Loss
            loss = loss_fn(logits, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
    
    return model
```

### 2. Multi-GPU Inference

```python
import torch
from torch.nn import DataParallel

# Single GPU
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda:0")

# Multiple GPUs
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
model = DataParallel(model, device_ids=[0, 1, 2, 3])
model = model.cuda()

# Inference works the same way
```

### 3. Quantization for Efficiency

```python
import torch
from torch.quantization import quantize_dynamic

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

# Quantize (reduces model size by ~75%)
quantized_model = quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

# Use quantized model
# 4x faster, 75% smaller
```

### 4. Handling Different Image Sizes

```python
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop

def resize_image(image_path, target_size=224):
    """Resize image while preserving aspect ratio"""
    img = Image.open(image_path)
    
    # Calculate new size
    ratio = target_size / min(img.size)
    new_size = tuple(int(x * ratio) for x in img.size)
    
    # Resize and crop
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    img = CenterCrop(target_size)(img)
    
    return img
```

---

## Key Takeaways

1. **Vision + Text models** learn shared embeddings for both modalities
2. **CLIP** is the standard: efficient, zero-shot capable, well-understood
3. **Contrastive learning** makes matching pairs similar, non-matching pairs different
4. **Transformer architectures** work for both vision (patches) and text (tokens)
5. **Similarity search** in embedding space enables powerful applications
6. **Fine-tuning** adapts pre-trained models to specific domains

---

## Common Pitfalls & Solutions

| Problem | Solution |
|---------|----------|
| Low similarity scores | Normalize embeddings before computing similarity |
| Slow inference | Use ONNX export, quantization, or batching |
| Inconsistent results | Preprocess images identically every time |
| Overfitting when fine-tuning | Use lower learning rate, early stopping, data augmentation |
| GPU out of memory | Reduce batch size or use gradient accumulation |

---

## Next Steps

1. ✅ You understand vision-text architectures
2. → Go to `02_Image_Embeddings.md` for technical deep dive
3. → Go to `03_Cross_Modal_Retrieval.md` for applications
4. → Build `04_Mini_Project_Image_Search_System.md`

