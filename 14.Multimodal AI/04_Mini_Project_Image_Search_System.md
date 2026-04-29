# Mini-Project: Image Search System
## Building a Complete Cross-Modal Search Engine (1-1.5 Hours)

---

## Project Overview

Build a **fully functional image search system** that allows:
- 🔍 Search images using text descriptions
- 🔍 Search for similar images using image query
- 🔍 Get image recommendations based on keywords

**Time**: 1-1.5 hours  
**Difficulty**: Intermediate  
**Technologies**: Python, PyTorch, CLIP, Streamlit

---

## What You'll Build

```
┌─────────────────────────────────────────┐
│   Image Search Engine                   │
│                                         │
│  Powered by CLIP Model                  │
│  Cross-Modal Retrieval                  │
└─────────────────────────────────────────┘
         ↓                           ↓
    Text Query              Image Upload
    "fluffy cat"            [cat.jpg]
         ↓                           ↓
    Embed Text              Embed Image
    [512 dims]              [512 dims]
         ↓                           ↓
         └───────────┬────────────────┘
                     ↓
            Search Image Database
            (Cosine Similarity)
                     ↓
        Return Top-5 Matching Images
         [img1.jpg, img2.jpg, ...]
```

---

## Project Structure

```
image-search-engine/
├── app.py                          # Main Streamlit app
├── search_engine.py                # Core search logic
├── requirements.txt                # Dependencies
├── data/
│   ├── images/                     # Sample images
│   │   ├── cat_1.jpg
│   │   ├── dog_1.jpg
│   │   └── ... (download these)
│   └── embeddings.pkl              # Cached embeddings
└── README.md                       # Documentation
```

---

## Step 1: Setup & Dependencies

### 1.1 Create Project Directory

```bash
mkdir image-search-engine
cd image-search-engine
```

### 1.2 Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 1.3 Create requirements.txt

```txt
torch==2.0.1
torchvision==0.15.2
transformers==4.30.2
pillow==9.5.0
streamlit==1.24.0
numpy==1.24.3
scikit-learn==1.2.2
```

### 1.4 Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 2: Core Search Engine

Create `search_engine.py`:

```python
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from pathlib import Path
import pickle
import numpy as np
from typing import List, Dict, Tuple
import os

class ImageSearchEngine:
    """Cross-modal image search engine using CLIP"""
    
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        """Initialize model and processor"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Storage
        self.embeddings = None
        self.paths = []
        self.cache_file = "embeddings.pkl"
    
    def embed_image(self, image: Image.Image) -> torch.Tensor:
        """Convert image to embedding"""
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_image_features(**inputs)
        
        # Normalize for cosine similarity
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding[0].cpu()
    
    def embed_text(self, text: str) -> torch.Tensor:
        """Convert text to embedding"""
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_text_features(**inputs)
        
        # Normalize for cosine similarity
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding[0].cpu()
    
    def embed_batch_images(self, image_paths: List[str], batch_size: int = 32) -> torch.Tensor:
        """Embed multiple images efficiently"""
        all_embeddings = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            images = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    images.append(img)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
            
            if images:
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    embeddings = self.model.get_image_features(**inputs)
                
                embeddings = F.normalize(embeddings, p=2, dim=-1)
                all_embeddings.append(embeddings.cpu())
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        return torch.tensor([])
    
    def load_images_from_folder(self, folder_path: str) -> None:
        """Load and embed all images from folder"""
        folder = Path(folder_path)
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
        image_paths = [
            str(p) for p in folder.rglob('*')
            if p.suffix.lower() in image_extensions
        ]
        
        if not image_paths:
            print(f"No images found in {folder_path}")
            return
        
        print(f"Found {len(image_paths)} images")
        
        # Embed all images
        print("Embedding images...")
        embeddings = self.embed_batch_images(image_paths)
        
        self.embeddings = embeddings
        self.paths = image_paths
        
        print(f"Loaded {len(self.paths)} image embeddings")
    
    def search_by_text(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search images by text query"""
        if self.embeddings is None or len(self.embeddings) == 0:
            return []
        
        # Embed query
        query_embedding = self.embed_text(query)
        
        # Compute similarities
        similarities = torch.mm(query_embedding.unsqueeze(0), self.embeddings.t())[0]
        
        # Get top-k
        top_scores, top_indices = torch.topk(similarities, k=min(top_k, len(similarities)))
        
        results = []
        for idx, score in zip(top_indices, top_scores):
            results.append({
                'path': self.paths[idx],
                'score': score.item(),
                'similarity': f"{score.item():.2%}"
            })
        
        return results
    
    def search_by_image(self, image_path: str, top_k: int = 5) -> List[Dict]:
        """Search for similar images"""
        if self.embeddings is None or len(self.embeddings) == 0:
            return []
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image: {e}")
            return []
        
        # Embed query image
        query_embedding = self.embed_image(image)
        
        # Compute similarities
        similarities = torch.mm(query_embedding.unsqueeze(0), self.embeddings.t())[0]
        
        # Get top-k+1 (to skip the query itself if it's in database)
        top_scores, top_indices = torch.topk(similarities, k=min(top_k + 1, len(similarities)))
        
        results = []
        for idx, score in zip(top_indices, top_scores):
            # Skip if it's the same image as query
            if abs(os.path.getsize(self.paths[idx]) - os.path.getsize(image_path)) < 100:
                if self.paths[idx] == image_path:
                    continue
            
            results.append({
                'path': self.paths[idx],
                'score': score.item(),
                'similarity': f"{score.item():.2%}"
            })
        
        return results[:top_k]
    
    def save_embeddings(self, filename: str = "embeddings.pkl") -> None:
        """Save embeddings to disk"""
        data = {
            'embeddings': self.embeddings,
            'paths': self.paths
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Embeddings saved to {filename}")
    
    def load_embeddings(self, filename: str = "embeddings.pkl") -> bool:
        """Load embeddings from disk"""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            
            self.embeddings = data['embeddings']
            self.paths = data['paths']
            
            print(f"Loaded {len(self.paths)} embeddings from {filename}")
            return True
        except FileNotFoundError:
            print(f"No embeddings file found: {filename}")
            return False
    
    def get_statistics(self) -> Dict:
        """Get statistics about loaded data"""
        return {
            'total_images': len(self.paths) if self.paths else 0,
            'embedding_dimension': self.embeddings.shape[1] if self.embeddings is not None else 0,
            'device': self.device,
            'model': 'CLIP ViT-Base-32'
        }
```

---

## Step 3: Build Web Interface

Create `app.py` using Streamlit:

```python
import streamlit as st
from PIL import Image
from search_engine import ImageSearchEngine
import os
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Image Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .search-result {
        border-radius: 10px;
        border: 1px solid #e1e4e8;
        padding: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'engine' not in st.session_state:
    st.session_state.engine = None
    st.session_state.initialized = False

def initialize_engine():
    """Initialize the search engine"""
    with st.spinner("Loading model..."):
        engine = ImageSearchEngine()
        
        # Try to load from cache first
        if engine.load_embeddings("data/embeddings.pkl"):
            st.session_state.engine = engine
            st.session_state.initialized = True
            return True
        
        # If cache doesn't exist, load and embed images
        image_folder = "data/images"
        if os.path.exists(image_folder) and os.listdir(image_folder):
            engine.load_images_from_folder(image_folder)
            engine.save_embeddings("data/embeddings.pkl")
            st.session_state.engine = engine
            st.session_state.initialized = True
            return True
        
        return False

# Title
st.title("🔍 Image Search Engine")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Initialize
    if st.button("Load Search Engine", use_container_width=True):
        if initialize_engine():
            st.success("✅ Search engine ready!")
        else:
            st.error("❌ Failed to load. Ensure images are in `data/images/`")
    
    st.markdown("---")
    
    # Statistics
    if st.session_state.engine and st.session_state.initialized:
        st.subheader("📊 Statistics")
        stats = st.session_state.engine.get_statistics()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Images Loaded", stats['total_images'])
            st.metric("Device", stats['device'].upper())
        with col2:
            st.metric("Embedding Dim", stats['embedding_dimension'])
            st.metric("Model", stats['model'])
    
    st.markdown("---")
    
    # Info
    st.subheader("ℹ️ About")
    st.info("""
    This search engine uses **CLIP** (Contrastive Language-Image Pre-training) 
    to understand both images and text in a shared embedding space.
    
    **Features:**
    - Text-to-Image search
    - Image-to-Image search
    - Fast similarity matching
    """)

# Main content
if not st.session_state.initialized:
    st.warning("👈 Click 'Load Search Engine' in the sidebar to get started")
else:
    # Tabs for different search types
    tab1, tab2, tab3 = st.tabs(["📝 Text Search", "🖼️ Image Search", "📊 Explore"])
    
    # Tab 1: Text Search
    with tab1:
        st.subheader("Search by Text Description")
        st.markdown("Describe what you're looking for, and we'll find similar images!")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Enter search query:",
                placeholder="e.g., 'a fluffy cat', 'a dog playing', 'sunset'",
                key="text_query"
            )
        
        with col2:
            top_k = st.slider("Results", 1, 10, 5, key="text_topk")
        
        if query:
            with st.spinner("🔍 Searching..."):
                results = st.session_state.engine.search_by_text(query, top_k=top_k)
            
            if results:
                st.success(f"Found {len(results)} matching images")
                
                # Display results in grid
                cols = st.columns(3)
                for i, result in enumerate(results):
                    with cols[i % 3]:
                        try:
                            img = Image.open(result['path'])
                            st.image(img, use_column_width=True)
                            st.markdown(f"""
                            **Similarity:** {result['similarity']}  
                            📁 `{Path(result['path']).name}`
                            """)
                        except Exception as e:
                            st.error(f"Error loading image: {e}")
            else:
                st.info("No results found. Try a different query!")
    
    # Tab 2: Image Search
    with tab2:
        st.subheader("Search by Image Similarity")
        st.markdown("Upload an image to find similar images in the database!")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png", "gif", "webp"],
                key="image_upload"
            )
        
        with col2:
            top_k = st.slider("Results", 1, 10, 5, key="image_topk")
        
        if uploaded_file is not None:
            # Save uploaded image temporarily
            temp_image_path = "temp_upload.jpg"
            with open(temp_image_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Display uploaded image
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Your Image")
                img = Image.open(temp_upload_path)
                st.image(img, use_column_width=True)
            
            # Search
            with st.spinner("🔍 Searching for similar images..."):
                results = st.session_state.engine.search_by_image(temp_image_path, top_k=top_k)
            
            with col2:
                st.subheader("Similar Images")
                
                if results:
                    st.success(f"Found {len(results)} similar images")
                    
                    for i, result in enumerate(results, 1):
                        try:
                            img = Image.open(result['path'])
                            st.image(img, use_column_width=True)
                            st.markdown(f"""
                            **Match #{i}** | Similarity: {result['similarity']}  
                            📁 `{Path(result['path']).name}`
                            """)
                        except Exception as e:
                            st.error(f"Error loading image: {e}")
                else:
                    st.info("No similar images found")
    
    # Tab 3: Explore
    with tab3:
        st.subheader("📊 Explore Database")
        st.markdown("Browse all images in the database")
        
        if st.session_state.engine.paths:
            # Sample images
            num_samples = min(12, len(st.session_state.engine.paths))
            import random
            sample_indices = random.sample(range(len(st.session_state.engine.paths)), num_samples)
            
            cols = st.columns(4)
            for i, idx in enumerate(sample_indices):
                path = st.session_state.engine.paths[idx]
                with cols[i % 4]:
                    try:
                        img = Image.open(path)
                        st.image(img, use_column_width=True)
                        st.caption(Path(path).name)
                    except Exception as e:
                        st.error(f"Error: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🚀 Powered by <b>CLIP</b> • Built with <b>Streamlit</b></p>
    <p style='font-size: 12px; color: gray;'>
        Cross-Modal Image Search Engine
    </p>
</div>
""", unsafe_allow_html=True)
```

---

## Step 4: Prepare Sample Data

### 4.1 Create Data Folder

```bash
mkdir -p data/images
```

### 4.2 Download Sample Images

You can use images from Unsplash (free, high-quality):

```python
# download_images.py
import requests
from pathlib import Path
import time

# Unsplash API (free, no key needed for basic usage)
queries = [
    "cat",
    "dog",
    "bird",
    "sunset",
    "mountain",
    "beach",
    "forest",
    "flower",
    "person",
    "car"
]

# Create directory
Path("data/images").mkdir(parents=True, exist_ok=True)

for query in queries:
    # Using a simple download approach (free images)
    url = f"https://source.unsplash.com/400x400/?{query}"
    
    response = requests.get(url, timeout=10)
    
    if response.status_code == 200:
        filename = f"data/images/{query}_{int(time.time())}.jpg"
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"Downloaded: {filename}")
    
    time.sleep(0.5)  # Rate limiting

print("Done!")
```

**Or manually**:
1. Go to https://unsplash.com
2. Download 10-15 diverse images
3. Save to `data/images/`

---

## Step 5: Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## Step 6: Testing

### Test Text Search
```
Queries to try:
- "a cat sleeping"
- "a dog running"
- "a beautiful sunset"
- "a mountain landscape"
- "a person walking"
```

### Test Image Search
1. Upload one of your images
2. See which other images are most similar

---

## Extension Ideas (If Time Permits)

### 1. Add Metadata

```python
# Modify search_engine.py
def add_metadata(self, path: str, tags: List[str]):
    """Add tags/metadata to images"""
    if not hasattr(self, 'metadata'):
        self.metadata = {}
    self.metadata[path] = tags

def search_with_filters(self, query: str, tag_filter: str = None, top_k: int = 5):
    """Search with keyword filtering"""
    results = self.search_by_text(query, top_k=top_k*2)
    
    if tag_filter:
        results = [r for r in results if tag_filter in self.metadata.get(r['path'], [])]
    
    return results[:top_k]
```

### 2. Add Batch Processing

```python
def batch_upload(self, folder: str):
    """Upload and embed multiple images at once"""
    self.load_images_from_folder(folder)
    self.save_embeddings()
```

### 3. Add Performance Metrics

```python
def benchmark(self):
    """Test performance"""
    import time
    
    # Test text embedding
    start = time.time()
    for _ in range(10):
        self.embed_text("test query")
    text_time = (time.time() - start) / 10
    
    # Test image search
    start = time.time()
    self.search_by_text("test", top_k=5)
    search_time = time.time() - start
    
    print(f"Text embedding: {text_time*1000:.2f}ms")
    print(f"Search: {search_time*1000:.2f}ms")
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of memory | Use smaller batch size or CPU |
| Slow inference | Add GPU support, reduce image size |
| No images found | Ensure `data/images/` exists with images |
| Model download fails | Check internet, try `transformers-cli` |
| Streamlit crashes | Clear cache: `streamlit cache clear` |

---

## What You've Learned

✅ **Vision-Text Models**: How CLIP works  
✅ **Image Embeddings**: Creating and comparing vectors  
✅ **Cross-Modal Retrieval**: Searching across modalities  
✅ **Web Interface**: Building with Streamlit  
✅ **Performance Optimization**: Batching, caching  
✅ **Real-World Application**: Complete search system  

---

## Next Steps

1. **Deploy**: Use Streamlit Cloud (free)
2. **Scale**: Add a vector database (Weaviate, Milvus)
3. **Improve**: Fine-tune model on your data
4. **Enhance**: Add multimodal models (BLIP, LLaVA)

---

## Resources

- [CLIP Paper](https://arxiv.org/abs/2103.14030)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Documentation](https://pytorch.org/docs)

---

## Congratulations! 🎉

You've successfully built a cross-modal image search engine!

Next: Explore advanced topics or deploy to production.
