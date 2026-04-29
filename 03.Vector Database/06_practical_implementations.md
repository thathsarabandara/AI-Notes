# Vector Databases: Practical Implementations

## Table of Contents
1. [Pinecone](#pinecone)
2. [Weaviate](#weaviate)
3. [FAISS](#faiss)
4. [Comparison](#comparison)
5. [Getting Started](#getting-started)

---

## Pinecone

### Overview
- **Type**: Managed cloud vector database
- **Best for**: Production deployments, easy scaling
- **Hosting**: Cloud-only (Pinecone manages infrastructure)
- **Ease**: Very easy to use (fully managed)
- **Cost**: Pay-as-you-go ($0.04-$0.70 per hour depending on tier)

### Key Features
✓ Serverless (auto-scaling)
✓ Hybrid search support (vector + keyword)
✓ Metadata filtering
✓ Namespaces for multi-tenancy
✓ Real-time index updates
✓ 99.95% uptime SLA

### Setup & Installation
```bash
# Install client
pip install pinecone-client

# Create Pinecone account at pinecone.io
# Get API key from dashboard
```

### Basic Usage
```python
from pinecone import Pinecone

# Initialize
pc = Pinecone(api_key="your-api-key")

# List/Create index
indexes = pc.list_indexes()
index = pc.Index("my-index")  # or create_index()

# Upsert vectors
vectors = [
    {"id": "1", "values": [0.1, 0.2, 0.3], "metadata": {"text": "Hello"}},
    {"id": "2", "values": [0.2, 0.3, 0.4], "metadata": {"text": "World"}}
]
index.upsert(vectors=vectors)

# Search
results = index.query(
    vector=[0.1, 0.2, 0.3],
    top_k=5,
    include_metadata=True
)

# Delete
index.delete(ids=["1"])
```

### Advanced Features
```python
# Metadata filtering
results = index.query(
    vector=query_vec,
    top_k=10,
    filter={
        "category": {"$eq": "electronics"},
        "price": {"$lte": 100}
    },
    include_metadata=True
)

# Namespaces (multi-tenant)
index.upsert(vectors=vectors, namespace="user-123")
index.query(vector=query_vec, namespace="user-123")

# Update with batch operations
index.upsert([...], async_req=True)
```

### Pricing
```
Starter:     Free (1 project, 1M vectors)
Standard:    Pay-as-you-go (~$0.04/hour)
Pro:         ~$0.70/hour (dedicated replicas)
Enterprise:  Custom pricing
```

### Pros & Cons
**Pros:**
- Zero infrastructure management
- Auto-scaling
- Hybrid search built-in
- Great documentation
- Easy to use

**Cons:**
- Cloud-only (no self-hosted option)
- Vendor lock-in
- Can be expensive at scale
- Limited control over indexing parameters

---

## Weaviate

### Overview
- **Type**: Open-source, self-hosted or managed cloud
- **Best for**: Flexibility, custom deployments, open-source preference
- **Hosting**: Self-hosted (Docker) or managed cloud (Weaviate Cloud)
- **Ease**: Moderate (more config than Pinecone, more control than FAISS)
- **Cost**: Free (self-hosted) or managed plans

### Key Features
✓ GraphQL API (powerful, flexible)
✓ Hybrid search (vector + keyword BM25)
✓ Multi-model support (text, image, audio)
✓ Semantic classification
✓ Generative search (with LLMs)
✓ Self-hosted or managed

### Setup & Installation
```bash
# Using Docker (easiest for self-hosted)
docker run -d -p 8080:8080 --name weaviate \
  -e AUTHENTICATION_APIKEY_ENABLED='true' \
  -e AUTHENTICATION_APIKEY_ALLOWED_KEYS='demo' \
  -e AUTHENTICATION_APIKEY_USERS='demo' \
  semitechnologies/weaviate:latest

# Or cloud managed at weaviate.io

# Install Python client
pip install weaviate-client
```

### Basic Usage
```python
import weaviate
from weaviate.classes.query import HybridFusion

client = weaviate.connect_to_local(auth_credentials=
    weaviate.auth.AuthApiKey("demo")
)

# Define schema
client.collections.delete("Document")  # if exists
client.collections.create(
    name="Document",
    properties=[
        weaviate.classes.config.Property(
            name="text",
            data_type=weaviate.classes.config.DataType.TEXT,
        ),
        weaviate.classes.config.Property(
            name="category",
            data_type=weaviate.classes.config.DataType.TEXT,
        ),
    ],
    vectorizer_config=weaviate.classes.config.Configure.Vectorizer.text2vec_openai(),
)

collection = client.collections.get("Document")

# Add data
collection.data.insert({
    "text": "Machine learning is awesome",
    "category": "AI"
})

# Search (vector only)
results = collection.query.near_text(
    query="What is ML?",
    limit=5
)

# Hybrid search (vector + keyword)
results = collection.query.hybrid(
    query="machine learning frameworks",
    alpha=0.5,  # 0.5 = equal weight vector & keyword
    limit=5,
    fusion_type=HybridFusion.RELATIVE_SCORE
)

# With metadata filtering
results = collection.query.near_text(
    query="AI topics",
    limit=5,
    where=weaviate.classes.query.Filter.by_property("category").equal("AI")
)
```

### Advanced Features
```python
# Generative search (with LLM)
from weaviate.classes.query import Metrics

results = collection.query.near_text(
    query="machine learning",
    limit=5,
    generative_search=weaviate.classes.query.Generative(
        single_prompt="Summarize in one sentence: {text}"
    )
)

# Get generated responses
for item in results.objects:
    print(item.generated)

# Vector search with ranking
results = collection.query.near_text(
    query="ML frameworks",
    limit=5,
    distance_metric=Metrics.COSINE
)

# Aggregation
agg = collection.aggregate.over_all(
    group_by="category",
).with_groupBy_count().do()
```

### Weaviate Cloud Service
```python
# Connect to managed Weaviate Cloud
client = weaviate.connect_to_wcs(
    cluster_url="https://your-cluster-url.weaviate.network",
    auth_credentials=weaviate.auth.AuthApiKey("your-api-key"),
)
```

### Pros & Cons
**Pros:**
- Open-source, self-hosted option
- GraphQL API (powerful, flexible)
- Hybrid search excellent
- Generative search built-in
- Good documentation
- Active community

**Cons:**
- More complex setup than Pinecone
- GraphQL learning curve
- Requires more configuration
- Self-hosting needs DevOps knowledge

---

## FAISS (Facebook AI Similarity Search)

### Overview
- **Type**: Library, not a full database
- **Best for**: Research, offline search, high performance
- **Hosting**: Local machine or your own server
- **Ease**: Hard (more engineering needed)
- **Cost**: Free, open-source

### Key Features
✓ Extremely fast (optimized C++ with Python bindings)
✓ In-memory indexing
✓ Multiple index types (HNSW, IVF, PQ, etc.)
✓ GPU support (FAISS on GPU)
✓ No external dependencies
✓ Great for research/prototyping

### Installation
```bash
# CPU version
pip install faiss-cpu

# GPU version (if CUDA available)
pip install faiss-gpu
```

### Basic Usage
```python
import faiss
import numpy as np

# Create sample vectors
vectors = np.random.random((10000, 128)).astype('float32')
query = np.random.random((5, 128)).astype('float32')

# Flat index (brute force, perfect accuracy)
index = faiss.IndexFlatL2(128)  # 128 = dimension
index.add(vectors)
distances, indices = index.search(query, k=5)

print(f"Distances: {distances}")
print(f"Indices: {indices}")
```

### Different Index Types
```python
import faiss

dim = 128  # embedding dimension
vectors = np.random.random((100000, dim)).astype('float32')

# 1. Flat (brute force)
index = faiss.IndexFlatL2(dim)
index.add(vectors)

# 2. IVF (clustering-based)
nlist = 100  # number of clusters
quantizer = faiss.IndexFlatL2(dim)
index = faiss.IndexIVFFlat(quantizer, dim, nlist)
index.train(vectors)  # Must train!
index.add(vectors)
index.nprobe = 10  # How many clusters to search

# 3. HNSW (graph-based, good for similarity)
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L2)
index.add(vectors)

# 4. Product Quantization (memory efficient)
m = 8  # number of subquantizers
nbits = 8  # bits per code
index = faiss.IndexPQ(dim, m, nbits)
index.train(vectors)
index.add(vectors)

# 5. Combo: IVF + PQ (speed + memory)
quantizer = faiss.IndexPQ(dim, m, nbits)
index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits)
index.train(vectors)
index.add(vectors)
```

### Adding Metadata
```python
# FAISS doesn't store metadata natively
# Store separately and map back

import sqlite3

# Store vectors in FAISS
index = faiss.IndexFlatL2(128)
index.add(vectors)

# Store metadata in SQLite
conn = sqlite3.connect('metadata.db')
cursor = conn.cursor()

cursor.execute('''
    CREATE TABLE IF NOT EXISTS docs (
        id INTEGER PRIMARY KEY,
        text TEXT,
        category TEXT,
        created_at TIMESTAMP
    )
''')

for idx, doc in enumerate(documents):
    cursor.execute(
        'INSERT INTO docs VALUES (?, ?, ?, ?)',
        (idx, doc['text'], doc['category'], doc['created_at'])
    )

conn.commit()

# During search, retrieve both
distances, indices = index.search(query, k=5)
for idx in indices[0]:
    cursor.execute('SELECT * FROM docs WHERE id = ?', (idx,))
    metadata = cursor.fetchone()
    print(f"Vector {idx}: {metadata}")
```

### GPU Support
```python
import faiss

# Create GPU index
res = faiss.StandardGpuResources()
cpu_index = faiss.IndexFlatL2(128)
gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)  # GPU 0

# Use like normal
gpu_index.add(vectors)
distances, indices = gpu_index.search(query, k=5)
```

### Performance Tips
```python
# 1. Use appropriate index for your data size
# < 100k: Flat
# 100k-10M: IVF or HNSW
# > 10M: IVF + PQ

# 2. Quantization for memory
index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits)

# 3. Batch search (faster than single)
distances, indices = index.search(queries_batch, k=5)

# 4. Use GPU for large-scale
gpu_index = faiss.index_cpu_to_gpu(res, 0, index)

# 5. Save/load index
faiss.write_index(index, "my_index.faiss")
index = faiss.read_index("my_index.faiss")
```

### Pros & Cons
**Pros:**
- Extremely fast (C++ optimized)
- Free and open-source
- Great for research
- GPU support
- Maximum control

**Cons:**
- Library, not a full database
- No built-in metadata storage
- No built-in keyword search
- Requires engineering effort
- Need to manage scalability yourself

---

## Comparison

```
Feature          │ Pinecone   │ Weaviate    │ FAISS
─────────────────┼────────────┼─────────────┼──────────
Ease of Use      │ Very Easy  │ Moderate    │ Hard
Speed            │ Good       │ Good        │ Excellent
Scalability      │ Managed    │ Manual      │ Manual
Self-hosted      │ ✗          │ ✓           │ ✓
Cloud Managed    │ ✓          │ ✓           │ ✗
Hybrid Search    │ ✓          │ ✓           │ ✗
Metadata         │ ✓          │ ✓           │ Manual
Cost             │ Paid       │ Free/Paid   │ Free
Setup Time       │ Minutes    │ Hours       │ Days
Production-Ready │ ✓✓         │ ✓           │ ~
Scale (max)      │ Billions   │ Billions    │ 100M+
Control          │ Limited    │ High        │ Maximum
```

### Choosing the Right Tool

**Choose Pinecone if:**
- ✓ Want production-ready with no DevOps
- ✓ Building commercial product
- ✓ Need managed scalability
- ✓ Budget available

**Choose Weaviate if:**
- ✓ Want self-hosted option
- ✓ Need hybrid search
- ✓ Want GraphQL flexibility
- ✓ Open-source preference
- ✓ Cost-conscious

**Choose FAISS if:**
- ✓ Doing research/prototyping
- ✓ Need maximum performance
- ✓ Dataset < 100M vectors
- ✓ Building custom system
- ✓ Free solution needed

---

## Getting Started

### Pinecone Quickstart
```python
from pinecone import Pinecone
import openai

pc = Pinecone(api_key="xxx")
index = pc.Index("quickstart")

# Prepare data
texts = ["Hello world", "Goodbye world"]
embeddings = [
    openai.Embedding.create(input=text, model="text-embedding-3-small")
    for text in texts
]

# Upsert
vectors = [
    {"id": str(i), "values": emb['data'][0]['embedding'], 
     "metadata": {"text": texts[i]}}
    for i, emb in enumerate(embeddings)
]
index.upsert(vectors)

# Search
query_emb = openai.Embedding.create(
    input="Hi there",
    model="text-embedding-3-small"
)['data'][0]['embedding']

results = index.query(query_emb, top_k=2, include_metadata=True)
print(results)
```

### Weaviate Quickstart
```python
import weaviate
from weaviate.classes.config import Configure

client = weaviate.connect_to_local()

# Create collection
client.collections.create(
    "Message",
    vectorizer_config=Configure.Vectorizer.text2vec_openai()
)

# Add data
collection = client.collections.get("Message")
collection.data.insert({
    "text": "Hello world"
})

# Search
results = collection.query.near_text(
    query="Hi there",
    limit=1
)

for item in results.objects:
    print(item.properties)
```

### FAISS Quickstart
```python
import faiss
import numpy as np
import openai

# Prepare data
texts = ["Hello world", "Goodbye world"]
embeddings = np.array([
    openai.Embedding.create(
        input=text,
        model="text-embedding-3-small"
    )['data'][0]['embedding']
    for text in texts
]).astype('float32')

# Create and populate index
index = faiss.IndexFlatL2(len(embeddings[0]))
index.add(embeddings)

# Search
query = np.array([
    openai.Embedding.create(
        input="Hi there",
        model="text-embedding-3-small"
    )['data'][0]['embedding']
]).astype('float32')

distances, indices = index.search(query, k=1)
print(f"Closest match: {texts[indices[0][0]]}")
```

---

## Key Takeaways

1. **Pinecone**: Best for production, managed, easiest
2. **Weaviate**: Best for flexibility, self-hosted, hybrid search
3. **FAISS**: Best for performance, research, free
4. Choose based on: needs, budget, control requirements
5. All three are production-worthy for appropriate use cases

---

## Next Steps
- Try hands-on implementation
- Start with mini-project below
- Choose tool for your use case
