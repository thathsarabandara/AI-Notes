# Mini-Project: The Optimized AI Gateway

**Duration**: ~1.5 Hours
**Objective**: Build a Python-based AI gateway that implements **Semantic Caching**, **Model Routing**, and **Cost Tracking**.

---

## The Scenario
You are building an AI assistant for a high-traffic company. Sending every request to GPT-4 is too expensive and slow. Your task is to build a middleware that:
1.  **Checks a cache** to see if a similar question was asked.
2.  **Routes** simple questions to a fast model and complex ones to a powerful model.
3.  **Logs** the latency and cost of every request.

---

## 1. Setup (10 mins)

Create a directory for your project and install dependencies:

```bash
mkdir ai-gateway-project
cd ai-gateway-project
pip install openai sentence-transformers numpy chromadb
```

*Note: We use `chromadb` as our local vector cache.*

---

## 2. Core Implementation (60 mins)

Create a file named `gateway.py`. We will build it in sections.

### Step A: The Cost & Model Configuration
Define your models and their prices (per 1k tokens).

```python
import time
import uuid
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb

# Mocking the AI calls to save you real money during practice
# In a real app, replace these with actual OpenAI/Gemini SDK calls
def mock_ai_call(model_name, prompt):
    time.sleep(0.5 if "mini" in model_name else 2.0) # Simulate latency
    return f"Response from {model_name} for: {prompt[:20]}..."

MODELS = {
    "fast": {"name": "gpt-4o-mini", "input_cost": 0.00015, "output_cost": 0.0006},
    "smart": {"name": "gpt-4o", "input_cost": 0.005, "output_cost": 0.015}
}
```

### Step B: Semantic Cache Class
Use `SentenceTransformer` to create embeddings and `ChromaDB` to store them.

```python
class SemanticCache:
    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.create_collection("ai_cache")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def check(self, prompt, threshold=0.9):
        # 1. Generate embedding for the prompt
        vector = self.model.encode(prompt).tolist()
        
        # 2. Query vector DB
        results = self.collection.query(
            query_embeddings=[vector],
            n_results=1
        )
        
        # 3. Check similarity
        if results['distances'] and len(results['distances'][0]) > 0:
            distance = results['distances'][0][0]
            # Chroma distances are often squared L2; 0 is perfect match
            if distance < 0.1: # Very similar
                return results['documents'][0][0]
        return None

    def add(self, prompt, response):
        vector = self.model.encode(prompt).tolist()
        self.collection.add(
            embeddings=[vector],
            documents=[response],
            ids=[str(uuid.uuid4())]
        )
```

### Step C: The Router & Execution
Implement logic to decide which model to use.

```python
def route_query(prompt):
    # Simple logic: If prompt is long or asks for "code/complex", use smart model
    if len(prompt) > 100 or "complex" in prompt.lower() or "code" in prompt.lower():
        return "smart"
    return "fast"

def process_request(cache, prompt):
    start_time = time.time()
    
    # 1. Check Cache
    cached_res = cache.check(prompt)
    if cached_res:
        print(f"DEBUG: [CACHE HIT] Latency: {time.time() - start_time:.4f}s")
        return cached_res
    
    # 2. Route Query
    model_key = route_query(prompt)
    model = MODELS[model_key]
    
    # 3. Call Model
    response = mock_ai_call(model['name'], prompt)
    
    # 4. Add to Cache
    cache.add(prompt, response)
    
    latency = time.time() - start_time
    # Simple cost calc (assuming 100 tokens for demo)
    cost = (100/1000) * (model['input_cost'] + model['output_cost'])
    
    print(f"DEBUG: [LIVE CALL] Model: {model['name']} | Latency: {latency:.4f}s | Est Cost: ${cost:.6f}")
    return response
```

---

## 3. Testing & Experimentation (20 mins)

Add this at the end of `gateway.py` and run it:

```python
if __name__ == "__main__":
    my_cache = SemanticCache()
    
    queries = [
        "What is the capital of France?",        # Fast model
        "Explain the theory of relativity in complex detail.", # Smart model
        "What's the capital city of France?",    # Semantic Cache Hit!
        "Write a complex Python script for me."  # Smart model
    ]
    
    for q in queries:
        print(f"\nUser: {q}")
        res = process_request(my_cache, q)
        print(f"AI: {res}")
```

---

## Challenges to Practice:
1.  **Intermediate**: Modify the router to use a "classifier" model (call `gpt-4o-mini` first to ask if the query is hard).
2.  **Advanced**: Implement a **Tiered Cache**. Try searching for an exact match in a Python dictionary first before doing the vector search to save CPU.
3.  **Expert**: Add **Token Budgeting**. Create a global variable `TOTAL_SPENT` and stop making "smart" model calls if it exceeds $0.01.
