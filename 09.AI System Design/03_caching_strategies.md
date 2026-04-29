# AI Caching Strategies

In AI System Design, caching is used to avoid expensive and slow model re-computations. Since LLMs are non-deterministic, caching is more complex than traditional web caching.

---

## 1. Simple Key-Value Caching (Beginner)

### The Exact Match Cache
- **Concept**: Store the prompt as a key and the response as the value in a database (like Redis).
- **Behavior**: If the user asks *exactly* the same thing twice, return the cached result.
- **Limitation**: Even a single extra space or a change in capitalization will cause a "cache miss."

### Static Response Caching
- **Concept**: Caching responses for common system queries (e.g., "Help", "Pricing", "Terms of Service").
- **Benefit**: Zero cost and microsecond latency for 10-20% of traffic.

---

## 2. Intelligent Caching (Intermediate)

### Semantic Caching
- **Concept**: Instead of an exact string match, use **Embeddings** to compare the *meaning* of prompts.
- **Workflow**:
    1. Turn the user prompt into a vector (embedding).
    2. Search a vector database (like Pinecone or Milvus) for similar vectors.
    3. If a match is found with >0.95 similarity, return the cached result.
- **Benefit**: Handles variations like "Tell me a joke" vs "Can you say something funny?".

### TTL (Time-to-Live) Management
- AI models change, and information becomes stale.
- **Strategy**: Set aggressive TTLs for time-sensitive data (e.g., "What's the weather?") and long TTLs for reasoning tasks (e.g., "Explain Quantum Physics").

---

## 3. Infrastructure-Level Caching (Expert)

### Prompt Caching (Context Caching)
- **Problem**: Long system prompts or large documents in RAG are processed every single time, costing money and time.
- **Solution**: Models like Gemini and Anthropic now support "Prompt Caching." They store the pre-computed state of a long prompt fragment (e.g., a 10,000-line codebase) in their memory.
- **Effect**: Reduces the cost of subsequent requests by up to 90% and slashes TTFT.

### Multi-Tier Caching
A layered approach to caching:
1.  **L1 (Local Memory)**: Super-fast, stores the last 100 queries for a specific user.
2.  **L2 (Shared Redis)**: Fast, stores the last 10,000 queries across all users.
3.  **L3 (Semantic Cache)**: Finds "similar" prompts across the entire system history.

### Cache Evaluation & Quality Control
- **The Stale Cache Problem**: If the model is updated (e.g., from GPT-4 to GPT-4o), the old cached responses might be lower quality.
- **Expert Strategy**: Use a "Cache Invalidator" that periodically re-runs a small % of cached queries against the live model to check if the quality gap is too high.

---

## Summary Table

| Cache Type | Complexity | Speed | Use Case |
| :--- | :--- | :--- | :--- |
| **Exact Match** | Low | Instant | Common system commands |
| **Semantic** | Medium | Fast | General user queries |
| **Prompt Cache** | High | Fast | Large context/RAG/Codebases |
| **Tiered** | High | Variable | Enterprise-scale AI apps |
