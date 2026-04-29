# Mini Project (1 to 1.5 Hours): Build and Evaluate a Real RAG Pipeline

## Project goal
Build a practical RAG assistant end-to-end:
- Ingestion -> chunking -> embedding -> retrieval -> generation
- cosine similarity retrieval
- top-k tuning and reranking
- quick evaluation

Total time: 60 to 90 minutes

---

## What you will build

A command-line RAG assistant that answers questions from a local knowledge base (Markdown/text files).

Features:
1. Load docs from a folder
2. Chunk with overlap
3. Create embeddings
4. Store in local vector index
5. Retrieve top-k by cosine similarity
6. Optional rerank
7. Generate grounded answer with sources

---

## Prerequisites

- Python 3.10+
- Basic Python knowledge
- OpenAI API key (optional if using local LLM)

Install packages:

```bash
pip install sentence-transformers faiss-cpu numpy openai rich
```

Optional reranker:

```bash
pip install sentence-transformers
```

---

## Folder structure

```text
mini-rag/
  data/
    rag_notes_1.md
    rag_notes_2.md
  app.py
  requirements.txt
  README.md
```

---

## Step-by-step plan with timing

### Step 1 (10 min): Prepare dataset

Create 5-10 small Markdown files in data/ on topics you know.

Tips:
- each file 300-1200 words
- include headings and structured content
- use realistic material (your own notes preferred)

### Step 2 (15 min): Ingestion and chunking

Use chunk size 450 chars and overlap 80 chars.

```python
def chunk_text(text, chunk_size=450, overlap=80):
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(text), step):
        c = text[i:i + chunk_size]
        if c.strip():
            chunks.append(c)
    return chunks
```

### Step 3 (15 min): Embeddings and vector index

Use sentence-transformers and FAISS.

```python
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = model.encode(chunks, normalize_embeddings=True)

mat = np.array(chunk_embeddings, dtype="float32")
index = faiss.IndexFlatIP(mat.shape[1])  # IP == cosine for normalized vecs
index.add(mat)
```

### Step 4 (10 min): Retrieval with top-k

```python
def retrieve(query, k=5):
    q = model.encode([query], normalize_embeddings=True)
    q = np.array(q, dtype="float32")
    scores, ids = index.search(q, k)
    return [(float(scores[0][i]), chunks[ids[0][i]]) for i in range(k)]
```

### Step 5 (10 min): Optional reranking

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query, retrieved, top_n=3):
    pairs = [[query, text] for _, text in retrieved]
    rr_scores = reranker.predict(pairs)
    ranked = sorted(zip(rr_scores, retrieved), reverse=True, key=lambda x: x[0])
    return [item[1] for item in ranked[:top_n]]
```

### Step 6 (10 min): Generation with sources

Prompt format:

```text
You are a grounded assistant.
Answer using only context below.
If context is insufficient, say so.

Context:
[Chunk 1]
...
[Chunk N]

Question: ...
Return concise answer and cite chunk numbers.
```

Use your preferred LLM API or local model.

### Step 7 (10 min): Quick evaluation

Prepare 10 test queries.
For each query, log:
- was answer correct? (0/1)
- did retrieved chunks contain answer? (0/1)
- latency

Track:
- Retrieval hit rate = hits / total
- Answer accuracy = correct / total

---

## Full starter script (single-file)

```python
import os
import glob
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def read_docs(folder):
    docs = []
    for p in glob.glob(os.path.join(folder, "*.md")) + glob.glob(os.path.join(folder, "*.txt")):
        with open(p, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(p), f.read()))
    return docs


def chunk_text(text, chunk_size=450, overlap=80):
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(text), step):
        c = text[i:i + chunk_size]
        if c.strip():
            chunks.append(c)
    return chunks


def build_corpus(docs):
    out = []
    for source, text in docs:
        for i, c in enumerate(chunk_text(text)):
            out.append({"source": source, "chunk_id": i, "text": c})
    return out


def build_index(corpus, model):
    texts = [x["text"] for x in corpus]
    embs = model.encode(texts, normalize_embeddings=True)
    mat = np.array(embs, dtype="float32")
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)
    return index


def retrieve(query, model, index, corpus, k=5):
    q = model.encode([query], normalize_embeddings=True)
    q = np.array(q, dtype="float32")
    scores, ids = index.search(q, k)
    results = []
    for rank in range(k):
        idx = int(ids[0][rank])
        results.append({
            "score": float(scores[0][rank]),
            "source": corpus[idx]["source"],
            "chunk_id": corpus[idx]["chunk_id"],
            "text": corpus[idx]["text"],
        })
    return results


def build_context(results):
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(f"[Chunk {i} | {r['source']}#{r['chunk_id']} | score={r['score']:.3f}]\n{r['text']}")
    return "\n\n".join(lines)


def main():
    data_folder = "data"
    docs = read_docs(data_folder)
    if not docs:
        print("No docs found in data/")
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    corpus = build_corpus(docs)
    index = build_index(corpus, model)

    print(f"Loaded docs: {len(docs)} | chunks: {len(corpus)}")

    while True:
        query = input("\nAsk a question (or 'exit'): ").strip()
        if query.lower() == "exit":
            break

        t0 = time.time()
        retrieved = retrieve(query, model, index, corpus, k=5)
        context = build_context(retrieved)
        dt = time.time() - t0

        print("\nTop retrieved chunks:")
        for r in retrieved:
            print(f"- {r['source']}#{r['chunk_id']} | score={r['score']:.3f}")

        print("\nContext preview:")
        print(context[:1200])

        print(f"\nRetrieval latency: {dt:.3f}s")
        print("\nNext: send context + question to your LLM for final grounded answer.")


if __name__ == "__main__":
    main()
```

---

## Stretch goals (if you finish early)

1. Add metadata filtering by source file
2. Add dynamic top-k based on score confidence
3. Add reranker step and compare quality
4. Add CSV log for query, latency, hit/miss, accuracy

---

## Success criteria

You should be able to:
1. Explain each RAG stage clearly
2. Show top-k retrieval results with cosine scores
3. Compare with and without reranking
4. Produce grounded answers with sources

---

## Submission checklist (for self-practice)

1. Run at least 10 queries
2. Report hit rate and answer accuracy
3. Write 5 key lessons learned
4. List one improvement for each stage:
   - ingestion
   - chunking
   - embedding
   - retrieval
   - generation
