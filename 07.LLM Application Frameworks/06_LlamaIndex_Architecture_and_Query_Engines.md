# LlamaIndex: Architecture & Query Engines

While LangChain is a general-purpose framework, **LlamaIndex** is specifically optimized for **Data-centric LLM applications**. Its core strength is in how it indexes and retrieves information.

---

## 1. Beginner: The Indexing Pipeline

LlamaIndex follows a clear path: `Load -> Parse -> Index -> Query`.

### Loading Data
```python
from llama_index import SimpleDirectoryReader

# Loads all files in the directory automatically
documents = SimpleDirectoryReader("./data").load_data()
```

### The VectorStoreIndex
This is the most common index. It chunks the text, embeds it, and stores it for semantic search.
```python
from llama_index import VectorStoreIndex

index = VectorStoreIndex.from_documents(documents)
```

---

## 2. Intermediate: Different Index Types

LlamaIndex offers specialized indices for different data structures.

| Index Type | Best For |
| :--- | :--- |
| **VectorStoreIndex** | Semantic search / RAG |
| **SummaryIndex** | Summarizing a full document |
| **TreeIndex** | Hierarchical data / Summarizing chunks |
| **KeywordTableIndex** | Exact keyword matching |

### Composable Indices (Expert)
You can build an index *on top of other indices*.
- Example: 10 different indices for 10 different books, then a "Tree Index" on top to route queries to the correct book.

---

## 3. Intermediate: Query Engines vs. Chat Engines

LlamaIndex makes a clear distinction between two interaction modes:

1. **Query Engine**: One-shot Q&A over data (No memory).
   ```python
   query_engine = index.as_query_engine()
   response = query_engine.query("What is the main topic?")
   ```
2. **Chat Engine**: Conversational interaction over data (Has memory).
   ```python
   chat_engine = index.as_chat_engine()
   response = chat_engine.chat("Tell me more about it.")
   ```

---

## 4. Expert: Advanced Querying & Transformations

### Node Post-Processors
Modify the retrieved chunks *before* they are sent to the LLM.
- **SimilarityPostprocessor**: Filters out chunks with low scores.
- **KeywordNodePostprocessor**: Ensures certain keywords are present.
- **LongContextReorder**: Prevents the "lost in the middle" problem for long contexts.

### Response Synthesis Modes
Control how the LLM combines information from multiple chunks:
- `refine`: Iterate through chunks, refining the answer at each step.
- `compact`: Pack as many chunks as possible into one LLM call.
- `tree_summarize`: Build a tree of summaries from the chunks.

---

## 5. Why Choose LlamaIndex?

- **Simplicity**: For RAG, LlamaIndex is usually 50% less code than LangChain.
- **Data Quality**: Better built-in parsers (PDF, HTML, JSON).
- **Evaluation**: Deep integration with tools like `TruLens` and `Ragas` for measuring RAG quality.

---

## Summary Checklist
- [ ] Use `SimpleDirectoryReader` to load multiple file types.
- [ ] Convert an index into both a `QueryEngine` and a `ChatEngine`.
- [ ] Experiment with `Metadata` extraction during indexing.
- [ ] Build a `SummaryIndex` and compare it to a `VectorStoreIndex`.
