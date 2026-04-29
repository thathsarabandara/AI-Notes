# Retrievers & Data Connectors

Retrieval is the core of RAG (Retrieval-Augmented Generation). While a Vector Database stores data, a **Retriever** is the interface that queries that data and returns relevant documents to the LLM.

---

## 1. Beginner: The Basic Retriever

In LangChain and LlamaIndex, the most common retriever is the **Vector Store Retriever**.

### LangChain Basic Retriever
```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_texts(["AI is cool", "Python is versatile"], OpenAIEmbeddings())

# Convert vectorstore to a retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

docs = retriever.get_relevant_documents("Tell me about Python")
```

---

## 2. Intermediate: Advanced Retrieval Strategies

Simple vector search often fails on complex queries. Intermediate patterns improve precision and recall.

### Multi-Query Retriever
Generates multiple variations of the user's query to overcome "semantic distance" issues.
```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

retriever_from_llm = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(), llm=ChatOpenAI(temperature=0)
)
```

### Contextual Compression
LLMs perform better with less, more relevant noise. This retriever compresses the retrieved documents before passing them to the model.
```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor, base_retriever=retriever
)
```

---

## 3. Expert: Complex Architectures

Expert level involves structural changes to how data is indexed and retrieved.

### Parent Document Retriever
Instead of retrieving small chunks, retrieve the *entire parent document* that contains the matching chunk. This provides much better context.
```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# The storage layer for the parent documents
store = InMemoryStore()
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
```

### Self-Querying Retriever
The retriever uses an LLM to convert a natural language query into a structured query (e.g., filtering by metadata like "date" or "author") before searching the vector store.

### Multi-Vector Retriever
Storing multiple vectors per document (e.g., one for the summary, one for the full text, one for hypothetical questions).

---

## 4. LlamaIndex Data Connectors (LlamaHub)

LlamaIndex shines in its vast ecosystem of **Data Connectors**. Through **LlamaHub**, you can connect to almost any data source with 2 lines of code.

### Connecting to Google Docs / Slack / GitHub
```python
from llama_index.readers.google import GoogleDocsReader

loader = GoogleDocsReader()
documents = loader.load_data(document_ids=['...'])
```

### The Query Engine (LlamaIndex)
In LlamaIndex, the "Retriever" finds the data, but the **Query Engine** is the end-to-end pipeline that retrieves AND synthesizes the answer.

```python
query_engine = index.as_query_engine()
response = query_engine.query("What did the author do in 2021?")
```

---

## Summary Comparison

| Strategy | When to Use | Complexity |
| :--- | :--- | :--- |
| **Vector Search** | Simple Q&A | Low |
| **Multi-Query** | Ambiguous user queries | Medium |
| **Parent Doc** | When context is lost in small chunks | High |
| **Self-Query** | When metadata filtering is required | High |
| **Hybrid Search** | Combining keyword + semantic search | Medium |

---

## Mastering Checklist
- [ ] Implement a basic `as_retriever()`.
- [ ] Experiment with `k` and `score_threshold` parameters.
- [ ] Build a `ParentDocumentRetriever` to see the context improvement.
- [ ] Use `LlamaHub` to load data from a non-PDF source (e.g., Notion or Web).
