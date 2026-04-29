# Memory Systems & Context Management

LLMs are stateless by nature. **Memory** is the component that allows them to "remember" previous interactions in a conversation.

---

## 1. Beginner: Simple Conversation Memory

The most basic form is keeping a running log of every message exchanged.

### ConversationBufferMemory (LangChain)
```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain

memory = ConversationBufferMemory()

# It automatically stores and injects history into the prompt
memory.chat_memory.add_user_message("Hi, I'm John")
memory.chat_memory.add_ai_message("Nice to meet you, John!")

print(memory.load_memory_variables({}))
# Output: {'history': 'Human: Hi, I\'m John\nAI: Nice to meet you, John!'}
```

---

## 2. Intermediate: Optimizing Context

Storing *everything* eventually hits the context window limit of the LLM. Intermediate strategies compress or truncate history.

### ConversationSummaryMemory
Uses an LLM to periodically summarize the conversation so far.
```python
from langchain.memory import ConversationSummaryMemory
from langchain_openai import OpenAI

memory = ConversationSummaryMemory(llm=OpenAI(temperature=0))
memory.save_context({"input": "What is the capital of France?"}, {"output": "Paris"})
# The history becomes: "The human asked about the capital of France and the AI answered Paris."
```

### ConversationTokenBufferMemory
Keeps the last N messages, but calculates it based on **token count** rather than message count. This is safer for preventing API errors.

---

## 3. Expert: Persistent & Semantic Memory

Expert systems need memory that survives server restarts and scales to millions of users.

### VectorStoreRetrieverMemory
Treats the conversation history as a **knowledge base**. When the user asks a question, the system searches *past conversations* semantically.
- **Use Case**: Remembering a preference the user mentioned 3 months ago.

### Database Backends (Redis/Postgres)
For production, you must store chat history in a database.
```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

history = RedisChatMessageHistory(
    session_id="user_123", url="redis://localhost:6379"
)
```

---

## 4. Context Window Management Patterns

| Pattern | Pro | Con |
| :--- | :--- | :--- |
| **Full Buffer** | Full context | High cost, hits limit |
| **Sliding Window** | Cheap, fast | Forgets early context |
| **Summarization** | Retains core info | Loses specific details |
| **Vector Search** | Infinite scale | Might retrieve irrelevant bits |

---

## 5. LlamaIndex Memory (Chat Engine)

In LlamaIndex, memory is often handled within the **Chat Engine**.

```python
from llama_index.chat_engine import CondenseQuestionChatEngine

# CondenseQuestionChatEngine takes the history + new question 
# and rewrites the question to be "standalone" before querying the index.
chat_engine = index.as_chat_engine(chat_mode="condense_question")
response = chat_engine.chat("Tell me more about the first topic we discussed.")
```

---

## Summary Checklist
- [ ] Understand the difference between `chat_memory` (raw storage) and `memory` (the interface).
- [ ] Implement `ConversationSummaryMemory` to see how history is compressed.
- [ ] Set up a local Redis or SQLite backend for persistent chat history.
- [ ] Practice "Context Pruning" – removing irrelevant parts of history to save tokens.
