# Memory in AI Agents

## Table of Contents
1. [Beginner: Why Agents Need Memory](#beginner-why-agents-need-memory)
2. [Intermediate: Types of Agent Memory](#intermediate-types-of-agent-memory)
3. [Advanced: Memory Management & Retrieval](#advanced-memory-management--retrieval)
4. [Summary Table](#summary-table)

---

## Beginner: Why Agents Need Memory?

Without memory, an LLM is **stateless**. Every time you send a message, it's like meeting for the first time.

- **Conversation Flow**: Remembering what the user said 2 minutes ago.
- **Task Persistence**: Remembering that it already tried "Search A" and it failed, so it should try "Search B".
- **Personalization**: Learning that the user prefers Python over JavaScript.

---

## Intermediate: Types of Agent Memory

### 1. Short-Term Memory (Context Window)
This is the "RAM" of the agent. It stores the current conversation history.
- **Pros**: Very fast, accurate.
- **Cons**: Limited by the LLM's "Context Window" (e.g., 128k tokens). Once full, the agent "forgets" the beginning.

### 2. Long-Term Memory (External Storage)
This is the "Hard Drive". Information is stored in a database (usually a Vector Database) and retrieved when needed.
- **Mechanism**: RAG (Retrieval Augmented Generation).
- **Use Case**: Remembering facts from a conversation 3 weeks ago.

### 3. Working Memory (Scratchpad)
A private space where the agent writes down its internal thoughts, plans, and tool outputs before giving the final answer. In ReAct, the **Thought** and **Observation** blocks are part of the working memory.

---

## Advanced: Memory Management & Retrieval

As conversations get long, you can't keep everything in the context window. You need strategies to manage it:

### 1. Buffer Memory (Windowing)
Keep only the last `N` messages.
- *Simple but loses old context.*

### 2. Summary Memory
Periodically, the LLM summarizes the conversation so far.
- *Agent sees: "We discussed X and decided Y" instead of 50 individual messages.*

### 3. Entity Memory
The agent extracts specific facts about entities (people, places, projects) and stores them in a structured way (JSON or Graph).
- *User: "My dog's name is Rex."*
- *Agent: { "user": { "pet": { "type": "dog", "name": "Rex" } } }*

### 4. Vector-Based Retrieval (Semantic Memory)
1. Convert past interactions into **Embeddings**.
2. Store in a Vector DB (Pinecone, Chroma, Milvus).
3. When the user asks a question, search for the most *relevant* memories.

```mermaid
graph LR
    A[User Input] --> B{Relevant?}
    B -- Yes --> C[Retrieve from Vector DB]
    B -- No --> D[Use Context Window]
    C --> E[Final Prompt]
    D --> E
```

---

## Memory Architectures

### The "Generative Agent" Architecture
(Inspired by the Stanford "Smallville" paper)
1. **Memory Stream**: A long list of all observations.
2. **Retrieval**: Based on Recency, Importance, and Relevance.
3. **Reflection**: The agent periodically thinks about its memories to create "higher-level" insights.

---

## Summary Table

| Memory Type | Duration | Storage | Purpose |
| :--- | :--- | :--- | :--- |
| **Short-term** | Session | Context Window | Immediate conversation flow. |
| **Working** | Per Task | Scratchpad/Prompt | Intermediate reasoning steps. |
| **Long-term** | Permanent | Vector DB / Disk | Past facts, preferences, large docs. |
| **Entity** | Permanent | Structured DB | Specific knowledge about things/people. |

---

## Implementation Idea: Simple Window Buffer

```python
class ConversationMemory:
    def __init__(self, limit=5):
        self.messages = []
        self.limit = limit
        
    def add(self, role, content):
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > self.limit:
            self.messages.pop(0) # Remove oldest
            
    def get_history(self):
        return self.messages
```
