# Project: The Multi-Source Research Analyst

**Estimated Time**: 1 - 1.5 Hours
**Goal**: Build an AI Agent that can research topics by querying a local PDF report AND searching the live web, while maintaining a conversation memory.

---

## 1. Project Architecture

We will use a **Hybrid Approach**:
1. **LlamaIndex**: To index and query a local PDF (better data handling).
2. **LangChain**: To provide the Web Search tool and the Agent orchestration (better agentic logic).
3. **OpenAI**: As the underlying LLM (or use Anthropic/Local LLM).

---

## 2. Prerequisites

```bash
pip install langchain langchain-openai langchain-community llama-index duckduckgo-search pypdf
```

---

## 3. Implementation Steps

### Step 1: Initialize LlamaIndex (Local Knowledge)
1. Place a PDF in a folder named `/data`.
2. Use `SimpleDirectoryReader` and `VectorStoreIndex` to index it.
3. Create a `QueryEngine` and wrap it as a LangChain Tool.

### Step 2: Initialize LangChain Tools (Live Knowledge)
1. Use the `DuckDuckGoSearchRun` tool for live web access.

### Step 3: Setup Memory
1. Initialize `ConversationBufferMemory` to track the session.

### Step 4: Create the Agent
1. Use `initialize_agent` or modern `create_openai_tools_agent`.
2. Give it the "PDF Tool" and the "Web Tool".

---

## 4. Code Skeleton

```python
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun

# 1. SETUP LLAMAINDEX (The "Private" Data)
documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)
pdf_engine = index.as_query_engine()

# Wrap LlamaIndex as a LangChain Tool
pdf_tool = Tool(
    name="PDF_Analyst",
    func=lambda q: str(pdf_engine.query(q)),
    description="Useful for answering questions about the specific documents in the data folder."
)

# 2. SETUP LANGCHAIN TOOLS (The "Public" Data)
web_tool = DuckDuckGoSearchRun()

tools = [
    pdf_tool,
    Tool(
        name="Web_Search",
        func=web_tool.run,
        description="Useful for searching current events or information not in the PDF."
    )
]

# 3. SETUP AGENT & MEMORY
memory = ConversationBufferMemory(memory_key="chat_history")
llm = ChatOpenAI(model="gpt-4", temperature=0)

agent = initialize_agent(
    tools, 
    llm, 
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION, 
    memory=memory,
    verbose=True
)

# 4. RUN TEST
# Query 1: (From PDF)
agent.run("What are the key financial findings in the report?")

# Query 2: (From Web)
agent.run("How does this compare to the current stock price of Apple today?")

# Query 3: (From Memory)
agent.run("Can you summarize our discussion so far?")
```

---

## 5. Challenges to Level Up (Expert)

1. **Self-Correction**: Modify the prompt to make the agent check its own answers.
2. **LCEL Migration**: Rewrite the agent using LangChain Expression Language instead of `initialize_agent`.
3. **Structured Output**: Use an `OutputParser` to ensure the agent returns data in a specific JSON format.
4. **Custom Persistence**: Save the chat history to a local SQLite file so it persists after restarting the script.

---

## 6. Deliverable
At the end of this project, you should have a single Python script that acts as a powerful, multi-modal research assistant.
