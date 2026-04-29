# AI Agents & Tool Use

Agents are the "brains" of an LLM application. Unlike a Chain (which is a fixed sequence), an **Agent** uses the LLM to decide which actions to take and in what order.

---

## 1. Beginner: Tools and the Zero-Shot Agent

A **Tool** is a function that the LLM can call. An **Agent** is given a list of tools.

### Defining a Simple Tool
```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Returns the weather for a given city."""
    return f"The weather in {city} is sunny and 25°C."

tools = [get_weather]
```

### Initializing a Zero-Shot Agent
```python
from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)
agent = initialize_agent(
    tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
)

agent.run("What's the weather like in Tokyo?")
```

---

## 2. Intermediate: The ReAct Loop

Most agents follow the **ReAct** (Reason + Act) pattern:
1. **Thought**: The LLM reasons about what to do.
2. **Action**: The LLM chooses a tool.
3. **Action Input**: The LLM provides parameters for the tool.
4. **Observation**: The output of the tool is fed back to the LLM.
5. **(Repeat)** until the LLM has the final answer.

### Structured Chat Agent
Allows tools to take multiple arguments and handles more complex inputs than the zero-shot agent.

---

## 3. Expert: Multi-Agent Systems & Planning

Expert systems move beyond a single "thinking loop" into specialized architectures.

### Plan-and-Execute Agents
The LLM first creates a *full plan* of all steps needed, then executes them one by one. This is better for complex research tasks where a simple loop might get distracted.

### Multi-Agent Orchestration (LangGraph)
Instead of one agent, you have multiple specialized agents (e.g., a Writer, a Researcher, a Reviewer) that communicate with each other.
- **LangGraph** is the modern tool for building these "agentic graphs" where you control the flow between nodes.

### Toolkits
Pre-bundled sets of tools for specific tasks (e.g., `GmailToolkit`, `SQLDatabaseToolkit`, `PlaywrightBrowserToolkit`).

---

## 4. LlamaIndex Data Agents

LlamaIndex agents are uniquely designed to interact with **indices**.

```python
from llama_index.agent import OpenAIAgent

# An agent that can query its own documentation index
query_engine_tool = QueryEngineTool.from_defaults(
    query_engine=query_engine,
    name="financial_report",
    description="Provides info about the 2023 financial report"
)

agent = OpenAIAgent.from_tools([query_engine_tool])
agent.chat("Was the revenue higher in Q3 or Q4?")
```

---

## 5. Agent Challenges (The "Expert" problems)

- **Looping**: Agents getting stuck repeating the same tool call.
- **Hallucination**: The agent making up tool outputs.
- **Token Usage**: Agents can be very expensive as they pass the full history back and forth.
- **Security**: Giving an agent access to `Terminal` or `PythonREPL` can be dangerous. Always use sandboxed environments.

---

## Summary Checklist
- [ ] Create a custom `@tool` for a Python function.
- [ ] Run a `ZERO_SHOT_REACT` agent and observe the "Thought/Action/Observation" logs.
- [ ] Experiment with a `StructuredChatAgent` for multi-parameter tools.
- [ ] Learn the basics of **LangGraph** for building custom stateful agents.
