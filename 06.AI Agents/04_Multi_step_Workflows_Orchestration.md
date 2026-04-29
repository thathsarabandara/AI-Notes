# Multi-step Workflows & Orchestration

## Table of Contents
1. [Beginner: What is a Workflow?](#beginner-what-is-a-workflow)
2. [Intermediate: State Machines & Graphs](#intermediate-state-machines--graphs)
3. [Advanced: Multi-Agent Systems](#advanced-multi-agent-systems)
4. [Frameworks to Know](#frameworks-to-know)

---

## Beginner: What is a Workflow?

A **workflow** is a sequence of steps that an agent follows to complete a goal. 

### Types of Workflows:
1.  **Linear (Sequential)**: Step A -> Step B -> Step C.
    - *Example: Fetch news -> Summarize -> Email.*
2.  **Branching**: If result is X, do Y. If result is Z, do W.
    - *Example: Search for product. If in stock, buy. If out of stock, notify.*
3.  **Parallel**: Do multiple things at once.
    - *Example: Check prices on Amazon AND eBay simultaneously.*

---

## Intermediate: State Machines & Graphs

Simple loops like ReAct can get messy for complex tasks. Modern agents use **Directed Acyclic Graphs (DAGs)** or **State Machines**.

### State Machines (LangGraph Concept)
An agent's execution is divided into "Nodes" and "Edges".
- **Nodes**: Functions that do work (e.g., "Search", "Write").
- **Edges**: The logic that connects nodes (e.g., "After Search, go to Write").
- **State**: A shared memory object that all nodes can read/write to.

```mermaid
graph LR
    Start --> SearchNode
    SearchNode --> Decide{Is Info Enough?}
    Decide -- No --> SearchNode
    Decide -- Yes --> GenerateReport
    GenerateReport --> End
```

### Why use Graphs?
- **Predictability**: You know exactly what the agent *could* do next.
- **Cycles**: You can easily loop back to a previous step (unlike basic linear chains).
- **Persistence**: You can save the "State" to a database and resume the workflow later.

---

## Advanced: Multi-Agent Systems

Instead of one "God Agent" trying to do everything, you use multiple specialized agents.

### Common Patterns:
1.  **Manager-Worker**: One manager agent assigns tasks to sub-agents.
2.  **Chains**: Agent A's output is Agent B's input.
3.  **Hierarchical**: Agents grouped by department (e.g., "Tech Support Dept" vs "Sales Dept").

### The "Crew" Concept (CrewAI)
Agents are treated like a "Crew" with:
- **Roles**: (e.g., Senior Research Analyst)
- **Goals**: (e.g., Find the latest trends in AI)
- **Backstories**: (e.g., You are an expert with 20 years of experience...)

---

## Autonomous vs Guided Workflows (Revisited)

### Guided (Human-in-the-Loop)
In complex workflows, you often need a "Break" where the agent waits for a human.
- **Approval Node**: "I've drafted the email. Should I send it? [Yes/No]"
- **Correction Node**: "I'm stuck. Can you provide the API key?"

### Orchestration vs Choreography
- **Orchestration**: A central "Controller" tells every agent what to do.
- **Choreography**: Each agent knows its role and reacts to "Events" (e.g., "When a file is uploaded, I will analyze it").

---

## Frameworks to Know

If you want to build these workflows professionally, learn these:
1.  **LangGraph**: Best for state-machine based agents.
2.  **CrewAI**: Best for multi-agent role-playing.
3.  **Autogen (Microsoft)**: Best for conversational multi-agent systems.
4.  **PydanticAI**: Best for type-safe, production-ready agents.

---

## Summary Checklist
- [ ] Define the **State** (What data moves between steps?)
- [ ] Define the **Nodes** (What are the atomic actions?)
- [ ] Define the **Edges** (What is the logic for moving between nodes?)
- [ ] Add **Human-in-the-loop** for sensitive steps.
- [ ] Monitor **Token Usage** (Workflows can get expensive!).
