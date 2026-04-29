# Planning & Reasoning Loops in AI Agents

## Table of Contents
1. [Beginner: The "Thinking" Process](#beginner-the-thinking-process)
2. [Intermediate: ReAct Pattern & Loops](#intermediate-react-pattern--loops)
3. [Advanced: Sophisticated Reasoning Architectures](#advanced-sophisticated-reasoning-architectures)
4. [Autonomous vs Guided Agents](#autonomous-vs-guided-agents)

---

## Beginner: The "Thinking" Process

### What is Planning?
In AI, **planning** is the ability of an agent to break down a complex goal into smaller, manageable steps. Instead of jumping straight to an answer, the agent thinks about *how* to get there.

### Chain of Thought (CoT)
The simplest form of reasoning. It encourages the LLM to "show its work" step-by-step.

**Without CoT:**
> User: "If I have 3 apples and buy 2 more, then give 1 away, how many do I have?"
> LLM: "4"

**With CoT:**
> User: "Think step by step. If I have 3 apples and buy 2 more, then give 1 away, how many do I have?"
> LLM: "1. Start with 3 apples. 2. Buy 2 more: 3 + 2 = 5. 3. Give 1 away: 5 - 1 = 4. Result: 4."

### The "Loop" Concept
An agent doesn't just run once. It runs in a **loop**:
1. **Observe**: Look at the current state/user input.
2. **Think**: Plan the next action.
3. **Act**: Perform the action (e.g., call a tool).
4. **Repeat**: Check the result and go back to step 1.

---

## Intermediate: ReAct Pattern & Loops

### The ReAct Pattern (Reason + Act)
ReAct is the most popular framework for agentic reasoning. It combines **Reasoning** (thinking about what to do) and **Acting** (using a tool).

#### The Cycle:
```mermaid
graph TD
    A[Thought] --> B[Action]
    B --> C[Observation]
    C --> A
```

1.  **Thought**: The agent describes its reasoning.
2.  **Action**: The agent selects a tool to use.
3.  **Action Input**: The parameters for the tool.
4.  **Observation**: The output from the tool.

#### Example ReAct Prompt:
```text
Question: What is the current temperature in London times 2?

Thought: I need to find the current temperature in London first.
Action: get_weather
Action Input: {"location": "London"}
Observation: 15°C

Thought: The temperature is 15°C. Now I need to multiply it by 2.
Action: calculator
Action Input: {"expression": "15 * 2"}
Observation: 30

Thought: I have the final answer.
Final Answer: The current temperature in London times 2 is 30°C.
```

### Self-Correction (Reflexion)
Intermediate agents can look at their own mistakes.
- "The tool returned an error. Why?"
- "I didn't find the answer in the first search. I should try a different keyword."

---

## Advanced: Sophisticated Reasoning Architectures

### 1. Plan-and-Execute
Instead of deciding the next step one by one (like ReAct), the agent creates a **complete plan** first, then executes it.

- **Planner**: Generates a list of steps.
- **Executor**: Runs each step.
- **Re-planner**: If a step fails, it updates the remaining plan.

### 2. Tree of Thoughts (ToT)
The agent explores multiple "branches" of reasoning simultaneously.
- If one branch looks like a dead end, it backtracks and tries another.
- Great for complex logic puzzles or creative writing.

### 3. Multi-Agent Reasoning
Breaking a task into roles:
- **Researcher Agent**: Gathers data.
- **Critic Agent**: Reviews the data for errors.
- **Writer Agent**: Compiles the final report.

---

## Autonomous vs Guided Agents

| Feature | Autonomous Agents | Guided (Human-in-the-Loop) Agents |
| :--- | :--- | :--- |
| **Control** | Full control; makes all decisions. | High control for the user; agent asks for permission. |
| **Risk** | Higher (can loop infinitely or spend money). | Lower (user verifies actions). |
| **Speed** | Faster for repetitive tasks. | Slower (waits for human input). |
| **Use Case** | Data scraping, background monitoring. | Sending emails, making purchases, deleting files. |

### When to use which?
- Use **Autonomous** when the "Action" is safe (read-only).
- Use **Guided** when the "Action" is "destructive" (write/delete/spend).

---

## Implementation: A Simple ReAct Loop (Python)

```python
def run_agent(question):
    history = []
    max_steps = 5
    
    for i in range(max_steps):
        # 1. GENERATE THOUGHT & ACTION
        prompt = f"Question: {question}\nHistory: {history}\nNext Thought and Action:"
        response = llm.generate(prompt) # Expects "Thought: ... Action: ..."
        
        if "Final Answer:" in response:
            return response
            
        # 2. PARSE ACTION
        tool_name, tool_input = parse_action(response)
        
        # 3. EXECUTE ACTION (OBSERVATION)
        observation = tools[tool_name].execute(tool_input)
        
        # 4. UPDATE HISTORY
        history.append(f"Thought: {response}\nObservation: {observation}")
        
    return "Failed to find answer within step limit."
```

---

## Summary
- **Planning** turns big problems into small steps.
- **ReAct** is the industry standard for reasoning loops.
- **Advanced patterns** (ToT, Plan-Execute) handle higher complexity.
- **Guided agents** keep humans in control for sensitive tasks.
