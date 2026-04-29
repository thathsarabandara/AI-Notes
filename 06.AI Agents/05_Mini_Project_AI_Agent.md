# Mini-Project: Personal Research Assistant
**Estimated Time: 1 - 1.5 Hours**

## Project Overview
You will build a **Personal Research Assistant** that can:
1.  Take a complex topic (e.g., "The impact of Llama 3 on open source").
2.  Break it down into research questions.
3.  "Search" for information (using a mock tool or a real API).
4.  Synthesize a final report.

### Learning Objectives
- Implement a basic **Reasoning Loop**.
- Define and use **Tools**.
- Maintain a simple **Working Memory**.
- Handle **Multi-step execution**.

---

## Part 1: The Tools (15 mins)

First, we need something for our agent to do. We'll create a mock search tool and a summarizer tool.

```python
import time

def mock_search(query: str):
    """Simulates searching the web."""
    print(f"🔍 Searching for: {query}...")
    time.sleep(1) # Simulate network latency
    results = {
        "llama 3": "Llama 3 is Meta's latest open-weights model, released in 2024.",
        "open source impact": "Open source models are narrowing the gap with closed models like GPT-4.",
        "benchmark": "Llama 3 70B shows state-of-the-art performance in MMLU benchmarks."
    }
    # Return a match or a generic response
    return results.get(query.lower(), "Found some general info about AI trends and open source.")

def report_writer(content: str):
    """Final tool to format the report."""
    return f"--- FINAL REPORT ---\n{content}\n--- END ---"

TOOLS = {
    "search": mock_search,
    "write_report": report_writer
}
```

---

## Part 2: The Agent Logic (30 mins)

We will use a simple **ReAct-style** prompt. Note: You can run this with an LLM (OpenAI/Anthropic/Gemini) or just simulate the LLM's responses to test the loop logic.

### The System Prompt
```text
You are a Research Assistant. You have access to:
1. search(query): Finds information on a topic.
2. write_report(content): Finalizes the research.

Follow this format:
Thought: What I need to do.
Action: tool_name(input)
Observation: Result from tool.
... (Repeat)
Final Answer: The summary of everything.
```

---

## Part 3: The Execution Loop (30 mins)

Implement the loop that parses the "Action" and calls the Python functions.

```python
def run_research_agent(user_request):
    memory = []
    current_step = 0
    max_steps = 5
    
    print(f"🚀 Starting research on: {user_request}")
    
    while current_step < max_steps:
        # STEP 1: Ask the LLM what to do next 
        # (For this project, you can use an actual LLM call here)
        # response = llm.chat(prompt_with_history)
        
        # SIMULATED RESPONSE for demonstration:
        if current_step == 0:
            thought = "I need to search for Llama 3 details."
            action = "search"
            action_input = "llama 3"
        elif current_step == 1:
            thought = "I should look at its impact on open source."
            action = "search"
            action_input = "open source impact"
        else:
            thought = "I have enough info. Finalizing report."
            action = "write_report"
            action_input = "Llama 3 is Meta's new model that is boosting open source performance."
            
        print(f"Step {current_step} - Thought: {thought}")
        
        # STEP 2: Execute the tool
        observation = TOOLS[action](action_input)
        print(f"Observation: {observation}\n")
        
        # STEP 3: Update Memory
        memory.append(observation)
        
        if action == "write_report":
            print("✅ Task Completed!")
            return observation
            
        current_step += 1

# Execute
result = run_research_agent("Research Llama 3's impact")
print(result)
```

---

## Part 4: Expansion Ideas (Challenge)

If you finish early, try adding these:
1.  **Reflexion**: Add a "Critic" step where the agent checks if the search results are actually relevant.
2.  **External API**: Replace `mock_search` with the [DuckDuckGo Search Python library](https://pypi.org/project/duckduckgo-search/).
3.  **Persistence**: Save the `memory` list to a JSON file so the agent can "resume" research later.
4.  **Parallelism**: Try to run 3 searches at once for different aspects of the topic.

---

## Final Checklist
- [ ] Does your agent loop?
- [ ] Can it handle a tool error?
- [ ] Does it stop when it's done?
- [ ] Is the final report based on the observations?
