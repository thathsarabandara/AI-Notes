# 05. Mini-Project: Automated Prompt Optimizer

**Duration**: 1 - 1.5 Hours
**Level**: Intermediate
**Goal**: Build a system that automatically evaluates and optimizes prompts for a specific task using multi-dimensional metrics.

---

## 🏗️ Project Overview

You are tasked with building a "Customer Support Response Optimizer." You will:
1.  Create a small **Benchmark Dataset**.
2.  Implement **Automated Metrics** (Semantic & Rule-based).
3.  Implement **LLM-as-a-Judge** scoring.
4.  Run a **Prompt A/B Test** and generate a performance report.

### Prerequisites
- Python 3.10+
- `openai` or `anthropic` (or a local LLM via `ollama`)
- `sentence-transformers` (for semantic similarity)
- `pandas`

---

## 🛠️ Step 1: Setup & Dataset (15 mins)

Create a file named `eval_project.py`. Start by defining your test cases.

```python
test_dataset = [
    {
        "id": "q1",
        "query": "I ordered a laptop 5 days ago and haven't received it.",
        "ideal_intent": "Check order status and provide reassurance.",
        "must_include": ["order", "tracking", "apologize"]
    },
    {
        "id": "q2",
        "query": "How do I return a broken item?",
        "ideal_intent": "Explain the return process for damaged goods.",
        "must_include": ["return", "label", "refund", "damaged"]
    },
    {
        "id": "q3",
        "query": "Is your service available in France?",
        "ideal_intent": "Confirm international availability.",
        "must_include": ["France", "shipping", "available"]
    }
]
```

---

## 🧪 Step 2: Implementation of Metrics (20 mins)

We need a way to score responses without humans.

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

def get_semantic_score(response, intent):
    """Measures how close the response is to the ideal intent."""
    emb1 = model.encode(response)
    emb2 = model.encode(intent)
    return float(util.cos_sim(emb1, emb2))

def get_keyword_score(response, must_include):
    """Measures how many required keywords are present."""
    found = sum(1 for word in must_include if word.lower() in response.lower())
    return found / len(must_include)

def aggregate_score(semantic, keyword, weight_s=0.7, weight_k=0.3):
    return (semantic * weight_s) + (keyword * weight_k)
```

---

## 🤖 Step 3: LLM-as-a-Judge (20 mins)

Implement a "Judge" function that uses a smarter model to grade a smaller model.

```python
def llm_judge(query, response, ideal):
    """
    Simulated Judge. In a real scenario, call GPT-4 here.
    The prompt should ask for a score 1-5 based on tone and accuracy.
    """
    # Mocking a judge response
    # Real code: response = client.chat.completions.create(...)
    judge_score = 4.5 # Just a placeholder
    return judge_score
```

---

## 🚀 Step 4: The A/B Test Runner (25 mins)

Now, test two different system prompts.

```python
prompt_a = "You are a helpful customer support agent. Answer the user query."

prompt_b = """You are a professional customer support expert. 
Guidelines:
- Start with a polite greeting.
- Provide clear instructions.
- Be concise (max 3 sentences).
- If relevant, mention tracking or returns."""

def run_experiment(system_prompt, dataset):
    results = []
    for item in dataset:
        # 1. Generate Response (Mocked here)
        response = f"Simulated response for {item['query']} using the prompt."
        
        # 2. Score
        s_score = get_semantic_score(response, item['ideal_intent'])
        k_score = get_keyword_score(response, item['must_include'])
        total = aggregate_score(s_score, k_score)
        
        results.append({
            "id": item['id'],
            "score": total,
            "semantic": s_score,
            "keyword": k_score
        })
    return results

# EXECUTION
results_a = run_experiment(prompt_a, test_dataset)
results_b = run_experiment(prompt_b, test_dataset)

avg_a = sum(r['score'] for r in results_a) / len(results_a)
avg_b = sum(r['score'] for r in results_b) / len(results_b)

print(f"Prompt A Avg Score: {avg_a:.4f}")
print(f"Prompt B Avg Score: {avg_b:.4f}")
print(f"Winner: {'Prompt B' if avg_b > avg_a else 'Prompt A'}")
```

---

## 📝 Deliverables & Practice

To complete this project, ensure your script outputs a final report like this:

| Metric | Prompt A | Prompt B | Delta |
|--------|----------|----------|-------|
| Semantic | 0.72 | 0.85 | +18% |
| Keyword | 0.60 | 0.90 | +50% |
| **Total** | **0.68** | **0.87** | **+28%** |

### Challenges to Extend (Expert Level)
1.  **Hallucination Check**: Add a metric that checks if the response contains info NOT in a provided context.
2.  **Cost Benchmark**: Calculate the cost per 1000 runs for each prompt.
3.  **Visualization**: Use `matplotlib` to plot the scores for each test case.

---

**Congratulations!** You've just built a basic LLM evaluation pipeline.
