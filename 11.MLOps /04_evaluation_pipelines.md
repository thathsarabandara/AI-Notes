# Evaluation Pipelines

Evaluation pipelines are automated workflows that validate model quality before, during, and after deployment.

---

## 1. Why Static Evaluation is Not Enough
Traditional ML uses a "Test Set." LLMs and RAG systems require a more dynamic approach because:
- The "correct" answer can be phrased in infinite ways.
- The retrieval context changes as the knowledge base grows.

---

## 2. Automated Evaluation Frameworks (Intermediate)

### RAGAS (RAG Assessment)
Evaluates Retrieval-Augmented Generation systems across three key axes:
- **Faithfulness**: Is the answer derived from the context?
- **Answer Relevance**: Does the answer address the user query?
- **Context Precision**: Is the retrieved context actually useful?

### DeepEval
A testing framework for LLMs that uses unit tests.
- Define a "Gold Dataset" (Expected input/output pairs).
- Run automated tests for Hallucination, Bias, and Toxicity.

---

## 3. Building the Pipeline (Expert)

### CI/CD Integration
Integrate evaluation into your GitHub Actions or GitLab CI:
1. **Pull Request**: Triggered when code or prompts change.
2. **Pre-deployment Test**: Run a "smoke test" on a small, representative dataset.
3. **Load Test**: Ensure the model service can handle production traffic.

### Human-in-the-Loop (HITL)
Automation can't catch everything.
- **Annotation**: Use tools like Label Studio or Argilla.
- **Comparison**: Show humans two model outputs and ask them to pick the better one (A/B testing).

---

## 4. Evaluation Metrics Matrix

| Metric Type | Examples | Best For |
| :--- | :--- | :--- |
| **Statistical** | ROUGE, BLEU, METEOR | Summarization, Translation (Traditional) |
| **Model-Based** | BERTScore, G-Eval | Semantics, Fluency, Reasoning |
| **RAG-Specific** | Faithfulness, Relevancy | Chatbots using external data |
| **System** | P99 Latency, Error Rate | Operational health |

---

## 5. Summary Checklist
- [ ] Is there a "Gold Dataset" for regression testing?
- [ ] Are evaluation metrics logged to MLflow?
- [ ] Does the CI pipeline block deployments if evaluation scores drop?
- [ ] Is there a process for human review of edge cases?
