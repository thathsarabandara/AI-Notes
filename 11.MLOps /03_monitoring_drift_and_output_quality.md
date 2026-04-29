# Monitoring: Drift & Output Quality

Once a model is deployed, the work isn't over. Models degrade over time as the real world changes.

---

## 1. Understanding Drift (Beginner)

### Data Drift (Feature Drift)
A change in the input data distribution.
- *Example*: An age-prediction model trained on teenagers starts receiving data from retirees.
- *Detection*: Statistical tests like **Kolmogorov-Smirnov (KS)** or **Population Stability Index (PSI)**.

### Concept Drift
A change in the relationship between input and output.
- *Example*: A fraud detection model fails because scammers have developed new techniques that look like "normal" behavior.
- *Detection*: Drop in model performance metrics (Accuracy, F1) over time.

---

## 2. LLM Monitoring: Output Quality (Intermediate)

LLMs don't have a single "Accuracy" score. We monitor for:

### Hallucination & Factuality
- **Grounding**: Does the answer stay within the provided context?
- **Self-Consistency**: Does the LLM give different answers to the same prompt?

### Safety & Toxicity
- Monitoring for biased, harmful, or inappropriate content in real-time using guardrail models (e.g., Llama Guard).

---

## 3. Advanced Monitoring Techniques (Expert)

### LLM-as-a-Judge
Using a stronger model (like GPT-4o) to grade the outputs of a smaller, production model (like Llama-3-8B).
- **Metric**: G-Eval, Prometheus.
- **Criteria**: Coherence, Relevance, Fluency.

### Monitoring Infrastructure
- **EvidentlyAI**: An open-source tool to generate drift reports and model performance dashboards.
- **Prometheus + Grafana**: Collecting real-time metrics (latency, error rates, token usage) and visualizing them.

---

## 4. Remediation Strategies
When drift is detected, what should you do?
1. **Alerting**: Notify the engineering team immediately.
2. **Investigation**: Is it a data pipeline bug or a real-world shift?
3. **Retraining**: Automate the retraining of the model on the new data distribution.
4. **Fallback**: Switch to a simpler, more robust model if the main model is failing.

---

## 5. Summary Checklist
- [ ] Are input distributions being compared to the training set?
- [ ] Is there a dashboard for model performance (not just system health)?
- [ ] Are LLM outputs being sampled and evaluated for quality?
- [ ] Is there an automated alert for a significant drop in confidence?
