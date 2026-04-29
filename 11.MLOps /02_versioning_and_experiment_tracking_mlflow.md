# Versioning & Experiment Tracking with MLflow

In MLOps, "Versioning" goes beyond just Git. You must track **Code**, **Data**, and the **Model** itself.

---

## 1. The Core Problem
Machine Learning is experimental. You might run 100 experiments with different hyperparameters. Without tracking:
- You forget which parameters produced the best result.
- You can't reproduce a model from 3 months ago.
- You lose track of which dataset version was used.

---

## 2. MLflow Fundamentals (Beginner)

**MLflow** is an open-source platform to manage the ML lifecycle.

### Tracking API
Track parameters, metrics, and artifacts in a few lines of code:

```python
import mlflow

with mlflow.start_run():
    # Log parameters (input)
    mlflow.log_param("learning_rate", 0.01)
    mlflow.log_param("model_type", "RandomForest")
    
    # Log metrics (output)
    mlflow.log_metric("accuracy", 0.95)
    
    # Log the model (artifact)
    mlflow.sklearn.log_model(model, "model")
```

---

## 3. The Model Registry (Intermediate)

A centralized repository for model management. It provides:
- **Model Lineage**: Which run created this model?
- **Versioning**: Model V1, V2, etc.
- **Stage Transitions**: `Staging`, `Production`, `Archived`.

### Workflow Example
1. Data Scientist logs a model to the registry.
2. CI/CD pipeline triggers an automated evaluation.
3. If tests pass, the model is moved to `Staging`.
4. After manual/shadow testing, it is promoted to `Production`.

---

## 4. LLM Experiment Tracking (Advanced)

LLMOps adds complexity: **Prompts** are now a part of the versioning.

### Tracking Prompts in MLflow
- Use `mlflow.llm.log_predictions()` to track inputs, prompts, and outputs.
- Store system prompts as "parameters" to compare how different instructions affect output quality.

### LLM Tooling: MLflow AI Gateway
A unified interface for LLM providers (OpenAI, Anthropic, MosaicML).
- Centralized credential management.
- Standardized request/response formats.

---

## 5. DVC: Data Version Control (Expert)
While MLflow tracks experiments, **DVC** is often used to version the large datasets themselves.
- DVC tracks data files via `.dvc` pointers (small text files) stored in Git.
- The actual data is stored in S3, GCS, or Azure Blob Storage.

---

## 6. Summary Checklist
- [ ] Are all hyperparameters logged?
- [ ] Is the model registry being used for deployment?
- [ ] Does every production model have a clear link back to its training run?
- [ ] Is the dataset versioned (via DVC or MLflow artifacts)?
