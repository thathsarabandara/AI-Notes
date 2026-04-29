# 01. MLOps Fundamentals

## What is MLOps?

MLOps (Machine Learning Operations) is a set of practices, tools, and processes that enable:
- **Reliable** model deployment and management
- **Reproducible** experiments and results
- **Scalable** ML systems
- **Observable** production systems

LLMOps is the specialized application of MLOps to Large Language Models, with additional considerations for:
- High computational costs
- Complex inference pipelines
- Prompt engineering versioning
- Token usage monitoring

### The ML Lifecycle

```
Data Collection → Feature Engineering → Model Training → Model Validation → Deployment → Monitoring → Feedback Loop
                                                                                            ↓
                                                      (Issues detected?) → Retraining → New Deployment
```

---

## 🎓 BEGINNER LEVEL: Core Concepts

### 1. Why MLOps Matters

**Traditional ML Problem**: Model works great in notebook, breaks in production.

```
Research Phase:
- Clean data
- Controlled environment
- Single GPU/CPU
- Manual process

Production Reality:
- Messy data (data drift)
- Distributed systems
- Resource constraints
- Continuous updates needed
```

### 2. Key MLOps Challenges

| Challenge | Impact | Solution |
|-----------|--------|----------|
| **Model Versioning** | Can't reproduce results | Version models + experiments |
| **Data Drift** | Performance degrades | Monitor input distributions |
| **Deployment Risk** | New model breaks production | Blue-green, canary deploys |
| **Resource Scaling** | Can't handle load | Containerization + orchestration |
| **Reproducibility** | Team can't replicate work | Experiment tracking |

### 3. MLOps Components (Bird's Eye View)

```
┌─────────────────────────────────────────────────┐
│           ML Platform (MLOps Stack)             │
├─────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────┐  │
│  │   Model Development & Training           │  │
│  │   - Notebooks, scripts                   │  │
│  │   - Experiment tracking (MLflow)         │  │
│  │   - Hyperparameter tuning                │  │
│  └──────────────────────────────────────────┘  │
│                      ↓                         │
│  ┌──────────────────────────────────────────┐  │
│  │   Model Registry & Versioning            │  │
│  │   - Model storage                        │  │
│  │   - Version control                      │  │
│  │   - Staging/production status            │  │
│  └──────────────────────────────────────────┘  │
│                      ↓                         │
│  ┌──────────────────────────────────────────┐  │
│  │   Deployment & Serving                   │  │
│  │   - Containerization (Docker)            │  │
│  │   - Orchestration (Kubernetes)           │  │
│  │   - API serving (FastAPI, Flask)         │  │
│  └──────────────────────────────────────────┘  │
│                      ↓                         │
│  ┌──────────────────────────────────────────┐  │
│  │   Monitoring & Observability             │  │
│  │   - Data drift detection                 │  │
│  │   - Model performance tracking           │  │
│  │   - Alert systems                        │  │
│  └──────────────────────────────────────────┘  │
│                      ↓                         │
│  ┌──────────────────────────────────────────┐  │
│  │   Feedback Loop                          │  │
│  │   - Ground truth collection              │  │
│  │   - Continuous retraining                │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

---

## 🔧 INTERMEDIATE LEVEL: Implementation Strategy

### 4. MLOps Workflow

#### Phase 1: Development
```yaml
Step 1: Experimentation
  - Collect baseline data
  - Try different architectures
  - Track all experiments with MLflow

Step 2: Validation
  - Test on validation set
  - Check for data leakage
  - Evaluate business metrics

Step 3: Reproducibility
  - Save model, config, data version
  - Document dependencies
  - Create model registry entry
```

#### Phase 2: Production Preparation
```yaml
Step 1: Containerization
  - Create Docker image
  - Include all dependencies
  - Test locally

Step 2: Performance Baseline
  - Establish metrics
  - Document latency/throughput
  - Set alerting thresholds

Step 3: Deployment Pipeline
  - Automated tests
  - Staging environment
  - Deployment automation
```

#### Phase 3: Operations
```yaml
Step 1: Monitoring
  - Track predictions
  - Monitor input distribution
  - Alert on anomalies

Step 2: Feedback Collection
  - Gather ground truth
  - Track errors
  - Identify edge cases

Step 3: Retraining
  - Automated retraining triggers
  - Validation before deployment
  - Rollback mechanisms
```

### 5. MLOps for LLMs (Special Considerations)

LLMs have unique MLOps challenges:

```python
# Traditional ML MLOps
Model: Binary (model.pkl)
Version: 1.0, 1.1, 1.2
Monitoring: Accuracy, F1-score

# LLM MLOps
Model: Large foundation model (7GB+)
Prompts: Version prompt templates
Config: Temperature, top_k, etc.
Monitoring: Token cost, latency, semantic quality
Concerns: High inference cost, hallucinations, prompt sensitivity
```

**LLMOps Specific Elements:**
- **Prompt versioning**: Track prompt changes
- **Token tracking**: Monitor API costs
- **Semantic evaluation**: Quality beyond accuracy
- **Context management**: Proper RAG integration
- **Compliance**: Model card documentation

### 6. Key Metrics to Track

| Metric | What to Monitor | Threshold |
|--------|-----------------|-----------|
| **Latency** | Request response time | < 500ms |
| **Throughput** | Requests/second | > 100 req/s |
| **Model Performance** | Accuracy, F1, BLEU | Compare to baseline |
| **Data Drift** | Input distribution change | Kolmogorov-Smirnov test |
| **Model Drift** | Prediction distribution change | Detect degradation |
| **Error Rate** | % predictions with issues | < 1% |
| **Cost** | API/compute cost per prediction | Track trending |

---

## 🚀 ADVANCED LEVEL: Best Practices

### 7. MLOps Architecture Patterns

#### Pattern 1: Batch Prediction
```
Data Source → Feature Pipeline → Model Inference → Storage → Consumer
               (Daily/Hourly)      (Offline)
```

**Use Case**: Recommendation systems, fraud detection reports
**Pros**: Cost-effective, no latency requirement
**Cons**: Stale predictions

#### Pattern 2: Real-time API
```
API Request → Feature Store → Model Inference → Cache → Response
                                (Milliseconds)
```

**Use Case**: Search ranking, chatbots, real-time scoring
**Pros**: Fresh predictions, user-facing
**Cons**: High latency SLA, scaling challenges

#### Pattern 3: Streaming
```
Kafka Topic → Stream Processor → Model Inference → Database
              (Continuous)
```

**Use Case**: Anomaly detection, fraud monitoring
**Pros**: Real-time updates, event-driven
**Cons**: Complex infrastructure

### 8. Deployment Strategies

#### Blue-Green Deployment
```
Current (Blue):  100% traffic → Model v1
                                 ↓ (All tests pass)
Candidate (Green): 0% traffic → Model v2
                                 ↓ (Switch)
Production:       100% traffic → Model v2
```

**Benefit**: Instant rollback if issues
**Downside**: Double resource usage

#### Canary Deployment
```
Model v1: 95% traffic
Model v2: 5% traffic (canary - new users)
          ↓ (Monitor metrics)
Model v1: 80% traffic
Model v2: 20% traffic
          ↓ (No issues detected)
Model v1: 0% traffic
Model v2: 100% traffic
```

**Benefit**: Gradual risk reduction
**Downside**: Complex traffic routing

### 9. Reproducibility Best Practices

```python
# ❌ NOT Reproducible
def train_model():
    data = load_data()  # Which version?
    model = train()  # What hyperparameters?
    save_model(model)  # Where? What name?

# ✅ Reproducible
import mlflow
import yaml

with open('config.yaml') as f:
    config = yaml.safe_load(f)

with mlflow.start_run():
    data = load_data(version=config['data_version'])
    model = train(**config['hyperparams'])
    mlflow.log_params(config['hyperparams'])
    mlflow.log_model(model, 'model')
    print(f"Experiment: {mlflow.active_run().info.experiment_id}")
```

### 10. Common MLOps Mistakes

| Mistake | Impact | Solution |
|---------|--------|----------|
| **No experiment tracking** | Can't compare models | Use MLflow |
| **Manual deployments** | Error-prone, slow | CI/CD automation |
| **No monitoring** | Issues in production go unnoticed | Comprehensive monitoring |
| **Data drift ignored** | Model accuracy degrades silently | Automated drift detection |
| **No rollback plan** | Broken production = downtime | Versioning + rollback readiness |
| **Training/serving skew** | Model works in training, fails in prod | Validate serving pipeline |

---

## 📚 Conceptual Models

### MLOps Maturity Levels

```
Level 1: Manual
  - Scripts in notebooks
  - Manual model deployment
  - No monitoring
  - Ad-hoc retraining

Level 2: Automated
  - Automated training scripts
  - Model versioning
  - Basic monitoring
  - Experiment tracking

Level 3: Managed
  - CI/CD for models
  - Automated retraining triggers
  - Comprehensive monitoring
  - Feedback loops

Level 4: Intelligent
  - AutoML/self-tuning
  - Predictive maintenance
  - Anomaly detection
  - Cost optimization
```

### Tools Ecosystem

```
Development:     Jupyter, VS Code, DVC
Experiment:      MLflow, Weights & Biases, Neptune
Versioning:      Git, DVC, model registry
Containerization: Docker, Podman
Orchestration:   Kubernetes, Docker Compose
Serving:         FastAPI, Flask, TensorFlow Serving
Monitoring:      Prometheus, Grafana, DataDog
```

---

## 💡 LLM-Specific Considerations

### Why Traditional MLOps Doesn't Quite Fit LLMs

1. **Model Size**: 7B-70B+ parameters vs traditional ML's millions
2. **Cost**: $0.001 per 1K tokens ≈ huge operational cost
3. **Latency SLA**: May need 100ms - no batch optimization possible
4. **Prompt Sensitivity**: Tiny prompt change = huge output difference
5. **Hallucination Risk**: Model can generate false information confidently

### LLMOps Adaptations

```yaml
Traditional ML:
  Model Performance: Binary classification accuracy
  Monitoring: Threshold-based alerts
  Deployment: Push new model version

LLMOps:
  Model Performance: BLEU, ROUGE, human evaluation, user feedback
  Monitoring: Token cost, latency, semantic quality, hallucination rate
  Deployment: Prompt engineering, RAG optimization, model fine-tuning
```

---

## 🎯 Summary Checklist

When building an MLOps system, ensure you have:

- [ ] **Versioning**: Model, data, code, configuration all versioned
- [ ] **Experiment Tracking**: All experiments logged with MLflow or similar
- [ ] **Testing**: Unit tests, integration tests, model validation tests
- [ ] **Deployment**: Automated deployment pipeline (CI/CD)
- [ ] **Monitoring**: Real-time performance tracking and alerting
- [ ] **Rollback**: Ability to revert to previous model versions
- [ ] **Documentation**: Model cards, deployment guides, runbooks
- [ ] **Feedback Loop**: Mechanism for continuous improvement

---

## 🔗 Next Steps

1. **Read**: [02_Model_Deployment.md](02_Model_Deployment.md) - Learn deployment strategies
2. **Read**: [03_Versioning_Experiment_Tracking.md](03_Versioning_Experiment_Tracking.md) - Master versioning
3. **Read**: [04_Monitoring_Data_Drift.md](04_Monitoring_Data_Drift.md) - Monitoring essentials
4. **Do**: Complete mini project to tie concepts together

---

## 📖 References

- MLOps.community - Industry standards
- Microsoft Azure MLOps Best Practices
- Google Cloud MLOps Maturity Model
- Hidden Technical Debt in Machine Learning Systems (Google Research)

