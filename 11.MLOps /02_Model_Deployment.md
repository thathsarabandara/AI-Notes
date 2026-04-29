# 02. Model Deployment Strategies & Best Practices

## Overview

Model deployment is the process of taking a trained model from development and making it available for production predictions. This chapter covers deployment strategies, architectures, and hands-on implementation.

---

## 🎓 BEGINNER LEVEL: Deployment Fundamentals

### 1. What is Model Deployment?

**Before Deployment**: Model lives in Jupyter notebook
```
Scientist: "Model works! Accuracy = 95%"
Engineer: "How do we use this in production?"
```

**After Deployment**: Model serves predictions via API/system
```
User Application → API Endpoint → Model → Prediction → User
```

### 2. Deployment Environments

| Environment | Purpose | Users | Rigor | Cost |
|-------------|---------|-------|-------|------|
| **Development** | Experimentation | Data scientists | Low | Low |
| **Staging** | Pre-production testing | QA, limited users | Medium | Medium |
| **Production** | End users | All users | High | High |

### 3. Key Deployment Considerations

```python
# 1. LATENCY: How fast must predictions be?
# Chatbot: <100ms
# Recommendation: <500ms
# Batch: <1 hour

# 2. THROUGHPUT: How many predictions per second?
# Social media: 10,000s per second
# Enterprise: 100s per second

# 3. AVAILABILITY: What's acceptable downtime?
# Critical: 99.99% uptime (52 minutes/year)
# Standard: 99% uptime (3.6 days/year)

# 4. COST: Budget for infrastructure
# GPU: $0.50-$5 per hour
# CPU: $0.05-$0.50 per hour

# 5. SCALING: Can we handle traffic spikes?
# Black Friday: 10x normal traffic
# Campaign launch: Unpredictable spike
```

### 4. Deployment Architectures

#### Option 1: Batch Prediction
```
Daily Schedule → Load Data → Model Inference → Write Results → Database
                 (Offline)      (No latency SLA)
```

**When to use**:
- Reports, recommendations processed overnight
- Non-urgent predictions
- Large datasets

**Pros**: Cost-effective, no latency requirement, easy to scale
**Cons**: Stale predictions, can't handle real-time requests

**Example**: Email campaigns scheduled for morning send

#### Option 2: API/REST Service
```
Client Request → HTTP → Load Balancer → API Server → Model → Response
                         (Scaled pool)    (FastAPI)
```

**When to use**:
- Real-time predictions needed
- Variable request patterns
- User-facing features

**Pros**: Real-time, flexible, standard interface
**Cons**: Complex scaling, latency sensitive

**Example**: Spam detection for incoming emails

#### Option 3: Embedded Model
```
Client Application → In-App Model → Prediction
(Phone, IoT Device)  (No network)
```

**When to use**:
- Mobile/edge devices
- Offline functionality
- Sensitive data

**Pros**: No network latency, privacy
**Cons**: Model size limited, updates difficult

**Example**: On-device spam filter on phone

#### Option 4: Stream Processing
```
Data Stream → Stream Processor → Model Inference → Results
(Kafka/Kinesis)                  (Continuous)
```

**When to use**:
- Continuous event processing
- Real-time monitoring
- High-frequency updates

**Pros**: Real-time, event-driven, scalable
**Cons**: Complex infrastructure, stateful

**Example**: Fraud detection on transaction stream

---

## 🔧 INTERMEDIATE LEVEL: Deployment Strategies

### 5. Deployment Strategies

#### Strategy 1: Shadow Deployment
```
User Request → Load Balancer ┬→ Model v1 (Production) → User sees this
                             └→ Model v2 (Shadow)   → Logs only, user doesn't see

Monitoring: Compare outputs to verify v2 is safe
Duration: 1-2 weeks
Next Step: Redirect traffic to v2
```

**Risk Level**: Lowest (no user impact)
**Time**: Longest (observe before switching)

```python
# Example code
def predict(data):
    pred_v1 = model_v1.predict(data)  # Production
    pred_v2 = model_v2.predict(data)  # Shadow
    
    # Log comparison (don't show to user)
    log_difference(pred_v1, pred_v2)
    
    return pred_v1  # Always use v1 for now
```

#### Strategy 2: Canary Deployment
```
Start:  v1: 99% traffic  v2: 1% traffic
Wait:   Monitor metrics carefully
Expand: v1: 90% traffic  v2: 10% traffic (if no issues)
Expand: v1: 50% traffic  v2: 50% traffic
Full:   v1: 0% traffic   v2: 100% traffic

Key: If issues at any stage → Rollback immediately
```

**Risk Level**: Low (controlled exposure)
**Time**: Medium (gradual increase)

```python
# Example: nginx canary routing
upstream v1 {
    server model_v1:5000;
}

upstream v2 {
    server model_v2:5000;
}

server {
    location /predict {
        # 95% to v1, 5% to v2
        if ($random < 0.05) {
            proxy_pass http://v2;
        } else {
            proxy_pass http://v1;
        }
    }
}
```

#### Strategy 3: Blue-Green Deployment
```
Before: Traffic 100% → Blue (v1)
        Green (v2) running, idle

Switch: All tests pass
        Traffic 100% → Green (v2)
        
Instant rollback if needed:
        Traffic 100% → Blue (v1)
```

**Risk Level**: Low (instant rollback)
**Time**: Fastest (immediate switch)
**Cost**: Highest (need double resources)

```python
# Example: Docker Compose blue-green
version: '3'
services:
  blue:
    image: model:v1
    ports:
      - "5000:5000"
  
  green:
    image: model:v2
    ports:
      - "5001:5000"
  
  # Switch by changing which port load balancer uses
  nginx:
    environment:
      - ACTIVE_UPSTREAM=blue  # Change to 'green' to switch
```

#### Strategy 4: A/B Testing Deployment
```
User Group A (50%) → Model v1 → Measure performance
User Group B (50%) → Model v2 → Measure performance

Decision: Which version performs better?
         Statistically significant improvement?
         Deploy winner to 100%
```

**Risk Level**: Medium (some users see inferior model)
**Time**: Long (need statistical power)

**Use When**: Unsure which model is better
**Example**: Recommender system comparing algorithms

### 6. Deployment Failure Scenarios & Responses

| Scenario | Cause | Detection | Response |
|----------|-------|-----------|----------|
| **High Latency** | Model too large, inefficient code | Latency monitoring | Rollback, optimize, redeploy |
| **High Error Rate** | Training/serving skew | Error rate alert | Rollback, debug, fix |
| **Memory Leak** | Model not properly unloaded | Memory monitoring | Restart service, investigate |
| **Out of Memory** | Traffic surge | OOM exception | Auto-scale, increase resources |
| **Bad Predictions** | Data drift, bad update | User reports, metrics alert | Rollback, investigate drift |

---

## 🚀 ADVANCED LEVEL: Production Deployment Architecture

### 7. Complete Production Deployment Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│             Model Development & Training                     │
│            (Notebooks, scripts, experiments)                 │
└─────────────────────────┬──────────────────────────────────┘
                          │
                          ↓
┌──────────────────────────────────────────────────────────────┐
│          Automated Testing & Validation                      │
│  - Unit tests (model logic)                                  │
│  - Integration tests (with data pipeline)                    │
│  - Performance tests (latency, throughput)                   │
│  - Data validation (drift detection)                         │
└─────────────────────────┬──────────────────────────────────┘
                          │
                ✅ All tests pass?
                          │
       ┌──────────────────┴──────────────────┐
       │ No (Fix issues)                     │ Yes
       ↓                                     ↓
  Back to dev           ┌──────────────────────────────────────┐
                        │   Build & Push Container             │
                        │  - Create Docker image               │
                        │  - Push to registry                  │
                        │  - Tag with model version            │
                        └─────────────────┬──────────────────┘
                                          │
                                          ↓
                        ┌──────────────────────────────────────┐
                        │      Deploy to Staging               │
                        │  - Run on staging environment        │
                        │  - Final validation tests            │
                        │  - Monitor for 24-48 hours          │
                        └─────────────────┬──────────────────┘
                                          │
                        ┌─────────────────┴─────────────────┐
                        │ Issues found?                     │
       ┌────────────────┴────────────────┐                 │
       │ Yes (Rollback)                  │ No (Proceed)   │
       ↓                                 ↓                 ↓
   Back to dev              ┌──────────────────────────────────────┐
                            │   Deploy to Production               │
                            │   (Using deployment strategy:        │
                            │    shadow/canary/blue-green)         │
                            └─────────────────┬──────────────────┘
                                              │
                                              ↓
                            ┌──────────────────────────────────────┐
                            │    Production Monitoring             │
                            │  - Latency monitoring                │
                            │  - Error rate tracking               │
                            │  - Data drift detection              │
                            │  - Model performance                 │
                            │  - Alert thresholds                  │
                            └─────────────────┬──────────────────┘
                                              │
                            ┌─────────────────┴─────────────────┐
                            │ Issues detected?                  │
       ┌────────────────────┴────────────────┐                │
       │ Yes (Immediate Rollback)            │ No (Continue) │
       ↓                                     ↓               ↓
   Previous model    ┌──────────────────────────────────────────┐
                     │    Continuous Monitoring                 │
                     │  - Track ground truth                    │
                     │  - Collect feedback                      │
                     │  - Identify edge cases                   │
                     └─────────────────┬──────────────────────┘
                                       │
                                       ↓
                     ┌──────────────────────────────────────────┐
                     │    Retraining Decision                   │
                     │  - Retrain when drift detected           │
                     │  - Retrain on new data                   │
                     │  - Back to development                   │
                     └──────────────────────────────────────────┘
```

### 8. Deployment Configuration

```yaml
# deployment_config.yaml
model:
  name: "sentiment-classifier"
  version: "2.1.0"
  framework: "transformers"

serving:
  framework: "fastapi"
  workers: 4
  timeout_seconds: 30
  
resources:
  cpu: "2"
  memory: "4Gi"
  gpu: "0"  # 0 means no GPU
  
scaling:
  min_replicas: 2
  max_replicas: 10
  target_cpu_utilization: 70%
  scale_down_minutes: 5
  
deployment_strategy:
  type: "canary"  # Options: shadow, canary, blue-green
  canary_percentage: 10
  canary_duration_hours: 1
  error_threshold: 0.01  # Rollback if error rate > 1%
  
monitoring:
  metrics:
    - latency_p99
    - error_rate
    - throughput
  alert_rules:
    - name: "high_latency"
      condition: "latency_p99 > 500ms"
      action: "page_oncall"
    - name: "high_error_rate"
      condition: "error_rate > 5%"
      action: "rollback"

rollback:
  enabled: true
  max_retries: 3
```

### 9. Serving Framework Comparison

| Framework | Latency | Throughput | Ease | Production Ready |
|-----------|---------|-----------|------|-----------------|
| **Flask** | High | Low | Easy | No (use Gunicorn) |
| **FastAPI** | Low | High | Very Easy | Yes |
| **TensorFlow Serving** | Very Low | Very High | Hard | Yes |
| **Ray Serve** | Low | Very High | Medium | Yes |
| **BentoML** | Low | High | Medium | Yes |

### 10. Production Checklist

Before deploying to production:

**Model Validation**:
- [ ] Model accuracy meets SLA
- [ ] Performance validated on held-out test set
- [ ] Edge cases tested
- [ ] Model card documented

**Infrastructure**:
- [ ] Container images built and scanned for vulnerabilities
- [ ] Resource requirements validated
- [ ] Auto-scaling configured
- [ ] Rollback procedures documented

**Monitoring & Alerting**:
- [ ] Logging configured (structure, sampling rate)
- [ ] Metrics dashboards created
- [ ] Alert rules set and tested
- [ ] On-call runbook documented

**Security & Compliance**:
- [ ] Input validation in place
- [ ] Rate limiting configured
- [ ] Access controls implemented
- [ ] Compliance requirements met

**Testing**:
- [ ] Load testing completed (meets latency SLA under expected load)
- [ ] Failure mode testing (what happens if database is down?)
- [ ] Staged rollout plan approved
- [ ] Rollback procedure tested

---

## 💡 LLM-Specific Deployment Considerations

### Deployment Patterns for LLMs

```
Option 1: Full Model Deployment (Self-Hosted)
  - Deploy entire LLM (7B-70B parameters)
  - Pros: Full control, no API costs
  - Cons: High GPU cost ($5000+/month)
  - Use: High volume, proprietary data

Option 2: API-Based (OpenAI, Anthropic, etc.)
  - Call external API (GPT-4, Claude, etc.)
  - Pros: No infrastructure, always latest
  - Cons: Token costs, data privacy concerns
  - Use: Low volume, non-sensitive data

Option 3: Fine-tuned Model
  - Start with base model, fine-tune on custom data
  - Pros: Better quality, domain-specific
  - Cons: Requires tuning infrastructure
  - Use: Medium volume, specialized tasks

Option 4: Hybrid (RAG + API)
  - Retrieve relevant documents + call API
  - Pros: Cost-effective, higher quality
  - Cons: Complexity
  - Use: Most real-world applications
```

### LLM Deployment Challenges

```python
# Challenge 1: Quantization (Reduce model size)
# Original: 70B model = 140GB
# Quantized: 70B model = 35GB (int8) or 17.5GB (int4)
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b",
    load_in_8bit=True  # Reduce memory by 75%!
)

# Challenge 2: Token cost optimization
# Each token costs money, optimize carefully
system_prompt = "You are a helpful assistant."  # Counted once (cached)
user_input = "What is 2+2?"  # Counted each request
# Total tokens = len(system_prompt) + len(user_input)

# Challenge 3: Latency with streaming
# Option A: Wait for full response (poor UX)
# Option B: Stream tokens to user (better UX)
def stream_response(prompt):
    with client.messages.stream(...) as stream:
        for text in stream.text_stream:
            yield text  # Send each token as it arrives
```

---

## 📚 Real-World Example: End-to-End Deployment

### Complete Deployment Code

```python
# 1. Model Training & Versioning
import mlflow
import pickle

mlflow.set_experiment("sentiment-v2")

with mlflow.start_run():
    model = train_model(X_train, y_train)
    
    # Evaluate
    accuracy = evaluate_model(model, X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    
    # Save model
    mlflow.sklearn.log_model(model, "model")
    model_uri = mlflow.get_artifact_uri("model")

# 2. Create API
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class PredictionRequest(BaseModel):
    text: str

model = mlflow.sklearn.load_model(model_uri)

@app.post("/predict")
async def predict(request: PredictionRequest):
    try:
        prediction = model.predict([request.text])
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 3. Docker containerization
# Dockerfile
# FROM python:3.9-slim
# WORKDIR /app
# COPY requirements.txt .
# RUN pip install -r requirements.txt
# COPY . .
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0"]

# 4. Monitoring
from prometheus_client import Counter, Histogram
import time

predictions_total = Counter('predictions_total', 'Total predictions')
prediction_latency = Histogram('prediction_latency', 'Prediction latency')

@app.post("/predict")
@prediction_latency.time()
async def predict(request: PredictionRequest):
    predictions_total.inc()
    # ... prediction code ...
```

---

## 🔗 Next Steps

1. **Container**: Read [05_Docker_Containerization.md](05_Docker_Containerization.md)
2. **Monitor**: Read [04_Monitoring_Data_Drift.md](04_Monitoring_Data_Drift.md)
3. **Practice**: Complete [07_Mini_Project_LLMOps_Pipeline.md](07_Mini_Project_LLMOps_Pipeline.md)

