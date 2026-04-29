# 03. Versioning, Experiment Tracking & Model Registry

## Overview

Versioning enables reproducibility. Experiment tracking enables learning. Model registry enables deployment. Together, they form the backbone of professional MLOps.

---

## 🎓 BEGINNER LEVEL: Why Versioning Matters

### 1. The Versioning Problem

```
Scientist: "Which model was best?"
          ├─ model.pkl?
          ├─ model_final.pkl?
          ├─ model_final_v2.pkl?
          ├─ model_final_actual.pkl?
          └─ model_final_REAL.pkl?

Next week:
Scientist: "Which hyperparameters did I use?"
          "What data did I use?"
          "What was the accuracy exactly?"
          "Can I reproduce this?"

Answer: "😱"
```

### 2. What Needs Versioning?

| What | Why | How |
|-----|-----|-----|
| **Model** | Need to compare performance | Assign version numbers (1.0, 1.1) |
| **Data** | Data changes over time, results change | Track data commits, hashes, manifests |
| **Code** | Logic changes affect results | Git commits, tags |
| **Configuration** | Hyperparameters affect results | YAML/JSON files, versioned |
| **Dependencies** | Package versions matter | requirements.txt with pinned versions |

### 3. Versioning Strategies

#### Strategy 1: Semantic Versioning (Most Common)
```
Format: MAJOR.MINOR.PATCH
Example: 2.1.3

2.1.3
↑ MAJOR: Incompatible API changes (new architecture)
  MINOR: Backward compatible feature (new data source)
    PATCH: Bug fix (hyperparameter tuning)

Examples:
  1.0.0 - Initial production model
  1.0.1 - Bug fix in preprocessing
  1.1.0 - Add new feature
  2.0.0 - Complete retrain, different results
```

#### Strategy 2: Date-Based Versioning
```
Format: YYYY.MM.DD-HH.MM
Example: 2024.04.22-14.30 (trained April 22, 2024 at 2:30 PM)

Pros: Know when model was trained
Cons: Doesn't indicate quality or changes
```

#### Strategy 3: Git Commit Versioning
```
Format: {commit_hash}
Example: a3f7d2c9 (first 8 characters)

Pros: Reproducible from exact code
Cons: Doesn't scale to many experiments
```

---

## 🔧 INTERMEDIATE LEVEL: Experiment Tracking

### 4. What is Experiment Tracking?

Experiment tracking = Automatically logging all aspects of a training run.

```
Without tracking:
  Scientist runs model training
  Manually writes down:
    - Accuracy: 92%
    - F1: 0.91
    - Date: April 22
    - Hyperparams: learning_rate=0.001, batch_size=32
  (Often forgets details)

With tracking:
  Scientist runs model training with tracking
  System automatically logs:
    - Accuracy: 0.9234 (exact value)
    - Precision: 0.921
    - Recall: 0.925
    - F1: 0.9227
    - Learning curves (plot saved)
    - Model architecture
    - All hyperparameters
    - Date: 2024-04-22T14:30:25Z
    - Duration: 15 minutes
    - Python version, library versions
    - Reproducible: Can train again with same results
    - Model file saved automatically
```

### 5. What to Track

```python
# ✅ Track everything!

# Hyperparameters
learning_rate = 0.001
batch_size = 32
epochs = 100
optimizer = "Adam"
mlflow.log_params({
    "learning_rate": learning_rate,
    "batch_size": batch_size,
    "epochs": epochs,
    "optimizer": optimizer,
})

# Metrics (track continuously)
for epoch in range(epochs):
    train_loss = train_epoch()
    val_accuracy = evaluate()
    mlflow.log_metric("train_loss", train_loss, step=epoch)
    mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)

# Artifacts (files)
save_plot("learning_curve.png")
mlflow.log_artifact("learning_curve.png")

# Model
mlflow.sklearn.log_model(model, "model")

# Tags (metadata)
mlflow.set_tag("model_type", "random_forest")
mlflow.set_tag("data_version", "v2.1")
mlflow.set_tag("purpose", "production")
```

### 6. Using MLflow for Experiment Tracking

#### Installation & Setup
```bash
pip install mlflow
mlflow ui  # Start web UI (localhost:5000)
```

#### Basic Usage
```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier

# Set experiment
mlflow.set_experiment("sentiment-classification")

# Start a run (one training session)
with mlflow.start_run():
    # Log parameters
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=10)
    model.fit(X_train, y_train)
    
    # Log metrics
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    print(f"Run ID: {mlflow.active_run().info.run_id}")
```

#### Searching & Comparing Runs
```python
# Search all runs for this experiment
runs = mlflow.search_runs(
    experiment_names=["sentiment-classification"],
    filter_string="metrics.accuracy > 0.9",
    order_by=["metrics.accuracy DESC"],
    max_results=5
)

print(runs[["run_id", "params.n_estimators", "metrics.accuracy"]])
#                              run_id  params.n_estimators  metrics.accuracy
# 0  3e4b2a7c-1234-5678-abcd-ef0123456789              100             0.924
# 1  4f5c3b8d-2345-6789-bcde-fg1234567890              150             0.921
```

#### Loading Model from Experiment
```python
# Find best run
best_run = runs.iloc[0]

# Load model
model_uri = f"runs://{best_run['run_id']}/model"
model = mlflow.sklearn.load_model(model_uri)

# Use it
prediction = model.predict(X_new)
```

---

## 🚀 ADVANCED LEVEL: Model Registry & Versioning

### 7. Model Registry

Model registry = Central repository for managing models.

```
┌─────────────────────────────────┐
│     MLflow Model Registry       │
├─────────────────────────────────┤
│  Model: sentiment-classifier    │
│  ├─ Version 1 (archived)        │
│  ├─ Version 2 (staged)          │
│  ├─ Version 3 (production)      │ ← Current
│  ├─ Version 4 (staging)         │
│  └─ Version 5 (none)            │
└─────────────────────────────────┘
```

#### Registering Models
```python
import mlflow

# After training (in mlflow.start_run() context)
mlflow.sklearn.log_model(
    model, 
    "model",
    registered_model_name="sentiment-classifier"
)
# Creates version 1 automatically

# Later, after more training
with mlflow.start_run():
    model2 = train_improved_model()
    mlflow.sklearn.log_model(
        model2,
        "model",
        registered_model_name="sentiment-classifier"
    )
    # Creates version 2
```

#### Managing Model Stages
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Transition version to staging (for testing)
client.transition_model_version_stage(
    name="sentiment-classifier",
    version=2,
    stage="Staging"
)

# After validation, promote to production
client.transition_model_version_stage(
    name="sentiment-classifier",
    version=2,
    stage="Production"
)

# Old production version becomes archived
client.transition_model_version_stage(
    name="sentiment-classifier",
    version=1,
    stage="Archived"
)
```

#### Model Stages Explained
```
Development → Staging → Production → Archived

Development:  Newly created, experimental
Staging:      Ready for testing, awaiting validation
Production:   Currently used by applications
Archived:     Retired, kept for reference/rollback
```

### 8. Data Versioning

Models depend on data. Data changes = results change.

```python
# ❌ Not versioned (hard to debug later)
def load_data():
    return pd.read_csv("data.csv")

# ✅ Versioned (reproducible)
DATA_VERSION = "2024-04-15"
def load_data(version=DATA_VERSION):
    return pd.read_csv(f"data/sentiment_{version}.csv")

mlflow.log_param("data_version", DATA_VERSION)
```

#### Data Versioning Approaches

**Approach 1: Manual Snapshots**
```
data/
├── sentiment_2024-01-15.csv
├── sentiment_2024-02-01.csv
├── sentiment_2024-03-10.csv  ← Version 2 used this
├── sentiment_2024-04-15.csv  ← Version 3 used this
└── README.md (documents what changed)
```

**Approach 2: DVC (Data Version Control)**
```bash
# Initialize DVC
dvc init

# Track data file
dvc add data/sentiment.csv
# Creates sentiment.csv.dvc (gitignored sentinel)

# Commit changes
git add sentiment.csv.dvc
git commit -m "Update sentiment data"

# Later, retrieve specific version
git checkout <commit_hash>
dvc checkout
# Restores data from that commit
```

**Approach 3: Feature Store**
```
Feature Store (Feast, Tecton, Hopsworks)
  ├─ Version 1: n_words, has_emoji, sentiment
  ├─ Version 2: n_words, has_emoji, sentiment, is_capitalized
  └─ Version 3: n_words, has_emoji, sentiment, is_capitalized, word_complexity
  
Benefits:
  - Shared features across teams
  - Automatic versioning
  - Feature serving
  - Feature monitoring
```

### 9. Complete Versioning Workflow

```python
import mlflow
from datetime import datetime
import yaml

# 1. Define versions
CONFIG = {
    "experiment": "sentiment-v3",
    "model_version": "3.1.0",
    "data_version": "2024-04-15",
    "hyperparams": {
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 100,
    },
    "model_type": "random_forest",
}

# Save config
with open(f"experiments/config_{CONFIG['model_version']}.yaml", 'w') as f:
    yaml.dump(CONFIG, f)

# 2. Setup MLflow
mlflow.set_experiment(CONFIG["experiment"])

with mlflow.start_run():
    # Log all versioning info
    mlflow.log_param("model_version", CONFIG["model_version"])
    mlflow.log_param("data_version", CONFIG["data_version"])
    for param, value in CONFIG["hyperparams"].items():
        mlflow.log_param(param, value)
    
    mlflow.set_tag("model_type", CONFIG["model_type"])
    mlflow.set_tag("production_candidate", False)
    
    # Train
    data = load_data(CONFIG["data_version"])
    model = train_model(data, **CONFIG["hyperparams"])
    
    # Evaluate
    metrics = evaluate(model, X_test, y_test)
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(metric_name, metric_value)
    
    # Register model
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="sentiment-classifier"
    )
    
    run_id = mlflow.active_run().info.run_id
    print(f"✅ Trained model version {CONFIG['model_version']}")
    print(f"📊 Run ID: {run_id}")
    print(f"🔗 Metrics: {metrics}")

# 3. Later: Promote to production
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_version = client.get_latest_versions("sentiment-classifier")[0].version

client.transition_model_version_stage(
    name="sentiment-classifier",
    version=model_version,
    stage="Production"
)
```

---

## 💡 Advanced Concepts

### 10. Hyperparameter Versioning

Hyperparameter = Model knob that affects learning

```python
# Track hyperparameter changes
mlflow.log_param("learning_rate", 0.001)      # Experiment 1
mlflow.log_param("learning_rate", 0.0001)     # Experiment 2 (changed!)
mlflow.log_param("batch_size", 32)            # Same across experiments
mlflow.log_param("batch_size", 64)            # Changed in exp 3!

# Compare in MLflow UI:
# Experiment | LR    | Batch | Accuracy
# 1          | 0.001 | 32    | 0.920
# 2          | 0.0001| 32    | 0.918
# 3          | 0.001 | 64    | 0.925  ← Best!
```

### 11. Model Card Documentation

Every registered model should have a model card:

```markdown
# Model Card: Sentiment Classifier v3.1

## Model Details
- **Architecture**: Random Forest
- **Training Data**: Sentiment dataset v2024-04-15
- **Training Date**: 2024-04-22
- **Owner**: ML Team

## Performance
- **Accuracy**: 92.4%
- **Precision**: 92.1%
- **Recall**: 92.5%
- **Test Set**: Movie reviews (5000 samples)

## Limitations
- Only trained on English reviews
- Struggles with sarcasm
- May not generalize to other domains

## Deployment Info
- **Serving Framework**: FastAPI
- **Expected Latency**: <100ms
- **Memory Required**: 150MB

## Ethical Considerations
- Bias evaluation: Gender bias = 1.2% (acceptable)
- May misclassify minority languages
```

### 12. Versioning Best Practices

| Practice | Why |
|----------|-----|
| **Every model gets unique ID** | Reproducibility |
| **Config in version control** | Audit trail |
| **Model + metadata together** | Context preserved |
| **Automated registry transitions** | Reduces human error |
| **Archive old models** | Rollback capability |
| **Document model lineage** | Understand dependencies |

---

## 🔗 Practical Example: End-to-End

```python
# train_and_register.py

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_and_register():
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Setup experiment
    mlflow.set_experiment(config["experiment_name"])
    
    with mlflow.start_run(description="Production candidate"):
        # Log everything
        mlflow.log_params(config["hyperparams"])
        mlflow.set_tag("data_version", config["data_version"])
        mlflow.set_tag("purpose", "sentiment_analysis")
        
        # Load data
        X, y = load_data(config["data_version"])
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        
        # Train
        model = RandomForestClassifier(**config["hyperparams"])
        model.fit(X_train, y_train)
        
        # Evaluate
        accuracy = model.score(X_test, y_test)
        mlflow.log_metric("accuracy", accuracy)
        
        # Register
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="sentiment-classifier"
        )
        
        print(f"✅ Registered model with accuracy {accuracy:.4f}")

if __name__ == "__main__":
    train_and_register()
```

---

## 📚 Tools Comparison

| Tool | Experiment Tracking | Model Registry | Data Versioning |
|------|-------------------|-----------------|-----------------|
| **MLflow** | ✅ Best | ✅ Yes | ❌ Limited |
| **Weights & Biases** | ✅ Great | ✅ Yes | ✅ Yes |
| **Neptune.ai** | ✅ Great | ❌ No | ✅ Yes |
| **DVC** | ❌ No | ❌ No | ✅ Best |
| **Git** | ❌ No | ❌ No | ✅ Yes |

---

## 🔗 Next Steps

1. **Learn Monitoring**: [04_Monitoring_Data_Drift.md](04_Monitoring_Data_Drift.md)
2. **Learn MLflow**: [06_MLflow_Complete_Guide.md](06_MLflow_Complete_Guide.md)
3. **Practice**: [07_Mini_Project_LLMOps_Pipeline.md](07_Mini_Project_LLMOps_Pipeline.md)

