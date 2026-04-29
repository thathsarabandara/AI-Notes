# Mini Project: End-to-End LLMOps Pipeline

**Goal**: Build a containerized Sentiment Analysis service with experiment tracking and simulated drift detection.
**Estimated Time**: 1 - 1.5 Hours

---

## Phase 1: Setup & Experiment Tracking (30 mins)

1. **Install Dependencies**:
   ```bash
   pip install mlflow transformers torch fastapi uvicorn pandas
   ```

2. **The Training Script (`train.py`)**:
   Create a script that "trains" (or just fine-tunes/loads) a model and logs it to MLflow.
   ```python
   import mlflow
   import mlflow.transformers
   from transformers import pipeline

   # Start an MLflow run
   with mlflow.start_run():
       # Load a pre-trained model
       sentiment_model = pipeline("sentiment-analysis")
       
       # Log parameters
       mlflow.log_param("model_name", "distilbert-base-uncased-finetuned-sst-2-english")
       
       # Log the model
       mlflow.transformers.log_model(
           transformers_model=sentiment_model,
           artifact_path="sentiment_model"
       )
       print("Model logged to MLflow!")
   ```

3. **Run it**: `python train.py`
4. **View UI**: `mlflow ui` (Open `http://localhost:5000` to see your run).

---

## Phase 2: Containerization (30 mins)

1. **The API (`app.py`)**:
   Create a FastAPI app that loads the model from MLflow.
   ```python
   from fastapi import FastAPI
   import mlflow.transformers

   app = FastAPI()
   
   # Load model (replace with your local artifact path from Phase 1)
   model_uri = "runs:/<RUN_ID>/sentiment_model" 
   pipe = mlflow.transformers.load_model(model_uri)

   @app.post("/predict")
   async def predict(text: str):
       result = pipe(text)
       return {"prediction": result}
   ```

2. **The `Dockerfile`**:
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
   ```

3. **Build & Run**:
   ```bash
   docker build -t sentiment-service .
   docker run -p 8000:8000 sentiment-service
   ```

---

## Phase 3: Simulated Monitoring (30 mins)

1. **Simulate Data Drift**:
   Create a script that sends normal English sentences vs. "Gibberish" or another language to see how the model behaves.

2. **Drift Detection Logic**:
   Write a simple logic to track the confidence scores. If confidence drops below a threshold (e.g., 0.8) for 10 consecutive requests, trigger a print statement "ALERT: Potential Data Drift Detected!"

---

## Phase 4: Expansion (Expert Challenge)
- **Evaluation**: Use `DeepEval` to test the model against a set of 10 tricky sentences (sarcasm, double negatives).
- **CI/CD**: Write a GitHub Action `.yml` file that builds the Docker image only if the `DeepEval` tests pass.

---

## Deliverables
- A running Docker container.
- An MLflow dashboard showing at least two different model versions.
- A "drift alert" log in your console.
