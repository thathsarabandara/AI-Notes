# Model Deployment & Containerization with Docker

This guide covers the transition from a local machine model to a production-ready containerized service.

---

## 1. Introduction to Containerization
Containerization (using **Docker**) is the standard for MLOps. It solves the "it works on my machine" problem by bundling the model, code, dependencies, and environment into a single image.

### Why Docker for ML?
- **Environment Parity**: Training environment matches the production environment.
- **Portability**: Run the same container on AWS, Azure, or local servers.
- **Isolation**: Prevent dependency conflicts (e.g., conflicting versions of CUDA or TensorFlow).

---

## 2. Dockerizing a Model Service (Beginner)

To deploy a model, we typically wrap it in a REST API (like **FastAPI**).

### A Simple `Dockerfile`
```dockerfile
# Use a lightweight Python image
FROM python:3.9-slim

# Set the working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the model and service code
COPY model.joblib .
COPY main.py .

# Expose the port FastAPI runs on
EXPOSE 8000

# Start the service
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Best Practices (Advanced)
- **Multi-stage builds**: Keep the final image small by separating build-time dependencies from runtime.
- **Non-root users**: Run containers as non-root for security.
- **Layer caching**: Order commands so that infrequently changed steps (like `pip install`) are at the top.

---

## 3. Model Serving Patterns (Intermediate)

### REST vs. gRPC
- **REST (FastAPI)**: Easy to use, human-readable (JSON). Good for most web apps.
- **gRPC**: Low latency, binary serialization. Best for high-performance microservices.

### Deployment Strategies
1. **Shadow Deployment**: Traffic is mirrored to the new model, but its results are discarded. Used to test performance without impacting users.
2. **Canary Deployment**: A small percentage (e.g., 5%) of users are routed to the new model.
3. **Blue-Green Deployment**: Two identical environments. Switch traffic entirely once the "Green" (new) version is verified.

---

## 4. LLMOps: Serving Large Models (Expert)

For LLMs, standard Docker patterns often fall short due to memory and GPU requirements.

### Specialized Serving Frameworks
- **vLLM**: High-throughput serving with PagedAttention.
- **TGI (Text Generation Inference)**: Hugging Face's optimized toolkit.
- **NVIDIA Triton**: Multi-model serving with dynamic batching.

### Key Metrics for LLM Deployment
- **TTFT (Time to First Token)**: Latency until the first token is generated.
- **TPS (Tokens Per Second)**: Throughput of the generation process.

---

## 5. Summary Checklist
- [ ] Is the model file included in the Docker image?
- [ ] Are environment variables used for secrets (API keys)?
- [ ] Is a health check endpoint implemented?
- [ ] Is the image scanned for vulnerabilities?
