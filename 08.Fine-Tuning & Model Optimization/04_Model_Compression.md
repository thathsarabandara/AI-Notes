# 04. Model Compression: Pruning, Distillation, and More

Beyond quantization, model compression involves structural changes to reduce model size and increase inference speed.

---

## 🟢 Level 1: Beginner - Making Models Smaller

### Why Compress?
Quantization changes the "resolution" of the model, but Compression changes the "shape" of the model.
*   **Analogy**: If quantization is like lowering the quality of a video (720p vs 1080p), compression is like cutting out the scenes that don't matter.

### Core Techniques
1.  **Pruning**: Removing redundant or unimportant weights.
2.  **Knowledge Distillation**: A small model (Student) learning from a big model (Teacher).

---

## 🟡 Level 2: Intermediate - Mechanics

### 1. Knowledge Distillation (KD)
*   The **Teacher model** (e.g., GPT-4) generates labels or "soft targets" (probabilities).
*   The **Student model** (e.g., a tiny 1B model) is trained to match the Teacher's output.
*   **Result**: The Student becomes much smarter than if it were trained on raw data alone. This is how models like **DistilBERT** or **Phi-3** are created.

### 2. Pruning
*   **Unstructured Pruning**: Removing individual weights. Good for compression but hard for hardware to speed up.
*   **Structured Pruning**: Removing entire layers or attention heads. This leads to direct speedups on standard GPUs.

---

## 🔴 Level 3: Expert - Advanced Compression

### 1. SparseGPT & One-Shot Pruning
Pruning usually requires retraining. **SparseGPT** allows you to prune 50% of an LLM's weights in a single pass without any retraining, with minimal loss in accuracy.

### 2. Low-Rank Factorization
Approximating a large matrix by decomposing it into two smaller ones (similar to LoRA, but applied to the base weights permanently).

### 3. Architecture Optimization
*   **Grouped-Query Attention (GQA)**: Instead of every Query head having its own Key/Value head, they share them. This significantly reduces the size of the KV-Cache. (Used in Llama-3).
*   **Speculative Decoding**: Using a tiny "Draft" model to predict tokens, which are then verified by a large "Oracle" model. This can speed up inference by 2x-3x without losing quality.

### 4. Layer Pruning / Depth Pruning
Removing the middle layers of a model. Research shows that middle layers in deep LLMs are often redundant. You can prune a 32-layer model down to 24 layers with almost no performance drop.

---

## 🛠️ Summary Recommendation

*   **For maximum speed**: Use **Distillation** to create a small model, then apply **GQA** and **Speculative Decoding**.
*   **For maximum memory savings**: Use **Quantization (4-bit)** combined with **Layer Pruning**.
*   **For production**: **Speculative Decoding** is currently the most popular "Expert" trick for speeding up high-end LLMs.
