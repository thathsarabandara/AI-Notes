# 03. Quantization: Shrinking the Model without Losing the Brain

Quantization is the process of reducing the precision of the numbers representing model weights (e.g., from 16-bit to 4-bit) to save memory and increase speed.

---

## 🟢 Level 1: Beginner - Bits and Precision

### What is Precision?
Weights in an LLM are usually stored as floating-point numbers.
*   **FP32 (Full Precision)**: 32 bits per number. Very accurate, very heavy. (4 bytes/param)
*   **FP16 / BF16 (Half Precision)**: 16 bits per number. The industry standard for training. (2 bytes/param)
*   **INT8 / INT4 (Quantized)**: 8 bits or 4 bits per number. Significantly smaller. (1 byte or 0.5 bytes/param)

### The Impact of Quantization
*   **A 7B Model**:
    *   FP16: ~14GB VRAM
    *   INT8: ~7GB VRAM
    *   INT4: ~3.5GB VRAM (Can run on a phone or basic laptop!)

---

## 🟡 Level 2: Intermediate - Quantization Methods

### 1. PTQ (Post-Training Quantization)
Quantizing a model **after** it has already been trained. This is the most common method.
*   **GGUF (llama.cpp)**: Optimized for CPU inference. Supports many "quants" (q4_k_m, q8_0).
*   **GPTQ**: Optimized for GPU inference. Very efficient for 4-bit quantization.
*   **AWQ (Activation-aware Weight Quantization)**: Protects the most important weights (outliers) during quantization, leading to better accuracy than GPTQ.

### 2. QAT (Quantization-Aware Training)
Simulating quantization **during** training. The model learns to be robust to the loss of precision.
*   More accurate than PTQ but requires full training resources.

### 3. EXL2
The successor to GPTQ, allowing for "fractional" bitrates (e.g., 4.65 bits per weight) to perfectly fit a specific VRAM target.

---

## 🔴 Level 3: Expert - Advanced Quantization Theory

### 1. The Challenge of Outliers
In LLM activations, a small number of features have much larger values than others.
*   **LLM.int8()**: Separates outlier columns and processes them in FP16, while processing everything else in INT8.
*   **SmoothQuant**: Migrates the "difficulty" of quantization from activations to weights, making it easier to quantize both to INT8.

### 2. KV-Cache Quantization
When generating long sequences, the **Key-Value (KV) Cache** takes up more VRAM than the model weights!
*   Experts quantize the KV-Cache to **INT8** or **FP8** to allow for much longer context windows (e.g., 32k tokens) on the same hardware.

### 3. FP8: The New Frontier
With NVIDIA H100s, **FP8** (8-bit floating point) is becoming the standard for both training and inference. It offers the speed of INT8 with better numerical stability for training.

### 4. BitNet & 1.58-bit Models
Cutting-edge research into "Binary" or "Ternary" LLMs where weights are only {-1, 0, 1}.
*   These models require **no multiplication** (only addition), leading to massive hardware speedups.

---

## 🛠️ Summary Tooling
*   **llama.cpp**: Best for GGUF/CPU.
*   **AutoGPTQ / AutoAWQ**: Best for GPU deployments.
*   **bitsandbytes**: The library behind QLoRA and 8-bit transformers.
*   **vLLM**: High-throughput inference engine that supports AWQ and GPTQ.
