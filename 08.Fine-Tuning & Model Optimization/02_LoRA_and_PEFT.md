# 02. LoRA & PEFT: Parameter-Efficient Fine-Tuning

This guide covers Parameter-Efficient Fine-Tuning (PEFT) techniques, focusing on LoRA, QLoRA, and advanced weight decomposition methods.

---

## 🟢 Level 1: Beginner - Why PEFT?

### The Problem: Full Fine-Tuning is Expensive
Standard fine-tuning updates **all** parameters of a model.
*   **Memory**: A 7B model (FP16) requires ~14GB VRAM just to load. Training requires ~80GB+ VRAM for gradients and optimizer states.
*   **Storage**: Every fine-tuned version is a full copy of the model (14GB each).

### The Solution: PEFT
PEFT (Parameter-Efficient Fine-Tuning) only updates a tiny fraction (<1%) of the parameters.
*   **LoRA (Low-Rank Adaptation)** is the gold standard. Instead of updating the original weight matrix $W$, we learn two smaller matrices $A$ and $B$.
*   **Analogy**: Instead of repainting the entire house, you just add a few high-quality stickers that change the look.

---

## 🟡 Level 2: Intermediate - How LoRA Works

### The Math (Simplified)
For a weight matrix $W$ ($d \times d$), we freeze $W$ and add a delta:
$$W_{new} = W + \Delta W = W + (B \times A)$$
Where:
*   $A$ is a $r \times d$ matrix.
*   $B$ is a $d \times r$ matrix.
*   $r$ (Rank) is a very small number (e.g., 8, 16, or 64).

### Key Hyperparameters
1.  **Rank ($r$)**: Determines the number of trainable parameters. Higher $r$ = more expressive but more memory. Usually 8-64 is enough.
2.  **Alpha ($\alpha$)**: A scaling factor for the LoRA weights. Usually set to $2 \times r$.
3.  **Target Modules**: Which layers to apply LoRA to. Usually `q_proj`, `v_proj`, `k_proj`, and `o_proj` in the Attention block.

### Benefits of LoRA
*   **VRAM Savings**: Train 7B models on 16GB-24GB GPUs (like RTX 3090/4090).
*   **Portability**: LoRA "adapters" are tiny (10MB - 100MB). You can swap them instantly on top of the base model.
*   **No Latency**: At inference, $W$ and $BA$ can be merged: $W_{merged} = W + BA$.

---

## 🔴 Level 3: Expert - QLoRA, DoRA, and Optimization

### 1. QLoRA (Quantized LoRA)
QLoRA allows fine-tuning on even less memory by:
*   **4-bit NormalFloat (NF4)**: Quantizing the base model to 4 bits while keeping the LoRA adapters in 16-bit.
*   **Double Quantization**: Quantizing the quantization constants themselves.
*   **Paged Optimizers**: Offloading optimizer states to CPU RAM when VRAM spikes.
*   **Impact**: You can train a 70B model on a single 48GB A6000 GPU.

### 2. DoRA (Weight-Decomposed Low-Rank Adaptation)
DoRA decomposes the weight update into **Magnitude** and **Direction**.
*   Standard LoRA updates both together, which can be less stable.
*   DoRA updates them separately, allowing it to mimic full fine-tuning performance more closely while maintaining PEFT efficiency.

### 3. Memory Optimization Techniques
*   **Gradient Checkpointing**: Trading compute for memory. It doesn't store all activations during forward pass, recalculating them during backward pass. Saves ~30-50% VRAM.
*   **Flash Attention 2**: Optimized CUDA kernels for attention that reduce memory usage from quadratic $O(n^2)$ to linear $O(n)$ with respect to sequence length.
*   **DeepSpeed / FSDP**: Using sharding to distribute model weights and gradients across multiple GPUs.

### 4. PEFT Selection Guide
*   **Use LoRA**: For general tasks on consumer hardware.
*   **Use QLoRA**: When the model is too big for your VRAM (e.g., 30B+ models on 24GB VRAM).
*   **Use IA3**: Even more efficient than LoRA, uses learned vectors to scale activations.
*   **Use Prompt/Prefix Tuning**: If you want to keep the model weights entirely frozen and only train "soft tokens."

---

## 🛠️ Summary Tooling
*   **Hugging Face `peft` library**: The standard library for implementing these.
*   **Unsloth**: An ultra-optimized library that makes LoRA/QLoRA training 2x faster and uses 70% less memory.
*   **Axolotl**: A configuration-based wrapper for training LLMs with various PEFT methods.
