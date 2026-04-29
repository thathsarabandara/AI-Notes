# 08. Fine-Tuning & Model Optimization: Complete Guide

This module covers the essential techniques for adapting Large Language Models (LLMs) to specific tasks and optimizing them for deployment. Each file is structured to take you from **Beginner** (concepts) to **Expert** (advanced implementation).

---

## 📚 Module Contents

### 1. [Fine-Tuning vs Prompting vs RAG](file:///home/thathsara-bandara/Desktop/Thathsara/notes/ai/08.Fine-Tuning%20&%20Model%20Optimization/01_Fine_Tuning_vs_Prompting_vs_RAG.md)
*   **Beginner**: Definitions and the "Lawyer" analogy.
*   **Intermediate**: Decision matrix, latency, and cost analysis.
*   **Expert**: Hybrid strategies (RAFT), evaluation frameworks (RAGAS), and small-model distillation.

### 2. [LoRA & PEFT Deep Dive](file:///home/thathsara-bandara/Desktop/Thathsara/notes/ai/08.Fine-Tuning%20&%20Model%20Optimization/02_LoRA_and_PEFT.md)
*   **Beginner**: Why standard fine-tuning is too expensive for most users.
*   **Intermediate**: The math of Low-Rank Adaptation (Rank, Alpha).
*   **Expert**: QLoRA, DoRA, Flash Attention 2, and Memory Management.

### 3. [Quantization Techniques](file:///home/thathsara-bandara/Desktop/Thathsara/notes/ai/08.Fine-Tuning%20&%20Model%20Optimization/03_Quantization.md)
*   **Beginner**: Bits and precision (FP16 vs INT4).
*   **Intermediate**: GGUF, AWQ, and GPTQ formats.
*   **Expert**: Outlier management (LLM.int8()), KV-Cache quantization, and FP8 training.

### 4. [Model Compression (Pruning & Distillation)](file:///home/thathsara-bandara/Desktop/Thathsara/notes/ai/08.Fine-Tuning%20&%20Model%20Optimization/04_Model_Compression.md)
*   **Beginner**: Pruning vs Distillation concepts.
*   **Intermediate**: Teacher-Student models and Structured vs Unstructured pruning.
*   **Expert**: SparseGPT, Speculative Decoding, and Grouped-Query Attention (GQA).

### 5. [Mini-Project: Stoic Assistant](file:///home/thathsara-bandara/Desktop/Thathsara/notes/ai/08.Fine-Tuning%20&%20Model%20Optimization/05_Mini_Project.md)
*   **Goal**: Fine-tune Llama-3-8B in 1.5 hours using QLoRA to create a Stoic Philosophy assistant.
*   **Stack**: Unsloth, Google Colab, Hugging Face.

---

## 🚀 Recommended Learning Path

1.  **Start with Module 01** to understand the strategic landscape.
2.  **Move to Module 02 & 03** to learn the technical "how-to" of modern model adaptation.
3.  **Read Module 04** to understand how models are optimized for production at scale.
4.  **Execute Module 05** to get hands-on experience fine-tuning a real-world model.

---

## 🛠️ Key Tools Covered
*   **Hugging Face PEFT/TRL**: The core libraries for training.
*   **Unsloth**: The fastest way to fine-tune today.
*   **bitsandbytes**: For quantization and memory efficiency.
*   **llama.cpp**: For running models on local hardware.
