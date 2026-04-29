# 05. Mini-Project: Fine-Tuning Your First LLM (QLoRA)

In this 1.5-hour project, you will fine-tune a model to adopt a specific "Persona" using QLoRA and Unsloth.

---

## 🎯 Project Goal
Fine-tune **Llama-3-8B** or **Phi-3-mini** to act as a **"Stoic Philosophy Assistant"** that answers questions in the style of Marcus Aurelius.

---

## 🛠️ Prerequisites
*   **Google Colab** (Free Tier with T4 GPU is enough).
*   **Hugging Face Account** (to download Llama-3 and upload your model).
*   **Unsloth Library** (Ultra-fast fine-tuning).

---

## ⏳ Step-by-Step Guide

### Phase 1: Setup & Data Prep (20 mins)

1.  **Open a new Colab Notebook** and set Runtime to **T4 GPU**.
2.  **Install Unsloth**:
    ```bash
    pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
    pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
    ```
3.  **Prepare the Dataset**: You need examples of (User Question -> Stoic Answer).
    *   *Expert Tip*: Use a small JSONL file with 50-100 high-quality examples.
    ```python
    dataset = [
        {"instruction": "What should I do if someone insults me?", "output": "Begin the morning by saying to thyself, I shall meet with the busybody, the ungrateful, arrogant, deceitful, envious, unsocial..."},
        {"instruction": "I am stressed about my work.", "output": "Very little is needed to make a happy life; it is all within yourself, in your way of thinking."}
    ]
    ```

### Phase 2: Loading the Model with QLoRA (15 mins)

Use Unsloth to load the model in **4-bit** to save VRAM.
```python
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Rank
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
)
```

### Phase 3: Training (30 mins)

Use the Hugging Face `SFTTrainer` (Supervised Fine-tuning Trainer).
```python
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model = model,
    train_dataset = your_formatted_dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # Small number for the mini-project
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        output_dir = "outputs",
    ),
)
trainer.train()
```

### Phase 4: Testing & Saving (25 mins)

1.  **Test the model**:
    ```python
    inputs = tokenizer(["What is the secret to a good life?"], return_tensors = "pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens = 64)
    print(tokenizer.batch_decode(outputs))
    ```
2.  **Save as GGUF**: Convert your LoRA adapter + base model into a single GGUF file to run on your local computer using LM Studio or Ollama.
    ```python
    model.save_pretrained_gguf("model", tokenizer, quantization_method = "q4_k_m")
    ```

---

## 🚀 Take it Further (Expert)
1.  **W&B Logging**: Integrate Weights & Biases to track your loss curves.
2.  **DPO (Direct Preference Optimization)**: After fine-tuning, use DPO to align the model further with specific preferences.
3.  **Dataset Augmentation**: Use a larger model (GPT-4) to generate 500 more Stoic examples to improve the "Persona."

---

## 📄 Deliverables
*   A working Colab Notebook.
*   A GGUF file of your Stoic Assistant.
*   A brief summary of your model's performance vs. the base Llama-3 model.
