# Inference vs Training: Understanding the Two Modes

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)

---

## Beginner Level

### Training vs Inference: Two Different Processes

**Training** = Teaching the model (expensive, one-time)
```
Process:
1. Show examples to model
2. Model makes predictions
3. Compare to correct answers
4. Adjust weights to be better
5. Repeat millions of times

Result: Better predictions

Cost: Weeks on 1000 GPUs, millions of dollars
```

**Inference** = Using the trained model (cheap, repeated)
```
Process:
1. Get input (prompt/question)
2. Model predicts output (already trained)
3. Return prediction

Result: Answer to your question

Cost: Milliseconds on single GPU or CPU
```

### Key Differences at a Glance

```
Aspect               | Training          | Inference
---------------------|-------------------|------------------
Direction            | Forward + Backward | Forward only
Gradients            | Needed            | Not needed
Dropout              | Enabled           | Disabled
Batch normalization  | Running stats     | Frozen stats
Memory               | Huge              | Moderate
Speed                | Slow              | Fast
Goal                 | Learn patterns    | Apply patterns
Repeated            | Once in lifetime  | Billions of times
```

### Why This Matters

```
Example: GPT-4 Training
- One-time: 3 months, $100M cost
- Resulting model used by millions
- Each inference: milliseconds, cents

If inference was expensive:
- Only rich could use it
- Deployment would be impractical

This is why companies train once, serve forever
```

### The Forward Pass (Same in Both)

**Forward pass** = Computing predictions

```
Input: "What is 2+2?"
       ↓
Tokenize: [2, 1234, 2]  (1234 = "+", etc.)
       ↓
Embedding: vectors for each token
       ↓
Transformer blocks: process through layers
       ↓
Output: probability distribution over vocabulary
       ↓
Argmax: [18]  (token 18 = "4")
```

**During training**: Do this forward pass
**During inference**: Do this forward pass

Same computation! But what happens after differs.

---

## Intermediate Level

### Training: The Backward Pass

**After forward pass, during training**:

```
Step 1: Forward pass (like inference)
Input → Model → Output prediction

Step 2: Compute loss (error)
Loss = distance(prediction, correct_answer)
L = -log(P(correct_token))

Example: "What is 2+2?"
True answer: "4"
Model output: 60% "5", 30% "4", 10% other
Loss = -log(0.30) ≈ 1.20 (higher loss = worse)

Step 3: Backward pass (ONLY during training)
Compute: ∂Loss/∂parameters for ALL layers

This tells us: "Which parameters caused this error?"

Step 4: Update parameters
new_weights = old_weights - learning_rate × gradients

Go back to step 1, repeat with next batch
```

### Dropout: Enabled During Training

**Dropout** = Randomly disable neurons during training

```
Why?
- Prevents overfitting (memorizing training data)
- Forces network to learn robust features
- Multiple "perspectives" of the network

During training:
Activation before dropout:  [0.5, 0.2, 0.7, 0.3, 0.9]
Random mask (50% dropout):  [1,   0,   1,   0,   1]
After dropout:             [0.5, 0,   0.7, 0,   0.9]

Then scale up (divide by 0.5):
                            [1.0, 0,   1.4, 0,   1.8]

Why scale? Keep expected value same

During inference:
Don't dropout! All neurons active
We want full model, not random subset
Predictions would be inconsistent otherwise
```

### Batch Normalization: Different Behavior

**Batch Norm** = Normalize layer inputs

```
During training:
1. Compute statistics (mean, std) of current batch
2. Normalize to mean 0, std 1
3. Scale and shift with learnable parameters

Problem: Different batches have different statistics!
Solution: Track running average of statistics

During inference:
Use running average (not current batch)
Batch might be size 1 or have different distribution
Running average = more stable estimate

Example:
Training batch 1: pixels mean=100, std=10
Training batch 2: pixels mean=102, std=11
Running average: mean=101, std=10.5

Inference with new image: pixels mean=98, std=9
Normalize using running average, not current batch mean
```

### Memory Usage: Training vs Inference

```
Training (for 7B model):

Model weights:              14 GB (float32)
Gradients:                  14 GB (same size)
Optimizer state (Adam):     28 GB (momentum + variance)
Activations (forward):       5 GB
Intermediate gradients:      5 GB
Batch data:                  1 GB

Total: ~67 GB per GPU

Need: 8 × 80GB A100 GPUs minimum

Inference (same 7B model):

Model weights:              14 GB (can quantize to 7GB)
Activations (forward):       3 GB (batch size 1)
KV cache:                    2 GB (context length dependent)

Total: ~19 GB

Can fit on: 1 × 40GB A100 GPU
Or even: CPU (slower but possible)
```

### Quantization: Inference Optimization

**Quantization** = Use fewer bits per number

```
Standard float32:
0.2345 = [00110000, 11000111, ...] (32 bits)

Quantized int8:
0.2345 → 12 (8 bits, 0-255 range)

Benefit:
- 4× memory reduction
- 4× faster computation

Trade-off:
- Tiny accuracy loss (usually <1%)
- Worth it for inference

Training: Usually not quantized (numerical precision matters)
Inference: Often quantized (fast + cheap)

Options:
- Post-training quantization (simplest)
- Quantization-aware training (best quality)
- Dynamic quantization (flexible)
```

### Optimization: KV Cache

```
Review from context window section:

During inference, recompute entire sequence each step:
Generate token 1: compute Q,K,V for token 1
Generate token 2: compute Q,K,V for tokens 1,2 ← token 1 wasted!
Generate token 3: compute Q,K,V for tokens 1,2,3 ← tokens 1,2 wasted!

KV Cache optimization:
Generate token 1: compute Q,K,V, cache K,V
Generate token 2: compute Q for token 2 only, use cached K,V from token 1
Generate token 3: compute Q for token 3 only, use cached K,V

Result: Generation 100x faster

But trades memory for speed
- Small context: KV cache tiny, barely helps
- Large context: KV cache large, huge speedup
```

---

## Advanced Level

### Gradient Accumulation in Training

```
Challenge: Large batch size needed for training
Large batch = more accurate gradients

But: 8 × 80GB GPUs can't hold massive batch

Solution: Gradient accumulation

Example: Want batch 256, have memory for batch 64

Step 1: Forward pass batch 64, compute gradients
        ∂Loss/∂W (1st part)
        
Step 2: Don't update weights, accumulate gradients
        accumulated_grad += ∂Loss/∂W

Step 3: Forward pass batch 64, compute gradients
        ∂Loss/∂W (2nd part)
        
Step 4: accumulated_grad += ∂Loss/∂W

Step 5: Update weights using accumulated gradient
        W = W - learning_rate × accumulated_grad
        
Repeat 4 times → simulates batch 256

Effect: Same quality as large batch, but feasible
Trade-off: Slower (4x forward passes instead of 1)
```

### Gradient Checkpointing

```
Challenge: Very deep models need to store activations
Memory needed for backprop: O(n_layers × activation_size)

Example:
- GPT-3 has 96 layers
- Activation per layer: 1GB
- Total: 96 GB just for activations!

Solution: Gradient checkpointing (recompute)

Standard approach:
Layer 1: compute activation, store it
Layer 2: compute activation, store it
...
Layer 96: compute activation, store it
(Need 96 activations in memory)

Backprop:
Use stored activations, compute gradients

Gradient checkpointing:
Don't store activations
Backprop only: store every 4th layer
For layers 1-3: recompute them during backprop

Result:
- Memory: 24 GB (1/4) instead of 96 GB
- Speed: Slower (recompute), but training possible

Trade-off: 20-30% slower training, 4× memory savings
Worth it for very large models!
```

### Mixed Precision Training

```
Challenge: float32 (32 bits) is high precision
But: Causes slow training and large memory

Solution: Mix float32 and float16

float32 (32 bits):
- High precision
- Slow
- Large memory

float16 (16 bits):
- Low precision (loses information)
- Fast
- Small memory (2× speed, 2× memory savings)

Mixed precision approach:
Most operations: float16
Critical operations: float32

Example:
Forward pass: float16 (fast)
Backward pass: float16 (fast)
Parameter updates: float32 (precision matters)

Loss scaling:
float16 range is smaller, gradients can underflow
Multiply loss by large number (scale)
Ensures gradients stay in representable range

Result: 2-3× training speedup, similar accuracy
```

### Distributed Training

```
Single GPU training:
- Slow for large models
- GPT-3 (175B params) = impossible on one GPU

Distributed options:

Option 1: Data parallelism
- Each GPU: replica of full model
- Different batch on each GPU
- Average gradients across GPUs

Communication overhead:
- After each step, broadcast averaged gradients
- With 1024 GPUs: lots of communication
- Network becomes bottleneck

Option 2: Pipeline parallelism
- Split model across GPUs
- GPU 1: layers 1-24
- GPU 2: layers 25-48
- ...
- GPU 4: layers 73-96

Forward pass: passes through pipeline
Backward pass: gradients flow backwards

Problem: Idle GPUs (pipeline bubbles)
Solution: Micro-batching

Option 3: Tensor parallelism
- Split each layer across GPUs
- Matrix multiplication split
- More complex but better GPU utilization

Modern approaches: Combine all three!
Result: Train GPT-3 (175B) on 3,072 GPUs feasible
```

### Inference Optimization Techniques

```
Technique 1: Batching
- Process multiple requests simultaneously
- Inference latency: ~same (process together)
- Throughput: 10x better (batch size 10)

Used by: OpenAI API, cloud providers

Technique 2: Early exit
- Some inputs need less processing
- Simple queries: exit after layer 12
- Complex queries: process all 96 layers
- Average latency: 30-40% faster

Technique 3: Distillation
- Train smaller model to mimic large model
- Small model: 7B parameters
- Speed: 10x faster than 70B
- Quality: 95% of 70B
- Trade-off: Acceptable for many use cases

Technique 4: Speculative decoding
- Draft model generates 5-10 tokens quickly
- Main model verifies them
- If correct, skip computation
- Speed: 2-4x for most sequences

Technique 5: Flash Attention
- Implementation trick (not algorithm)
- Same accuracy, 3-10x faster
- Reduced memory I/O bottleneck
- Used in: modern models by default

Technique 6: Int8 quantization + flash attention
- Combine quantization + fast implementation
- Inference: 10x faster, 1% accuracy loss
- Enables mobile deployment
```

### Training Stability

```
Issues that arise during training:

Problem 1: Exploding gradients
Gradient grows exponentially through layers
Update destroys all learning

Solution: Gradient clipping
If ||gradients|| > threshold:
  normalize them

Problem 2: Vanishing gradients
Gradient approaches zero
Learning stalls

Solution: 
- Batch normalization
- Residual connections
- Careful initialization

Problem 3: Numerical instability
Floating point precision issues
Accumulation of rounding errors

Solution:
- Mixed precision with loss scaling
- Higher precision optimizer state

Problem 4: Learning rate too high
Model diverges, loss → infinity

Solution:
- Warmup: start with low LR, gradually increase
- Learning rate scheduling: decrease over time

Modern practice:
- Use well-tested optimizers (AdamW, LAMB)
- Warmup + cosine decay schedule
- Gradient clipping
- Mixed precision training
- Result: Stable training for very large models
```

### Inference Benchmark Metrics

```
How to evaluate inference?

Metric 1: Latency
- Time from query to first response
- Critical for interactive apps
- Measured in milliseconds

Metric 2: Throughput
- Queries per second
- Critical for batch processing
- Measured in QPS

Metric 3: TTFT (Time To First Token)
- Latency specific to LLMs
- Time to generate first token
- Batch inference: high throughput, high TTFT

Metric 4: TPOT (Time Per Output Token)
- How fast does generation proceed?
- Should be ~2-5ms per token
- Batch 64: might slow to 10ms/token

Trade-off example:
Model A:
- TTFT: 50ms
- TPOT: 3ms
- Good for chatbots

Model B:
- TTFT: 500ms
- TPOT: 1ms
- Good for batch processing

Choose based on your use case!
```

### Temperature and Sampling During Inference

```
Greedy decoding:
Pick highest probability token each time

Problem: Model gets stuck in loops
"I am happy I am happy I am happy..."

Solution: Sampling with temperature

Temperature:
- Temperature 1.0: original probabilities
- Temperature 0.5: sharpen (more greedy)
- Temperature 2.0: flatten (more random)

Application:
Original probs: [0.6, 0.3, 0.1]

Temp 0.5:
[0.8, 0.18, 0.02]  (sharpen)

Temp 2.0:
[0.43, 0.38, 0.19]  (flatten)

Top-k sampling:
Only consider top k tokens
Temp 0.8, top_k 10
(ignore tokens ranked 11+)

Nucleus (top-p) sampling:
Keep tokens until probability sum = p (e.g., 0.9)
Adaptive selection based on probability mass

Modern practice:
- Use top_p (nucleus sampling)
- Temperature 0.7-1.0 for quality
- Provides diversity without craziness
```

---

## Summary Table: Training vs Inference

| Aspect | Training | Inference |
|--------|----------|-----------|
| **Time** | Months | Milliseconds |
| **Frequency** | Once | Billions of times |
| **Cost** | Millions | Dollars/day |
| **Backward pass** | Yes | No |
| **Gradients** | Needed | Discarded |
| **Dropout** | Enabled | Disabled |
| **Batch norm** | Running stats | Frozen |
| **Memory** | Huge (67GB+) | Moderate (19GB) |
| **Optimization** | Parallelism | Quantization, KV cache |
| **Goal** | Learn | Predict |

## Key Equations

**Training loss**:
```
L = -1/n Σ log(P(y_i | x_i))

Gradient: ∂L/∂W

Update: W_new = W_old - α·∂L/∂W
```

**Inference speed**:
```
Latency ≈ Model_size / GPU_memory_bandwidth

Throughput ≈ GPU_FLOPS / Operations_per_token
```

## Critical Insights

1. **Training is one-time investment**: GPT-3 trained once, used by millions
2. **Inference efficiency matters most**: Small changes save billions
3. **Optimization is different**: Training focus: convergence. Inference focus: speed
4. **KV caching changes the game**: Makes long generation practical
5. **Quantization is standard for inference**: 4x speedup, minimal loss
6. **Distributed training enables scale**: 1000+ GPUs for large models
