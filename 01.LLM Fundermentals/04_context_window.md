# Context Window & Token Limits

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)

---

## Beginner Level

### What is a Context Window?

**Simple definition**: The maximum amount of text a model can process at once.

```
Model with 2K context window:
- Can read up to 2,000 tokens of input
- Processes entire 2K at once
- Anything longer gets ignored/cut off

Analogy:
- Context window = size of your field of vision
- 2K tokens ≈ 1,500 words
- Can see about 5-6 paragraphs at once
```

### Why Context Matters

**Example scenario**:

```
Question: "What was the main topic of this document?"

Long document: 50,000 tokens (150+ pages)
Model with 2K window:

Step 1: Take first 2,000 tokens
        → Read introduction, part of chapter 1
        → Maybe understand some topics

Step 2: Model doesn't see rest of document
        → Can't find main topic in chapter 5
        → Answer based only on first part (wrong!)

Model with 200K window:
        → See entire document
        → Understand all topics
        → Answer correctly
```

### Token Count vs Word Count

```
Rough conversion:
1 token ≈ 0.75 words  (English)
1 word ≈ 1.3 tokens

Context window sizes:

GPT-2:          1,024 tokens  ≈ 765 words  ≈ 3-4 paragraphs
BERT:           512 tokens    ≈ 384 words  ≈ 1-2 paragraphs
GPT-3.5:        4,096 tokens  ≈ 3,072 words ≈ 12 pages
GPT-4:          8,192 tokens  ≈ 6,144 words ≈ 24 pages
GPT-4 Turbo:    128,000 tokens ≈ 96,000 words ≈ 400+ pages
Claude 3 Opus:  200,000 tokens ≈ 150,000 words ≈ 600+ pages
Gemini 1.5 Pro: 1,000,000 tokens ≈ 750,000 words ≈ 3000+ pages
```

### The Computational Cost Problem

**Key insight**: Larger context = exponentially more computation

```
Attention mechanism: O(n²)
where n = number of tokens

Small model, 2K context:
- Attention matrix: 2,000 × 2,000 = 4 million operations
- Fast (milliseconds)

Large model, 128K context:
- Attention matrix: 128,000 × 128,000 = 16.4 BILLION operations
- 4,100x more computation!
- Slower (seconds)

Enormous model, 1M context:
- Attention matrix: 1,000,000 × 1,000,000 = 1 TRILLION operations
- This is why they're experimental
```

### Input vs Output Context

```
Important distinction:

Input context: What the model can READ
- GPT-4: 8,192 tokens input

Output (generation): What the model can WRITE
- GPT-4: Can generate ~4,096 tokens as output
- Total you can see: 8,192 in + 4,096 out = max 12,288

In practical terms:
- You ask a question (some tokens)
- Model reads your input + prior context
- Model generates response
- Input + generation together = context usage
```

### Common Token Limit Mistakes

```
Mistake 1: Mixing input and output limits
User: "My limit is 4K tokens, so I can paste 4K words"
Reality: Input + output must fit in 4K total

Mistake 2: Not counting prior conversation
User: "I have 128K context, this 50K document uses only 39% of it!"
Reality: Model needs space for:
- Your question (~500 tokens)
- Prior conversation history (~20K tokens)
- Room for response (~5K tokens)
- Document: 50K tokens
- Total: 75.5K (59% of 128K!)

Mistake 3: Comparing tokens across systems
User: "ChatGPT says 200 tokens, Claude says 240 tokens for same text"
Reality: Different tokenizers!
- Each model has own tokenization
- Can't compare token counts directly
```

---

## Intermediate Level

### Why Attention Causes O(n²) Complexity

```
Brief review of attention:

For each token i:
- Compare to ALL tokens j (including itself)
- Create attention weights (one per token)
- Compute weighted sum of values

Complexity:
- n tokens in sequence
- Each token looks at n other tokens
- n × n = n² operations

Example with 128K tokens:
- Token 1: looks at 128K others
- Token 2: looks at 128K others
- ...
- Token 128,000: looks at 128K others
- Total: 128K × 128K = 16.4 billion lookups
- Memory to store attention matrix: 128K² × 4 bytes ≈ 65 GB!
```

### Implementing Context Windows

```
In transformer inference:

1. Tokenize input: 
   text → token_ids (length n)

2. Create attention masks:
   - Full attention: can attend to any token
   - Causal attention: can only attend to past tokens
   - Sliding window: attend to last k tokens
   
3. Embed tokens:
   token_ids → embeddings (n × d_model)

4. Pass through transformer layers:
   Each layer processes entire sequence
   - Attention: n² complexity
   - FFN: n complexity
   
5. Take final token's output:
   Generate next token

6. For generation (if needed):
   - Append next token to sequence
   - Reprocess ENTIRE sequence (inefficient!)
   - Use KV cache: save attention keys/values
```

### KV Cache Optimization

```
Problem with naive generation:

Generate token 1: Process tokens [1]
Generate token 2: Process tokens [1, 2] ← redundant!
Generate token 3: Process tokens [1, 2, 3] ← very redundant!
Generate token 100: Process tokens [1-100] ← wasteful!

Each generation pass wastes computation on already-processed tokens.

Solution: KV Cache
Cache the Keys and Values from all previous tokens

1. First token: compute Q, K, V
   - K, V cached
   - Attention: Q matches all K in cache + new K
   
2. Second token: compute Q for new token only
   - Use cached K, V from first token
   - Plus new K, V
   - Recompute attention just for new token
   
3. Continue: only process NEW token each step

Result:
- Generation goes from O(n²) per token to O(n)
- 100x speedup typical for long generations
- Trade-off: Memory for KV cache grows with context length
  
KV cache size:
For each layer, each head:
- K cache: sequence_length × key_dim
- V cache: sequence_length × value_dim
- Model with 80 layers × 8 heads × 32K tokens:
  - ~650 MB per attention dimension
  - Total: Several GB for long sequences
```

### Effective Context Length vs Reported Length

```
Important distinction:

Reported context: 128,000 tokens
Effective context: How well does the model use it all?

Discovery: Models don't actually use full context well!

"Lost in the Middle" phenomenon:
Question: "What's on page 20?"
Document: Pages 1-40 (32K tokens total)

Model attention pattern:
Strong attention: pages 1-5 (beginning)
Strong attention: pages 35-40 (end)
Weak attention: pages 15-25 (middle) ← LOST!

Why?
- Training on limited context (4K)
- Extended context via fine-tuning or rope extrapolation
- Model trained to attend to start and end
- Doesn't learn to search middle well

Solutions:
1. Place important info at start/end
2. Structured retrieval (tell model where to look)
3. Multiple passes (ask about page 20, then ask about finding)
4. Fine-tune on tasks requiring middle attention
```

### Context Window Evolution

```
Historical progression:

2017: Transformer paper
- Theoretical context: unlimited
- Practical: 512-1024 tokens

2018: BERT
- Context: 512 tokens
- Limitation: memory, compute

2019: GPT-2
- Context: 1,024 tokens
- Better hardware helps

2020: GPT-3
- Context: 2,048 tokens (small), 4,096 (large)
- Scaling laws: bigger = better
- But still limited by hardware

2021: T5-based models
- Context: 4,096-16,384 tokens
- Sparse attention helps

2023: LLaMA
- Context: 2,048 tokens initially
- Extended: 32,000 tokens (rope interpolation)

2023: GPT-4 Turbo
- Context: 128,000 tokens!
- Advanced caching, efficient attention

2024: Gemini 1.5 Pro, Claude 3
- Context: 1,000,000+ tokens
- Using efficient attention variants
```

### Long Context Techniques

```
How can we extend context beyond hardware limits?

1. Rope (Rotary Position Embeddings)
   - Different from sine/cosine positional encoding
   - Can extrapolate to longer positions
   - Used by LLaMA, Qwen, etc.

2. ALiBi (Attention with Linear Biases)
   - Add position-dependent bias to attention
   - Doesn't need positional embeddings
   - Extrapolates naturally
   - Simpler than rope

3. Sparse attention
   - Not all tokens attend to all tokens
   - Attend to nearby + random subset
   - O(n) instead of O(n²)
   - Trade-off: some information loss

4. Efficient attention (Flash Attention, Mem-efficient)
   - Same O(n²) math
   - But 10x faster via implementation tricks
   - Enables longer contexts on same hardware

5. Hierarchical attention
   - Compress long sequences
   - Attend within blocks, between blocks
   - More efficient routing

6. Multi-pass processing
   - Split long document into chunks
   - Summarize each chunk
   - Attend to summaries
   - Good for retrieval-augmented scenarios
```

---

## Advanced Level

### Memory Requirements for Context

```
Formula for memory usage:

Total memory = parameters + activations + KV cache

Parameters:
- Model size (fixed)
- 70B parameter LLaMA: ~140 GB (float32)

Activations (forward pass):
- Roughly: batch_size × sequence_length × hidden_dim
- For batch_size=1, seq=128K, hidden=4096:
  ≈ 500 MB

KV Cache (generation):
- 2 × n_layers × n_heads × sequence_length × head_dim × dtype_size
- 80 layers × 8 heads × 128K tokens × 64 dims × 2 bytes:
  ≈ 10 GB for float32, 5 GB for float16

Total for 70B model generating:
140 GB (weights) + 1 GB (activations) + 5 GB (cache) ≈ 146 GB
Requires: A100 GPU (80GB) or multiple GPUs
```

### Attention Complexity Deep Dive

```
Standard attention: O(n²d) where d = hidden dimension

Breakdown:
- Computing QK^T: O(n² d)
  n queries, each compared to n keys, each d-dimensional
  
- Softmax: O(n²)
  Normalize n² scores
  
- Multiply by V: O(n²d)
  Each of n² attention weights multiplied by d values
  
Total: O(n²d) per layer
With L layers: O(L·n²d)

For reference:
- Typical GPT: L=96, n=2k, d=12k
- Computation: 96 × (2k)² × 12k ≈ 4.6 trillion ops
- At 100 TFLOP GPU: 46 milliseconds
- Plus memory bottleneck (actual: slower)
```

### Alternative Attention Patterns

```
Efficient variants:

1. Linear Attention (Transformers are RNNs)
   - Uses kernel functions instead of softmax
   - ϕ(q)·ϕ(k)^T instead of exp(q·k^T)
   - O(nd²) instead of O(n²d)
   - Trade-off: slightly lower quality

2. Strided Attention
   ```
   Token i attends to:
   - Tokens [i-w, i+w] (local window)
   - Every s-th token (strided)
   - Reduces n² to O(n·w + n²/s)
   
   Example: w=64, s=8
   - Local: 128 tokens
   - Strided: n/8 tokens
   - Total: 128 + n/8 tokens per position
   - vs full: n tokens
   ```

3. Hierarchical Attention
   ```
   Layer 1: Attend to all tokens in block (8×8 grid)
   Layer 2: Attend between blocks, full resolution on position
   Layer 3: Global attention
   
   Efficiency: O(n) or O(n log n) total
   ```

4. Kernel Methods
   ```
   Instead: Attention(Q,K,V) = exp(Q·K^T)V
   
   Use: Attention(Q,K,V) = ϕ(Q)·(ϕ(K)^T·V)
   
   where ϕ is learned kernel function
   Computation: O(nd²) instead of O(n²d)
   ```
```

### Position Interpolation Techniques

```
The problem: Model trained on 2K context, need 32K

Naive approach: Increase RoPE frequency range
- Breaks: Extrapolation fails catastrophically
- 32K position encodes beyond training distribution

Solution 1: Linear Interpolation
- Divide position by scale factor
- Position 32,000 treated as position 2,000
- Works empirically but loses information

Solution 2: Dynamic NTK-aware Interpolation
- Change base frequency dynamically
- Smooth transition for new positions
- Better than naive

Solution 3: ALiBi (no position embeddings!)
- Instead: add position-dependent bias to attention
- Naturally generalizes to new positions
- Some models use from start

Solution 4: Retaining (trainable positions)
- Initialize longer position embeddings
- Fine-tune on long sequences
- High-quality but expensive

Result after extension:
- 2K → 8K: Works fine, ~90% quality retained
- 8K → 32K: Works, 80% quality
- 32K → 128K: Works, 70% quality
- Each extension: Diminishing returns
```

### Streaming/Online Inference

```
Scenario: Very long stream (months of data)

Challenge: Can't fit all in context

Solution 1: Sliding window
Keep only last 32K tokens in memory
Continuously append new, forget old
Simulates attention over last 32K

Problem: Forgets old context
Solution: Periodic summarization
- Every 32K tokens: summarize to 2K
- Keep summary in memory
- Continue with new data

Solution 2: Retrieval augmentation
- Store embeddings of all past data
- Embed current question
- Retrieve relevant history
- Attend to retrieved + recent

Solution 3: Recurrent/state-based
- Some models maintain state
- Transform state with new tokens
- Doesn't need O(n²) attention
- Works like RNN but with modern architecture
```

### Calibration Under Context Pressure

```
Phenomenon: Model behavior changes with context length

Observation 1: Shorter context = higher confidence
- 500 token context: "90% sure it's Boston"
- 128K context: "40% sure it's Boston"
- Same answer, but calibration changes

Observation 2: Lost in middle problem
- Models trained on 4K, extended to 128K
- Don't properly attend to middle
- Overweight start and end

Mitigation:
1. Train on variable context lengths
2. Use positional interpolation early
3. Structured attention to prevent middle loss
4. Contrastive training to enforce middle attention

Current frontier: Building models that properly scale
```

### Optimal Context Length

```
Trade-off analysis:

Task: Summarize a 20-page document (20K tokens)

Option 1: 4K context
- Model sees only 1 page
- Summary biased toward beginning
- Cheap inference: 1 second
- But: Poor summary

Option 2: 32K context
- Model sees all pages
- Good summary
- Expensive inference: 30 seconds
- KV cache: several GB

Option 3: 128K context
- Model sees all pages + margin
- Great summary but not better than 32K
- Expensive inference: 200 seconds
- KV cache: 10+ GB
- Overkill!

Decision: Context should match task requirements
- Chat: 4K often sufficient
- Document Q&A: 32K-64K good
- Code understanding: 16K-32K
- Very long documents: 64K-128K

More is not always better!
```

---

## Summary & Practical Guidelines

**Context sizes for different use cases**:

| Task | Recommended | Reason |
|------|-------------|--------|
| Chat | 4K-8K | Conversation fit |
| Document Q&A | 16K-64K | Entire document access |
| Code review | 8K-16K | Function + context |
| Book summary | 32K-128K | Full context needed |
| Multi-doc research | 64K-256K | Multiple sources |

**Key calculations**:

```
Tokens needed ≈ document_words × 1.3

Inference time ≈ O(n²)  (roughly quadratic)
- 4K tokens: baseline
- 32K tokens: ~64x slower
- 128K tokens: ~1024x slower

Memory ≈ params + (batch×seq×hidden) + KV_cache
Cache size ≈ 2 × layers × heads × seq × head_dim
```

**Critical insights**:
1. Larger context ≠ better answers
2. O(n²) complexity is the limiting factor
3. KV cache is expensive for generation
4. Position extrapolation is imperfect
5. "Lost in middle" is real problem
6. Plan context based on task, not available hardware
