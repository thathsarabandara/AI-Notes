# Transformer Architecture: From Self-Attention to GPT

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)

---

## Beginner Level

### What is a Transformer?

A **Transformer** is a neural network architecture that processes sequences of data (like words in a sentence) using a mechanism called **attention**. Instead of reading words one-by-one in order (like traditional RNNs), Transformers can look at all words simultaneously and understand their relationships.

**Core Intuition**: Imagine reading a sentence. You don't just process words linearly—you understand which words are important and how they relate to each other. That's what attention does.

### The Problem with Before (RNNs/LSTMs)

```
Traditional RNN:
Input: "The cat sat on the mat"
       ↓
Process word 1 → Process word 2 → Process word 3 → ... (sequential, slow)

Problem: 
- Slow (sequential processing)
- Hard to learn long-range dependencies (context gets forgotten)
```

### The Attention Mechanism (Simple Explanation)

**What is Attention?**

Attention answers: "Given a query word, which other words in the sentence are most relevant?"

**Example**:
```
Sentence: "The cat sat on the mat"

When processing "cat":
- Query: "What should I pay attention to?"
- Keys available: [The, cat, sat, on, the, mat]
- Values: [embeddings of these words]

Attention computes: How much should I look at "The"? How much at "sat"? etc.
```

### Self-Attention (The Magic of Transformers)

**Self-attention** = Each word attends to all other words in the SAME sequence.

```
Step 1: Convert words to vectors (embeddings)
"The" → [0.2, 0.5, -0.1, ...]
"cat" → [0.3, -0.2, 0.4, ...]

Step 2: For each word, compute three things:
- Query (Q): "What am I looking for?"
- Key (K): "What information do I have?"
- Value (V): "What should I pass along?"

Step 3: Match queries to keys
- "cat"'s query is compared to all keys
- Similar keys get higher scores
- These scores tell us where to look

Step 4: Use scores to create a weighted mix of values
- High scores → take more of that value
- Low scores → take less of that value
```

### Attention Formula (Simplified)

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k)·V
                      └─attention scores─┘

- Q·K^T: Match query to keys (dot product)
- √d_k: Scale to prevent extreme values
- softmax: Convert to probabilities (sum to 1)
- ·V: Weighted combination of values
```

**In Plain English**: 
1. Compare each query with all keys → get similarity scores
2. Normalize scores so they're between 0-1 and sum to 1
3. Use these weights to create a weighted average of the values

### Multi-Head Attention

**Why multiple heads?**

One attention head looks at ONE type of relationship (e.g., "subjects" or "modifiers").
Multiple heads look at DIFFERENT types simultaneously.

```
Input: "The cat sat on the mat"

Head 1: Focuses on noun-verb relationships
Head 2: Focuses on spatial relationships (on, under, etc.)
Head 3: Focuses on articles and nouns
...

Then combine all head outputs.
```

### The Transformer Block

A single Transformer layer does:

```
1. Multi-Head Self-Attention
   - Every word attends to every other word
   - Multiple perspectives (heads)
   
2. Feed-Forward Network
   - Simple neural network applied to each word
   - Learns non-linear transformations
   
3. Residual Connections & Layer Normalization
   - Skip connections (add input to output)
   - Normalize to keep training stable
```

### Stacking Blocks

GPT stacks many Transformer blocks:
```
Input
  ↓
[Transformer Block 1] → adds understanding of direct relationships
  ↓
[Transformer Block 2] → builds on Block 1, adds more abstract patterns
  ↓
[Transformer Block 3] → even higher-level understanding
  ↓
... (many more blocks)
  ↓
Output
```

**Key Insight**: Each layer learns more abstract patterns, building on previous layers.

---

## Intermediate Level

### Positional Encoding

**Problem**: Attention doesn't know word order! 
```
"The cat ate fish" vs "Fish ate the cat"
Attention sees the same words, doesn't know which is which.
```

**Solution**: Add position information to embeddings.

```
For position 0 (first word):
add_to_embedding = [sin(0/10000^0), cos(0/10000^0), sin(0/10000^2), cos(0/10000^2), ...]

For position 1 (second word):
add_to_embedding = [sin(1/10000^0), cos(1/10000^0), sin(1/10000^2), cos(1/10000^2), ...]

For position 2, 3, 4, ...
(different patterns for each position)
```

**Why sine/cosine?** 
- They create periodic patterns that encode position information
- The model can learn relative positions (distance between words)

### Query, Key, Value Projections

```
Raw embedding: [0.2, 0.5, -0.1, 0.3, ...]

Project to Query:   Q = embedding × W_q
Project to Key:     K = embedding × W_k
Project to Value:   V = embedding × W_v

(Each uses different weight matrices)

Why?
- Different representations for different purposes
- Query: "What am I looking for?"
- Key: "What am I advertising?"
- Value: "What am I offering?"
```

### Attention Head Mechanics

```
For each head:

1. Split embedding into smaller parts
   - If embedding_dim=512 and 8 heads
   - Each head gets 512/8=64 dimensions

2. Compute Q, K, V for this subspace

3. Apply attention (scaled dot-product):
   scores = (Q × K^T) / √(64)
   weights = softmax(scores)
   output = weights × V

4. Each head produces 64-dimensional output

5. Concatenate all heads:
   output = [head1_64dims, head2_64dims, ..., head8_64dims]
   = 512-dimensional output
```

### Why Dot Product for Similarity?

```
Query: [1, 0, 0]
Key1:  [1, 0, 0]  → dot product = 1 (very similar)
Key2:  [0, 1, 0]  → dot product = 0 (orthogonal)
Key3:  [2, 0, 0]  → dot product = 2 (more similar)

High dot product = high similarity = high attention weight
```

### Scaling by √d_k

```
Without scaling:
- Embeddings in 512 dimensions
- Dot products can be huge (100s or 1000s)
- Softmax of huge numbers → near 0 or 1
- Gradients become tiny (hard to train)

With scaling by √64 = 8:
- Dot products divided by 8
- Stays in reasonable range (-3 to 3 typically)
- Softmax outputs more spread out
- Gradients flow better
```

### Residual Connections

```
x_new = Attention(x) + x
            ↑
       bypass connection

Benefits:
- Gradients flow directly through skip connections
- Deeper networks train faster
- Prevents information loss
```

### Layer Normalization

```
After each sub-layer:
normalized_x = (x - mean(x)) / √(variance(x) + ε)

Why?
- Keeps values in reasonable range across layers
- Stabilizes training
- Helps with very deep models
```

---

## Advanced Level

### Scaled Dot-Product Attention Analysis

**Full derivation**:

```
Given:
- Query matrix Q ∈ ℝ^(n×d_k)
- Key matrix K ∈ ℝ^(m×d_k)  
- Value matrix V ∈ ℝ^(m×d_v)

Attention(Q,K,V) = softmax(QK^T/√d_k)V

Step 1: QK^T produces n×m matrix of similarities
Step 2: Divide by √d_k (prevents saturation)
Step 3: Softmax(·) along each row (for each query)
Step 4: Multiply by V to get weighted values
```

**Why d_k matters**:
- d_k too small: Loss of information capacity
- d_k too large: Attention weights concentrate (high variance)
- √d_k scaling compensates for d_k-dependent variance

### Multi-Head Attention Formally

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W^O

where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

and W_i^Q ∈ ℝ^(d_model × d_k)
    W_i^K ∈ ℝ^(d_model × d_k)
    W_i^V ∈ ℝ^(d_model × d_v)
    W^O ∈ ℝ^(h·d_v × d_model)

Benefits:
1. Multiple representation subspaces
2. Model different types of relationships
3. Parallel computation (all heads simultaneously)
```

### Feed-Forward Network (Position-wise)

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2

Or with GELU activation (used in modern transformers):
FFN(x) = x·W_1·GELU + W_2

Why two layers?
- First layer projects UP (usually 4× dimensions)
  - Expands to capture more complex patterns
  - W_1 ∈ ℝ^(d_model × d_ff), where d_ff ≈ 4·d_model
  
- Second layer projects DOWN (back to d_model)
  - Compresses learned features
  - W_2 ∈ ℝ^(d_ff × d_model)

This "bottleneck" forces the model to learn efficient representations.
```

### Attention Head Interpretability

```
Observation: Some heads specialize

Head 1: "Copying head" - copies input to output (identity)
Head 2: "Previous token head" - attends mainly to position i-1
Head 3: "Rare token head" - attends to rare tokens everywhere
Head 4: "Delimiter head" - strongly attends to punctuation

Modern theory:
- Not all heads contribute equally
- Some heads can be pruned without performance loss
- Redundancy is part of training robustness
```

### Attention as Kernel Computation

**Alternative view**: Attention is a kernel operation

```
Attention(Q,K,V) = D^(-1)(KK^T + I)V

where D is a diagonal normalization matrix

Or in kernel form:
output_i = Σ_j ϕ(q_i)·ϕ(k_j)^T · v_j / Σ_j ϕ(q_i)·ϕ(k_j)^T

This connects to kernel methods and provides optimization opportunities.
```

### Efficient Attention Variants

**Problem with standard attention**: O(n²) complexity (quadratic in sequence length)

**Solutions**:

1. **Linear Attention**: Approximate softmax with kernel features
   ```
   ϕ(x) ≈ exp(x) using Nystromformer or Performer techniques
   Complexity: O(n)
   ```

2. **Sparse Attention**: Only attend to nearby tokens
   ```
   Local attention window: each token attends to ±w tokens
   Strided attention: skip patterns
   Complexity: O(n·w)
   ```

3. **Low-rank Approximation**:
   ```
   QK^T ≈ UV^T (low rank)
   Reduces computation and storage
   ```

### Gradient Flow in Attention

**Key property for training**:

```
∂Loss/∂Q = ∂Loss/∂Attention · ∂Attention/∂Q

The gradient path through softmax:
- High attention weights: gradient passes through well
- Low attention weights: gradient diminished

Risk: Attention can collapse to one position
- All weight goes to one token
- Other positions get near-zero gradients
- Mitigation: temperature scaling, proper initialization
```

### Transformer Variants

**Decoder-only (GPT style)**:
- Standard self-attention
- Can only look at previous tokens (causal mask)

**Encoder-only (BERT style)**:
- Bidirectional self-attention
- Can look at all tokens

**Encoder-Decoder (T5 style)**:
- Encoder: bidirectional attention
- Decoder: causal attention
- Cross-attention: decoder attends to encoder outputs

**Flash Attention** (modern optimization):
- Fuses attention computation into single kernel
- Reduces memory I/O by 10x
- Speedup: 2-5x faster, same results

---

## Summary: The Complete Picture

```
Input Text
    ↓
[Tokenize into IDs]
    ↓
[Embedding Layer: convert IDs to vectors]
    ↓
[Add Positional Encoding: inject position info]
    ↓
[Transformer Block 1]:
  - Multi-Head Attention (all words look at all words)
  - Feed-Forward Network (element-wise transformation)
  - Residual connections & Layer Normalization
    ↓
[Transformer Block 2, 3, ... N]
    ↓
[Output Projection: map to vocab size]
    ↓
Probability distribution over next token
```

**Memory Requirements**: 
- Each attention operation stores n×n matrix (scores, attention weights)
- n² memory for sequence of length n
- Why long sequences are expensive

**Computational Complexity**: 
- Forward pass: O(n² · d) for n tokens, d dimensions
- Why GPT-4 with 128K context costs more
