# Embeddings & Semantic Meaning in Vectors

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)

---

## Beginner Level

### What is an Embedding?

An **embedding** is a vector (list of numbers) that represents the semantic meaning of a word, token, or concept.

```
Word: "king"
Embedding: [-0.2, 0.5, 0.1, -0.3, 0.8, ..., 0.2]
           └────────────────────────────────────┘
           (typically 768 or 4096 dimensions)

Each number captures some aspect of meaning:
- Position 0: [-0.2] → might capture "royalty-ness"
- Position 1: [0.5]  → might capture "gender (male)"
- Position 2: [0.1]  → might capture "power"
...
```

### Why Use Embeddings?

**Raw Problem**:
```
One-hot encoding (traditional NLP):
Word "king" = [0, 0, 1, 0, 0, 0, 0, 0, ..., 0]
              └ one 1, rest zeros (vocab_size long)

Problems:
1. Huge size (50k dimensions for 50k vocab!)
2. No semantic relationship captured
   - "king" and "queen" are completely different vectors
   - "king" and "apple" equally different

Word2Vec embeddings:
Word "king" = [-0.2, 0.5, 0.1, ..., 0.2]
Word "queen" = [-0.1, 0.6, 0.15, ..., 0.25]
(Similar! They're related)

Benefits:
1. Smaller (768 vs 50,000 dimensions)
2. Semantic similarity captured as vector closeness
```

### Vector Similarity

**Key Insight**: Similar words have similar embeddings.

```
Words with similar meanings:
- "king" and "queen"
- "cat" and "dog" 
- "run" and "sprint"

When embedded:
- Their vectors are CLOSE to each other (geometrically)
- Distance (dissimilarity) is SMALL

Words with different meanings:
- "king" and "pizza"
- "happy" and "rock"

When embedded:
- Their vectors are FAR from each other
- Distance is LARGE
```

### Distance Metrics: Cosine Similarity

**Most common**: Cosine similarity (not Euclidean distance)

```
Cosine Similarity = (A · B) / (|A| |B|)
                  = dot product / (magnitude × magnitude)

Range: -1 to 1
- 1 = identical direction (very similar)
- 0 = perpendicular (unrelated)
- -1 = opposite direction (opposite meaning)

Example:
A = "king"    = [0.2, 0.4, 0.1]
B = "queen"   = [0.25, 0.38, 0.12]
Cosine(A,B) ≈ 0.98 (very similar!)

A = "king"    = [0.2, 0.4, 0.1]
C = "pizza"   = [-0.1, 0.02, 0.8]
Cosine(A,C) ≈ 0.22 (unrelated)
```

**Why cosine, not Euclidean?**
- Cosine only cares about direction, not magnitude
- Embedding magnitude varies, direction is what matters
- "king" scaled 2× still means the same word

### Semantic Relationships in Vector Space

**Magic property**: Vector arithmetic captures relationships!

```
king - man + woman ≈ queen
(embedding subtraction/addition works!)

cat - cats + dogs ≈ dog
(singular plural relationship)

Paris - France + Germany ≈ Berlin
(capital-city relationship)

good - bad + evil ≈ corruption
(emotion/value relationships)
```

**Why this works**:
- Direction encodes relationship (male→female)
- Embeddings learn abstract patterns
- The same directional change appears across many domains

### Embedding Dimensions

```
Common embedding sizes:
- Small models: 256-512 dims
  - Lightweight, fast
  - Enough for simple semantic tasks
  
- Medium models: 768 dims (BERT)
  - Standard in 2018-2020
  - Good balance
  
- Large models: 1024-1536 dims
  - More capacity to capture nuance
  
- Very large: 3072-4096+ dims (GPT-3, GPT-4, LLaMA)
  - Massive capacity
  - Slower inference
```

**Trade-off**:
- Larger dimensions: More semantic information
- Smaller dimensions: Faster computation, less memory

---

## Intermediate Level

### How Are Embeddings Trained?

**Method 1: Prediction-based (Skip-gram, CBOW)**

```
Idea: Predict context from word or vice versa

Skip-gram example:
Given: "The quick brown fox jumps"
       
Input word: "brown"
Predict context: ["The", "quick", "fox", "jumps"]

Training process:
1. Initialize random embedding for "brown"
2. Pass through neural network
3. Predict context word probabilities
4. Compare to actual context
5. Update embedding to minimize error

After training on millions of examples:
- Related words learn similar embeddings
- Unrelated words learn different embeddings
```

**Method 2: Contextual embeddings (BERT, GPT)**

```
Different approach: Use transformer trained on MLM

MLM (Masked Language Model):
Sentence: "The brown fox [MASK] over the fence"

Training:
1. Hide a word (replace with [MASK])
2. Encode sentence with transformer
3. Predict hidden word
4. Gradients flow back through embeddings

After training on billions of words:
- Embeddings capture context-aware meaning
- Same word has slightly different embedding based on context
```

**Method 3: Contrastive Learning**

```
Basic idea: Pull similar items together, push dissimilar items apart

Similarity-based training:
1. Take a text passage (e.g., article about cats)
2. Create positive pair: passage + relevant passage
3. Create negative pair: passage + unrelated passage
4. Train embeddings so:
   - Positive pairs are close
   - Negative pairs are far

Loss function (InfoNCE):
L = -log(exp(sim(a, p)) / Σ exp(sim(a, n)))

Used by: SimCLR, MoCo, Sentence-BERT, OpenAI embeddings API
```

### Contextual vs Static Embeddings

**Static embeddings (Word2Vec, GloVe)**:
```
Embedding of "bank":
In "I went to the bank" → [0.2, 0.5, -0.1, ...]
In "I sat on the bank" → [0.2, 0.5, -0.1, ...]  (SAME!)

Problem: Same embedding regardless of context
```

**Contextual embeddings (BERT, ELMo, GPT)**:
```
Embedding of "bank":
In "I went to the bank" → [0.2, 0.5, -0.1, ...] (financial)
In "I sat on the bank" → [0.1, 0.3, 0.4, ...]  (geography)

Advantage: Embeddings change based on context
Problem: Can't precompute; must re-embed each time
```

### Embedding Matrix

```
In transformer models:

Vocabulary: 50,257 tokens
Embedding dimension: 768

Embedding matrix E:
E ∈ ℝ^(50257 × 768)

Each row is one token's embedding:
E[0] = [0.2, 0.5, -0.1, ..., 0.3]  (token 0: <|endoftext|>)
E[1] = [0.1, -0.2, 0.4, ..., -0.1] (token 1: whitespace?)
E[2] = [0.3, 0.1, 0.2, ..., 0.5]   (token 2: "a")
...

Total parameters: 50,257 × 768 ≈ 38.6 million
This is part of the model's total parameters

Inference:
Input token IDs: [42, 1024, 3]
Embeddings: [E[42], E[1024], E[3]]
Pass to transformer...
```

### Positional Embeddings

```
We learned about positional encoding (sine/cosine waves)
But embeddings also have position information:

Option 1: Additive (traditional)
Position embedding: [0.5, -0.2, 0.1, ...]
Word embedding:     [0.2, 0.4, -0.1, ...]
Combined:          [0.7, 0.2, 0.0, ...]
(Add them together)

Option 2: Rotary embeddings (RoPE)
Use rotation matrices to inject position
More efficient, better extrapolation

Option 3: ALiBi (Attention with Linear Biases)
Add position-dependent bias to attention scores
Simpler, doesn't expand embeddings

Modern practice: Most models use additive + transformers
```

### Embedding Quality Metrics

```
How do we evaluate if embeddings are good?

1. Semantic similarity correlation
   - Compute cosine similarity between words
   - Compare to human judgment
   - Pearson correlation score
   - Good: 0.8+, Poor: <0.5

2. Analogy tasks
   - king - man + woman ≈ queen?
   - Measure if nearest neighbor is correct
   - Percentage of correct analogies

3. Downstream task performance
   - Use embeddings for classification
   - Better embeddings → better accuracy
   - Most reliable metric

4. Cluster quality
   - Should words of same type cluster
   - "dog", "cat", "horse" close together
   - "red", "blue", "yellow" far from animals
```

---

## Advanced Level

### Theoretical Understanding: Why Embeddings Work

**Information geometry perspective**:

```
High-dimensional space insight:
- 768 dimensions = huge space
- Surprisingly, most relationships can be encoded
- Theory (Johnson-Lindenstrauss lemma):
  "High-dimensional similarity preserved in lower dimensions"
  
Manifold hypothesis:
- Natural data lies on low-dimensional manifold
- Embeddings navigate this manifold
- Relationships are geodesics (shortest paths)
```

### Embedding Initialization and Scaling

```
Random initialization for training:

Standard approach:
E ~ N(0, σ²)  where σ = 1/√d_model

Why this scale?
- Layer outputs should have roughly unit variance
- Gradient flow depends on scale
- Too large: exploding gradients
- Too small: vanishing gradients

Xavier/Glorot initialization:
σ = √(2 / (d_in + d_out))

For embedding layer:
- d_in = d_out = d_model (embedding dimension)
- σ = √(2 / (2 * d_model)) = √(1/d_model)
```

### Embedding Space Geometry

**Discovered patterns**:

```
From Word2Vec training:
- Countries cluster together
- Gender relationships form consistent directions
- Verb tenses form linear progression

From contextual embeddings:
- Synonyms cluster in same region
- But clusters are soft (fuzzy), not hard
- Polysemic words (multiple meanings) spread out

Brain's similarity to embeddings:
- Neural activity patterns in language areas
- Similarity structure matches word embeddings
- Suggests embeddings capture natural cognition
```

### Anisotropy Problem

```
Issue discovered in pretrained embeddings:

Most embeddings cluster on narrow cone:
```
       high-dimensional space
              ↑
              |
          ××××××  (all embeddings cluster here!)
        ××        ××
       ×              ×
      ×                ×
     ×__________________×  (rest of space empty)
     
Normal embedding space (rare):

        •
      •   •
    •       •
  •           •
 _______________

Problem: 
- All cosine similarities compressed to small range
- 0.95 to 0.99 mostly (hard to distinguish)
- Breaks semantic similarity measurement

Solution (normalization):
1. L2 normalize embeddings before use
   e' = e / ||e||
   
2. Use temperature scaling:
   sim = exp(cos(a,b) / τ)  where τ > 1
   
3. Whiten embeddings:
   e' = (e - mean) / std
```

### Distributed Representations

**Key insight**: Embeddings are distributed

```
Localist representation (bad):
- One neuron = "dog"
- Damage that neuron → can't represent dog

Distributed representation (good):
- "dog" encoded across many dimensions
- Each dimension captures one feature
- Robustness: losing a few dimensions still works

Interpretability challenge:
- Can't easily say "dimension 42 is color"
- Different models use different dimensions
- Individual dimensions often not interpretable
```

### Compositionality in Embeddings

```
Question: How do phrase embeddings relate to word embeddings?

Simple approach: Average embedding of words
phrase_embedding = mean([word1_emb, word2_emb, ...])

Problem: "good dog" vs "good taste"
- Different meanings of "good"
- But averaging treats them the same

Better: Learned composition
phrase_embedding = f(word1_emb, word2_emb, ...)
where f is learned (neural network)

Complex: Attention-based composition
word_embeddings → attention → weighted sum
(what transformers do!)

Compositionality limits:
- "old dog" + "clever cat" → "clever old dog"?
- Long phrase composition becomes unstable
- Why context windows matter
```

### Embedding Probing

```
Research technique: What information do embeddings contain?

Method:
1. Take pretrained embeddings
2. Train simple classifier on embeddings
3. See what classifier can predict

Example:
- Input: BERT embeddings of tokens
- Task: Predict part-of-speech (noun, verb, adj...)
- Result: 95% accuracy

Interpretation: BERT embeddings contain POS information

Other probing tasks:
- Syntax: sentence structure
- Semantics: word relationships
- Morphology: plural, tense, gender
- Factual knowledge: "Paris is capital of France?"

Finding: Embeddings surprisingly encode lots of information
Even if model didn't explicitly train for it!
```

### Efficient Embedding Lookup

```
Naive approach (works for small models):
embedding = E[token_id]  # Direct matrix lookup
O(1) time, O(vocab_size * dim) memory

Problems with massive models:
- LLaMA: 32k vocab × 4096 dims = 131M params
- GPT-4 (estimated): Maybe 100k+ vocab × 12288 dims
- Memory: Embedding table becomes bottleneck

Optimization 1: Shared embedding/unembedding
Output layer shares matrix with input embeddings
(saves ~50% of embedding table memory)

Optimization 2: Factorization
E ∈ ℝ^(vocab × dim)
Split into:
- E_1 ∈ ℝ^(vocab × d_small)  (heavy)
- E_2 ∈ ℝ^(d_small × dim)    (light)
- E ≈ E_1 @ E_2  (low-rank approximation)
Saves memory but loses capacity

Optimization 3: Quantization
Store embeddings as int8 instead of float32
4× memory savings, slight accuracy loss

Modern solution: GPUs with fast embeddings
A100 has 40GB memory, handles billions of embeddings
```

### Transfer Learning with Embeddings

```
Scenario: Want to fine-tune on new task

Option 1: Freeze embeddings
- Keep E pretrained
- Only train transformer layers
- Fast training, limits adaptation
- Good when data is small

Option 2: Fine-tune embeddings
- Update E during training
- Slow but can specialize embeddings
- Risk: Overfit on new domain
- Good when data is large

Option 3: Initialize only
- Use pretrained E as initialization
- Update weights from there
- Compromise approach

Best practice:
- Small data → freeze embeddings
- Large data → fine-tune embeddings
- Medium data → depends on domain similarity
```

### Cross-Lingual Embeddings

```
Goal: Single embedding space for multiple languages

Approach 1: Aligned embeddings
- Train embeddings separately per language
- Learn rotation matrices to align spaces
- Expensive alignment training

Approach 2: Shared tokenizer
- One vocab for all languages
- One embedding matrix
- High-frequency words (e.g., "the") exist in many languages
- Automatic cross-lingual transfer

Approach 3: Back-translation
- Translate sentences across languages
- Embeddings of translations should be close
- Contrastive loss

Result:
- Sentence in English close to translation in Spanish
- Enables zero-shot cross-lingual transfer
```

### Future: Beyond Fixed Embeddings

```
Recent research directions:

1. Continuous embeddings
   - Instead of discrete tokens → continuous vectors
   - Gradual gradients, smoother learning
   - Not yet mainstream
   
2. Learned distance metrics
   - Different distance function per domain
   - "king" vs "queen" use different metric than "cat" vs "dog"
   
3. Adaptive embeddings
   - Embedding changes based on layer
   - Layer 1: general meaning
   - Layer 12: task-specific meaning
   
4. Semantic hashing
   - Map embeddings to binary codes
   - Fast similarity (Hamming distance)
   - Extreme quantization
   
5. Product quantization
   - Split embedding into regions
   - Quantize each region independently
   - Hybrid of dense and discrete
```

---

## Summary & Key Insights

**Embedding fundamentals**:
1. Embeddings = dense vectors encoding semantic meaning
2. Similar concepts → similar vectors
3. Trained via prediction, contrastive learning, or masked language modeling

**Practical properties**:
1. Smaller than one-hot encoding (768 << 50k)
2. Enable vector arithmetic for relationships
3. Transfer learning: pretrained embeddings help new tasks

**Advanced concepts**:
1. Contextual embeddings more powerful than static
2. Anisotropy problem: embeddings cluster on cone
3. Distributed representations provide robustness

**Trade-offs**:
- Larger dimension: More capacity, slower
- Contextual: Better quality, must re-embed
- Frozen: Faster training, less adaptation

**Key equation**:
```
Similarity(a, b) = a·b / (||a|| ||b||)  [cosine]
Quality = P(semantically_similar_pairs_close 
        - semantically_dissimilar_pairs_far)
```
