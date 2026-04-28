# Tokenization: BPE, WordPiece, and Beyond

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)

---

## Beginner Level

### Why Do We Need Tokenization?

**Problem**: Neural networks work with numbers, but text is symbols.

```
Input text: "Hello world"
Neural network needs: [2, 4, 5, 2, 1]  (numbers)
```

**Tokenization** = Breaking text into pieces and converting to IDs.

### What is a Token?

A **token** is the smallest unit the model processes. It could be:

1. **Word-level**: Each word is a token
   ```
   "The cat sat"
   Tokens: [The] [cat] [sat]
   ```

2. **Character-level**: Each character is a token
   ```
   "The cat"
   Tokens: [T] [h] [e] [ ] [c] [a] [t]
   Problem: Very long sequences, hard to learn
   ```

3. **Subword-level**: Between word and character (BEST APPROACH)
   ```
   "unbelievable"
   Tokens: [un] [believ] [able]
   
   "playing"
   Tokens: [play] [ing]
   ```

### The Problem with Word-Level Tokenization

```
Vocabulary size: 1 million+ tokens
Problem 1: Unknown words ("pizzeria")
  - Word never seen in training? → "<UNK>" token
  - Model can't process novel words
  - Model can't output them either

Problem 2: Misspellings
  - "teh cat" instead of "the cat"
  - Treated as completely different word
  - Model hasn't learned it

Problem 3: Memory inefficient
  - Each token needs an embedding vector
  - 1 million words × 768 dimensions = huge
  - Wasteful for rare words used once
```

### Subword Tokenization Advantages

```
With subword approach:
"unbelievable" = [un] [believ] [able]
"pizzeria" = [pizza] [eria] or [pizz] [er] [ia]
"teh" = [te] [h]

Benefits:
1. Handles unknown words by breaking into pieces
2. Misspellings are broken into familiar parts
3. Smaller vocabulary (no need for millions of words)
4. More efficient embedding table
```

---

## Intermediate Level

### Byte Pair Encoding (BPE)

**History**: Used by GPT-2

**Core Idea**: Start with characters, repeatedly merge most common pairs.

**Example**:

```
Step 0: Input corpus
"low low low low low"
"low high high high high"

Step 1: Split into characters + special end-marker
l o w </w>
l o w </w>
l o w </w>
...

Frequency count:
("l", "o"): 10 times
("o", "w"): 10 times
("w", "</w>"): 10 times

Step 2: Merge most frequent pair
Choose: ("l", "o") → "lo"

After merge:
lo w </w>
lo w </w>
lo w </w>
...

Frequency now:
("lo", "w"): 10 times
("w", "</w>"): 10 times

Step 3: Merge next most frequent
Choose: ("lo", "w") → "low"

After merge:
low </w>
low </w>
...

Frequency now:
("low", "</w>"): 10 times

Step 4: Merge one more time
Choose: ("low", "</w>") → "low</w>"

Final result:
Vocabulary: {l, o, w, </w>, lo, low, low</w>}
Tokens: [low</w>, low</w>, ...]
```

**Key Points**:
- `</w>` marks end of word (helps reconstruction)
- Done recursively (continue until vocab size target reached)
- Deterministic (same corpus → same vocabulary)

### WordPiece (Google's Approach)

**Used by**: BERT, RoBERTa, DistilBERT

**Key Difference from BPE**: Uses likelihood instead of frequency

```
Instead of merging most common pair,
merge pair that maximizes likelihood of corpus.

Likelihood = P(pair) / (P(token1) × P(token2))

Example:
Pair 1 ("l", "o"): appears 100 times
  P(l) = 0.05, P(o) = 0.05
  Likelihood = 100 / (0.05 × 0.05) = 40,000

Pair 2 ("th", "e"): appears 50 times
  P(th) = 0.02, P(e) = 0.04
  Likelihood = 50 / (0.02 × 0.04) = 62,500

Choose Pair 2 (higher likelihood)
```

**Interpretation**: 
- Captures when a pair "belongs together"
- Even if less frequent, a meaningful pair might score higher
- "th" and "e" together are very meaningful

### Vocabulary Building Process

```
BPE/WordPiece vocabulary building:

Start:
- All characters (a-z, A-Z, 0-9, special chars)
- Vocab size: ~256

Vocabulary: {a, b, c, ..., z, <unk>, </w>}

Train on corpus:
- English Wikipedia
- Corpus size: billions of tokens
- Run tokenization algorithm 50,000 iterations

After 1,000 iterations:
Vocab: {a, b, c, ..., the, ing, er, ...}
Size: ~1,256

After 50,000 iterations:
Vocab: {a, ..., z, ..., the, that, this, ..., unbelievable, ...}
Size: ~50,256
(GPT-2 uses 50,257 vocab size)

Key insight: Vocab is FROZEN after training
- Same vocabulary used for inference
- New texts tokenized with existing vocab
```

### Tokenization Process at Inference

```
Input: "unbelievable cats playing"

BERT/WordPiece tokenizer:
1. Lowercase: "unbelievable cats playing"
2. Basic tokenization (split on whitespace/punctuation)
   ["unbelievable", "cats", "playing"]
3. WordPiece tokenization: find longest vocab match
   "unbelievable" not in vocab
     → find longest prefix in vocab → "un" ✓
     → remaining: "believable"
     → find longest prefix → "believ" ✓
     → remaining: "able"
     → find longest prefix → "able" ✓
   Result: [un, believ, able]
   
   "cats" is in vocab → [cats]
   "playing" not in vocab
     → [play, ##ing]  (## means subword continuation)

4. Convert to IDs:
   Vocab: {[UNK]: 0, [CLS]: 101, [SEP]: 102, ..., 
           un: 6589, believ: 7234, able: 3042,
           cats: 4388, play: 2433, ##ing: 2086}
   
   Result: [6589, 7234, 3042, 4388, 2433, 2086]
```

### Special Tokens

```
Different tokenizers use different special tokens:

BERT:
[CLS] - classification token (start)
[SEP] - separator between sentences
[UNK] - unknown token
[PAD] - padding

GPT:
<|endoftext|> - end of text
<|padding|> - padding (sometimes)

Claude/Modern LLMs:
<|start_header_id|> - header markers
<|end_header_id|>
<|start_of_thinking|>
...
```

---

## Advanced Level

### Information-Theoretic View of BPE

**Entropy consideration**:

```
Fixed vocabulary size V forces trade-off:
- Larger tokens → fewer tokens per sequence
           but → harder to generalize to new combinations
           
- Smaller tokens → more tokens per sequence
           but → better coverage of novel words

Optimal vocabulary size balances:
- Compression: using fewer bits per token
- Expressiveness: not losing information

Information needed to specify position:
- With vocab size 256: log₂(256) = 8 bits per token
- With vocab size 50000: log₂(50000) ≈ 16 bits per token

Context window tradeoff:
- Larger tokens → more context in same token limit
- Smaller tokens → less context

GPT-3 uses 50k vocab + 2k context = same model as GPT-2 but longer context
```

### SentencePiece Tokenization

**Difference**: Works on raw bytes (UTF-8), not characters

```
Standard BPE:
Step 1: Convert to characters
"こんにちは" (Japanese)
→ [?, ?, ?, ?]  (raw bytes hard to handle)

SentencePiece:
Step 1: Work directly on UTF-8 bytes
"こんにちは" 
→ Bytes: [0xE3, 0x81, 0x93, ...] 
→ Merge bytes directly

Advantages:
1. Works on any language (no Unicode issues)
2. No preprocessing needed
3. Consistent handling of all languages

Used by: BERT multilingual, T5, mT5, mBART, LLaMA
```

### Token Probability Distributions

**At tokenization level**:

```
For unknown word "pizzeria":

BPE approach:
- Keeps merging until can't match
- Results in: [pizza] [eria]
- Both are in vocabulary

If completely unknown combination:
- Breaks into characters + merges within context
- Character sequences most common in training

Example:
Unknown word: "xyzabc"
Breaks to: [xy] [zab] [c]  
(these subwords appeared in training)
```

### Tokenization-Aware Model Architecture

```
Modern best practice:

1. Tokenizer and Model co-designed
   BertTokenizer → BERT weights
   (mismatching them = poor performance)

2. Vocabulary size implications:
   - Embedding table size: vocab_size × embedding_dim
   - GPT-2: 50k vocab × 768 dim ≈ 38 million params
   - LLaMA: 32k vocab × 4096 dim ≈ 131 million params
   
3. Token efficiency metric:
   Tokens_per_word = total_tokens / word_count
   - English with BPE: ~1.3 tokens per word
   - English with WordPiece: ~1.3 tokens per word
   - CJK (Chinese) with SentencePiece: ~1.0-1.5
   - Code (Python) with BPE: ~1.5-2.0 (includes symbols)
```

### Tokenization Biases and Artifacts

```
Hidden issues with tokenization:

1. Word order dependence
   "new york" → [new] [york]
   "newborn" → [new] [##born]
   Same prefix but different meaning
   
2. Language bias
   English: efficient (fewer tokens)
   Chinese: less efficient (more tokens)
   → Model "prefers" English (gets longer context)
   
3. Symbol representation
   Code: "function()" → [function] [(] [)]
   Text: "function()" → [function()] (single token)
   → Different processing for same sequence!

4. Rare token exploitation
   Attacker crafted input:
   "egg" → [egg]
   "ĕgg" → [ĕ] [##gg]  (looks like egg, different tokens)
   
   Model might process differently due to tokenization
```

### Efficiency Analysis: Characters vs Words vs Subwords

```
Text: "The quick brown fox jumps over the lazy dog"

Character-level:
Input: [T] [h] [e] [ ] [q] [u] [i] [c] [k] ...
Tokens: 44 tokens
Attention: 44×44 = 1,936 operations
Problem: Sequence very long, hard to learn patterns

Word-level:
Input: [The] [quick] [brown] [fox] [jumps] [over] [the] [lazy] [dog]
Tokens: 9 tokens
Attention: 9×9 = 81 operations
Problem: What about "quickly" (not in vocab)? "running" (not in vocab)?

Subword (BPE):
Input: [The] [quick] [brown] [fox] [jump] [s] [over] [the] [lazy] [dog]
Tokens: 12 tokens
Attention: 12×12 = 144 operations
Benefits: Handles unknowns, reasonable length
(In practice: "jumps" might be single token)

Efficiency ranking: Word > Subword > Character
Generalization ranking: Character > Subword > Word
Best choice: Subword (best balance)
```

### Cross-Lingual Tokenization

```
For multilingual models:

Shared vocabulary across languages:
- Common tokens: [the], [is], [and]
- Language-specific tokens: [日本], [Ξ] (Greek)
- Frequency-weighted

Result:
- English: ~1.3 tokens/word
- Chinese: ~1.0 tokens/word
- Arabic: ~1.4 tokens/word
- Code mixed: ~1.5 tokens/word

Imbalance creates subtle biases:
- English text = shorter sequences
- Gets more context window space
- Model implicitly "prefers" English
```

### Vocabulary Design for Specific Domains

```
General vocabulary (GPT-2 style):
- Common in training corpus
- 50,000 tokens
- Good for general text

Code-specific tokenization:
- Add: function, class, return, import, etc.
- Add: special operators, brackets
- Result: code tokenizes more efficiently

Medical vocabulary:
- Keep frequent medical terms atomic
- [cardiovascular], [myocardial], [infarction]
- Better than [car] [dio] [vascular]

Mismatch problem:
- Fine-tune on medical data with GPT-2 tokenizer
- Medical terms break into random subwords
- Model harder to train
- Solution: Pre-tokenize with domain vocab
```

### Future: Beyond Fixed Vocabularies

```
Research directions:

1. Dynamic tokenization
   - Token boundaries depend on context
   - "read" as one token vs [re] [ad] based on context
   
2. Hybrid approaches
   - Keep common words, use BPE for tail
   - Adaptive vocabulary per layer
   
3. Continuous tokenization
   - Soft token boundaries
   - Mix of multiple token interpretations
   
4. Learned tokenization
   - Train tokenizer jointly with model
   - Tokenizer learned end-to-end (not fixed)
   
Benefits: More efficient, fewer total tokens, better generalization
```

---

## Summary Table

| Approach | Vocab Size | Efficiency | Unknown Words | Compute |
|----------|-----------|-----------|----------------|---------|
| Character | 256 | Poor | Perfect | Slow (long sequence) |
| Word | 50k-1M | Perfect | Bad | Fast but incomplete |
| BPE | 50k | Good | Good | Balanced |
| WordPiece | 30k | Good | Good | Balanced |
| SentencePiece | 32k-50k | Good | Good | Balanced |

## Key Takeaways

1. **No silver bullet**: Each tokenization method has tradeoffs
2. **Token efficiency matters**: Fewer tokens = more context = better performance
3. **Vocab is frozen**: Built once during training, reused forever
4. **Embeddings are expensive**: vocab_size × dim_size = big memory chunk
5. **Language bias exists**: Some languages tokenize better than others
6. **Domain-specific tuning helps**: Medical/code text benefits from custom tokenizers
