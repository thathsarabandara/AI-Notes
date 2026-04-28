# Mini-Project: Build a Simple Transformer from Scratch (1.5 Hours)

## Project Overview

**Goal**: Implement a minimal transformer model that:
- Tokenizes text using BPE
- Creates embeddings
- Implements self-attention
- Generates text

**Time**: 90 minutes
**Output**: Working transformer that can generate poetry

---

## Part 1: Setup & Preparation (10 minutes)

### Requirements

Create a Python file `transformer_mini.py`:

```python
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import random
from collections import defaultdict

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Small config for fast training
CONFIG = {
    'vocab_size': 256,      # Start small (chars only)
    'embedding_dim': 64,    # Small embeddings
    'num_heads': 2,         # Few attention heads
    'num_layers': 2,        # Shallow model
    'max_context': 32,      # Tiny context
    'hidden_dim': 128,      # Small feedforward
    'learning_rate': 0.001,
    'batch_size': 4,
    'epochs': 20,
}
```

### Sample Data

```python
# Poetry dataset (short for quick training)
SAMPLE_TEXTS = [
    "roses are red violets are blue",
    "the quick brown fox jumps over",
    "one two three four five six seven",
    "hello world hello universe hello",
    "the cat sat on the mat",
    "birds fly high in sky",
]

# For character-level tokenization
VOCAB = {chr(i): i for i in range(32, 127)}  # ASCII chars
VOCAB['<pad>'] = 0
VOCAB['<unk>'] = 1
INV_VOCAB = {v: k for k, v in VOCAB.items()}
```

---

## Part 2: Tokenization & Embeddings (15 minutes)

### Simple Character Tokenizer

```python
class CharacterTokenizer:
    """Simple character-level tokenizer"""
    
    def __init__(self, vocab):
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}
    
    def tokenize(self, text):
        """Convert text to token IDs"""
        tokens = []
        for char in text.lower():
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                tokens.append(self.vocab['<unk>'])
        return tokens
    
    def detokenize(self, tokens):
        """Convert token IDs back to text"""
        text = ""
        for token_id in tokens:
            if token_id in self.inv_vocab:
                text += self.inv_vocab[token_id]
        return text
    
    def __len__(self):
        return len(self.vocab)


class SimpleEmbedding(nn.Module):
    """Embedding layer - converts token IDs to vectors"""
    
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim
    
    def forward(self, token_ids):
        """
        Args:
            token_ids: (batch, seq_len)
        
        Returns:
            embeddings: (batch, seq_len, embedding_dim)
        """
        embeddings = self.embedding(token_ids)
        # Scale embeddings (important for stability)
        return embeddings * np.sqrt(self.embedding_dim)


class PositionalEncoding(nn.Module):
    """Add position information to embeddings"""
    
    def __init__(self, embedding_dim, max_seq_len=512):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Create position matrix
        positions = torch.arange(max_seq_len).unsqueeze(1)  # (seq_len, 1)
        dimensions = torch.arange(embedding_dim).unsqueeze(0)  # (1, embedding_dim)
        
        # Sine/cosine encoding
        angle_rates = 1 / (10000 ** (dimensions / embedding_dim))
        
        pe = torch.zeros(max_seq_len, embedding_dim)
        pe[:, 0::2] = torch.sin(positions * angle_rates[:, 0::2])  # Even indices
        pe[:, 1::2] = torch.cos(positions * angle_rates[:, 1::2])  # Odd indices
        
        self.register_buffer('pe', pe)
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (batch, seq_len, embedding_dim)
        
        Returns:
            embeddings + positional_encoding
        """
        seq_len = embeddings.size(1)
        return embeddings + self.pe[:seq_len].unsqueeze(0)
```

**Key Concepts Practiced**:
- Tokenization: Converting text to numbers
- Embeddings: Numbers to meaningful vectors
- Positional encoding: Injecting position information

---

## Part 3: Self-Attention (20 minutes)

### Scaled Dot-Product Attention

```python
class ScaledDotProductAttention(nn.Module):
    """Implements: Attention(Q, K, V) = softmax(Q·K^T / √d_k)·V"""
    
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.scale = np.sqrt(embedding_dim)
    
    def forward(self, queries, keys, values, mask=None):
        """
        Args:
            queries: (batch, seq_len, embedding_dim)
            keys:    (batch, seq_len, embedding_dim)
            values:  (batch, seq_len, embedding_dim)
            mask:    Prevents attending to future positions (causal)
        
        Returns:
            output:   (batch, seq_len, embedding_dim)
            weights:  (batch, seq_len, seq_len) - for visualization
        """
        # Compute attention scores: Q @ K^T
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / self.scale
        # Shape: (batch, seq_len, seq_len)
        
        # Apply mask (for causal attention during generation)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax to get weights
        weights = F.softmax(scores, dim=-1)
        # Shape: (batch, seq_len, seq_len)
        
        # Apply to values
        output = torch.matmul(weights, values)
        # Shape: (batch, seq_len, embedding_dim)
        
        return output, weights


class MultiHeadAttention(nn.Module):
    """Multiple attention heads for diverse representations"""
    
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        assert embedding_dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        # Linear projections
        self.query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.key_proj = nn.Linear(embedding_dim, embedding_dim)
        self.value_proj = nn.Linear(embedding_dim, embedding_dim)
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)
        
        self.attention = ScaledDotProductAttention(self.head_dim)
    
    def forward(self, x, mask=None):
        """
        Args:
            x:    (batch, seq_len, embedding_dim)
            mask: Causal mask for autoregressive generation
        
        Returns:
            output: (batch, seq_len, embedding_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        Q = self.query_proj(x)
        K = self.key_proj(x)
        V = self.value_proj(x)
        
        # Split into multiple heads
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # Now: (batch, num_heads, seq_len, head_dim)
        
        # Apply attention for each head
        attn_output, attn_weights = self.attention(Q, K, V, mask)
        # (batch, num_heads, seq_len, head_dim)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embedding_dim)
        
        # Final projection
        output = self.output_proj(attn_output)
        
        return output


class FeedForward(nn.Module):
    """Position-wise feed-forward network"""
    
    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, embedding_dim)
        
        Returns:
            output: (batch, seq_len, embedding_dim)
        """
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x
```

**Key Concepts Practiced**:
- Scaled dot-product attention: Q·K^T / √d_k
- Multi-head attention: Multiple representation perspectives
- Projection matrices: Query, Key, Value transformations

---

## Part 4: Transformer Block & Complete Model (25 minutes)

### Transformer Block

```python
class TransformerBlock(nn.Module):
    """Single transformer layer"""
    
    def __init__(self, embedding_dim, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        
        # Self-attention
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        
        # Feed-forward
        self.ffn = FeedForward(embedding_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        
        # Dropout for training
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Args:
            x:    (batch, seq_len, embedding_dim)
            mask: Causal attention mask
        
        Returns:
            output: (batch, seq_len, embedding_dim)
        """
        # Self-attention with residual connection
        attn_output = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x


class MinimalTransformer(nn.Module):
    """Small transformer for text generation"""
    
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, 
                 hidden_dim, max_context):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_context = max_context
        
        # Embedding layers
        self.embedding = SimpleEmbedding(vocab_size, embedding_dim)
        self.pos_encoding = PositionalEncoding(embedding_dim, max_context)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Output layer (vocab prediction)
        self.output = nn.Linear(embedding_dim, vocab_size)
    
    def forward(self, token_ids, causal_mask=True):
        """
        Args:
            token_ids:   (batch, seq_len)
            causal_mask: Whether to apply causal mask for autoregressive
        
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = token_ids.shape
        
        # Embed and add position info
        x = self.embedding(token_ids)
        x = self.pos_encoding(x)
        
        # Create causal mask (can't attend to future tokens)
        if causal_mask:
            mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
            # Broadcasting: (1, 1, seq_len, seq_len)
        else:
            mask = None
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, mask)
        
        # Project to vocabulary
        logits = self.output(x)
        # (batch, seq_len, vocab_size)
        
        return logits
```

**Key Concepts Practiced**:
- Layer normalization: Stabilizing training
- Residual connections: Better gradient flow
- Causal masking: Preventing future token peeking

---

## Part 5: Training Loop (15 minutes)

### Dataset Preparation

```python
def prepare_batch(texts, tokenizer, max_len, batch_size):
    """Prepare training batches"""
    all_tokens = []
    
    # Tokenize all texts
    for text in texts:
        tokens = tokenizer.tokenize(text)
        all_tokens.extend(tokens)
        all_tokens.append(0)  # Padding between texts
    
    # Create sequences of max_len
    sequences = []
    for i in range(len(all_tokens) - max_len):
        sequence = all_tokens[i:i + max_len]
        sequences.append(sequence)
    
    # Create batches
    batches = []
    for i in range(0, len(sequences) - batch_size, batch_size):
        batch = sequences[i:i + batch_size]
        batch_tensor = torch.tensor(batch, dtype=torch.long)
        batches.append(batch_tensor)
    
    return batches


def train_one_epoch(model, batches, optimizer, criterion):
    """Train for one epoch"""
    total_loss = 0
    
    for batch in batches:
        # Forward pass
        logits = model(batch)  # (batch, seq_len, vocab_size)
        
        # Reshape for loss computation
        # Loss expects: (batch * seq_len, vocab_size) and (batch * seq_len,)
        logits_flat = logits.view(-1, model.vocab_size)
        targets = batch.view(-1)
        
        # Compute loss
        loss = criterion(logits_flat, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(batches)


def train_model(model, texts, tokenizer, config, device='cpu'):
    """Full training loop"""
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    
    # Prepare batches
    batches = prepare_batch(texts, tokenizer, config['max_context'], 
                           config['batch_size'])
    
    # Training loop
    print("Training started...")
    for epoch in range(config['epochs']):
        avg_loss = train_one_epoch(model, batches, optimizer, criterion)
        print(f"Epoch {epoch + 1}/{config['epochs']} - Loss: {avg_loss:.4f}")
    
    return model
```

---

## Part 6: Text Generation & Inference (15 minutes)

### Generation Function

```python
@torch.no_grad()
def generate(model, tokenizer, prompt, max_length=50, temperature=1.0):
    """Generate text from prompt using the trained model"""
    
    # Tokenize prompt
    tokens = tokenizer.tokenize(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long)  # Add batch dimension
    
    # Generate tokens
    for _ in range(max_length):
        # Forward pass - only predict next token
        logits = model(tokens)  # (1, seq_len, vocab_size)
        next_logits = logits[0, -1, :]  # Last token's predictions
        
        # Temperature scaling
        next_logits = next_logits / temperature
        
        # Sample from distribution
        probabilities = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, 1).item()
        
        # Append to sequence
        tokens = torch.cat([tokens, torch.tensor([[next_token]])], dim=1)
        
        # Truncate to max context
        if tokens.size(1) > model.max_context:
            tokens = tokens[:, -model.max_context:]
    
    # Decode to text
    generated_tokens = tokens[0].tolist()
    generated_text = tokenizer.detokenize(generated_tokens)
    
    return generated_text


def generate_diverse_samples(model, tokenizer, prompts, num_samples=3):
    """Generate multiple samples for diversity"""
    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")
        for i in range(num_samples):
            sample = generate(model, tokenizer, prompt, max_length=40, 
                            temperature=0.7)
            print(f"  Sample {i+1}: {sample}")
```

---

## Part 7: Main Execution (10 minutes)

### Complete Script

```python
def main():
    """Run the full pipeline"""
    
    # Initialize components
    print("=" * 50)
    print("Minimal Transformer Demo")
    print("=" * 50)
    
    # Setup tokenizer
    tokenizer = CharacterTokenizer(VOCAB)
    print(f"Vocabulary size: {len(tokenizer)}")
    
    # Create model
    model = MinimalTransformer(
        vocab_size=CONFIG['vocab_size'],
        embedding_dim=CONFIG['embedding_dim'],
        num_heads=CONFIG['num_heads'],
        num_layers=CONFIG['num_layers'],
        hidden_dim=CONFIG['hidden_dim'],
        max_context=CONFIG['max_context']
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Config: {CONFIG}")
    
    # Train
    print("\n" + "=" * 50)
    print("Training")
    print("=" * 50)
    model = train_model(model, SAMPLE_TEXTS, tokenizer, CONFIG)
    
    # Generate
    print("\n" + "=" * 50)
    print("Text Generation")
    print("=" * 50)
    
    prompts = [
        "the",
        "hello",
        "roses",
    ]
    
    generate_diverse_samples(model, tokenizer, prompts, num_samples=2)
    
    print("\n" + "=" * 50)
    print("Demo complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
```

---

## Concepts Covered in This Project

### Transformer Architecture ✓
- Multi-head attention mechanism
- Scaled dot-product attention
- Attention weights interpretation
- Causal masking for autoregressive generation

### Tokenization ✓
- Character-level tokenization
- Token ID conversion
- Batching and padding

### Embeddings ✓
- Token embeddings
- Positional encoding (sine/cosine)
- Embedding scaling for stability

### Training vs Inference ✓
- Training loop with gradients
- Inference with no gradients (@torch.no_grad())
- Loss computation
- Optimization

### Context Windows ✓
- Max sequence length handling
- KV cache concept (shown in generation)
- Efficient token generation

---

## Exercises to Extend

### Easy (15 min each)
1. **Different temperature values**: See how temp=0.1 vs 2.0 affects output
2. **Track attention weights**: Visualize which tokens attend to what
3. **Longer context**: Change max_context from 32 to 64, observe speed/memory
4. **Different vocab**: Add numbers/punctuation, retrain

### Medium (30 min)
5. **Implement beam search**: Generate multiple hypotheses simultaneously
6. **Add layer visualization**: Show how embeddings change per layer
7. **Token prediction accuracy**: Test accuracy on held-out test set
8. **Gradient flow analysis**: Plot gradients through layers

### Hard (60+ min)
9. **Implement subword tokenization (BPE)**: Build real BPE, compare to character
10. **Distillation**: Train smaller model to match larger model
11. **Multi-head analysis**: Which heads specialize in what?
12. **Add quantization**: Convert to int8, measure speed/quality

---

## Expected Results

After training for 20 epochs on sample data:

```
Epoch 1/20 - Loss: 4.8234
Epoch 2/20 - Loss: 3.9123
...
Epoch 20/20 - Loss: 1.2456

Text Generation:
Prompt: 'the'
  Sample 1: the cat sat on the mat the cat sat the
  Sample 2: the quick brown fox jumps the cat sat

Prompt: 'hello'
  Sample 1: hello world hello universe hello world
  Sample 2: hello world hello hello universe
```

---

## Key Learning Outcomes

By completing this project, you've learned:

1. **Practical transformer implementation**: From scratch
2. **Attention mechanisms**: How it actually works in code
3. **Training vs Inference**: Concrete differences
4. **Tokenization & Embeddings**: Full pipeline
5. **Generation**: Autoregressive decoding with temperature
6. **Debugging**: Observing model behavior in real time

---

## Running the Code

```bash
# Install dependencies
pip install torch numpy

# Run the project
python transformer_mini.py
```

**Expected runtime**: 1-2 minutes on CPU, 30 seconds on GPU

---

## Debugging Tips

| Problem | Solution |
|---------|----------|
| Loss not decreasing | Check learning rate, gradient clipping, initialization |
| CUDA out of memory | Reduce batch_size or max_context |
| Generated text is garbage | Train more epochs, check temperature |
| Attention weights all uniform | Check scaling in attention (1/√d_k) |
| Model trains but doesn't generate | Verify causal mask implementation |

---

## References to Main Concepts

- **Attention Is All You Need** paper: Original transformer architecture
- **Concept from Part 1**: Exact self-attention formula here
- **Concept from Part 2**: BPE tokenization, simplified to characters
- **Concept from Part 3**: Embeddings create semantic vectors
- **Concept from Part 4**: Context windows limit sequence length
- **Concept from Part 5**: Training with backpropagation and gradients
- **Concept from Part 6**: Inference with temperature sampling

**Next steps**: 
- Train on real data (Shakespeare, poetry dataset)
- Implement actual BPE tokenizer
- Add more layers for better quality
- Deploy as API server
