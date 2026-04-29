# Chunking Strategies - Deep Dive

## Table of Contents
1. [Why Chunking Matters](#why-chunking-matters)
2. [Beginner Strategies](#beginner-strategies)
3. [Intermediate Strategies](#intermediate-strategies)
4. [Expert Strategies](#expert-strategies)
5. [Comparison & Best Practices](#comparison--best-practices)

---

## Why Chunking Matters

### The Chunking Challenge

```
Problem: Large documents can't be used directly in RAG

┌─────────────────────────────────────────────────────┐
│ "This is a 50,000 word research paper about...    │
│  ...blah blah blah... (lots of content)...        │
│  ...more content... (lots and lots)...            │
│  ...conclusion." (way too large)                   │
└─────────────────────────────────────────────────────┘
                    ↓
            CHUNKING REQUIRED
                    ↓
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ "This is a       │  │ "...more about   │  │ "...in           │
│ research paper   │  │ the topic..."    │  │ conclusion..."   │
│ about..."        │  │ (256 tokens)     │  │ (256 tokens)     │
│ (256 tokens)     │  └──────────────────┘  └──────────────────┘
└──────────────────┘
```

### Impact on RAG Quality

| Chunk Size | Pros | Cons |
|-----------|------|------|
| Very Small (50 tokens) | Precise matching | Context loss, noise |
| Small (128 tokens) | Good precision | May lose nuance |
| Medium (256-512 tokens) | Balanced | Fewer chunks, but comprehensive |
| Large (1024+ tokens) | Full context | May retrieve irrelevant info |

---

## Beginner Strategies

### 1. Fixed-Size Character Chunking
```python
def fixed_char_chunk(text, chunk_size=1000, overlap=0):
    """Simple: split every N characters"""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i+chunk_size]
        if len(chunk) > 0:
            chunks.append(chunk)
    return chunks

# Usage
text = "Python is a programming language..." * 100
chunks = fixed_char_chunk(text, chunk_size=500)
print(f"Number of chunks: {len(chunks)}")
print(f"First chunk: {chunks[0][:100]}...")
print(f"Last chunk: {chunks[-1][:100]}...")
```

**Pros**: Simple, fast, predictable
**Cons**: Splits mid-sentence, loses meaning

### 2. Fixed-Size Token Chunking
```python
import tiktoken

def fixed_token_chunk(text, chunk_size=256, 
                     model="gpt-3.5-turbo", overlap=0):
    """Split by token count (more accurate than chars)"""
    encoding = tiktoken.encoding_for_model(model)
    tokens = encoding.encode(text)
    chunks = []
    
    for i in range(0, len(tokens), chunk_size - overlap):
        token_chunk = tokens[i:i+chunk_size]
        chunk_text = encoding.decode(token_chunk)
        chunks.append(chunk_text)
    
    return chunks

# Why tokens > characters?
# - 1 token ≈ 4 chars (approximate)
# - "don't" = 2 tokens, "don" + "'t"
# - Different models tokenize differently
```

**Pros**: Matches LLM token limits, more accurate
**Cons**: Model-dependent, slower

### 3. Newline/Paragraph Chunking
```python
def paragraph_chunk(text):
    """Split by paragraphs (double newlines)"""
    # Split by double newline (paragraph boundary)
    paragraphs = text.split('\n\n')
    
    # Filter empty paragraphs
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    return paragraphs

# Example
text = """
Machine learning is a field of study.

It focuses on algorithms that can learn from data.

Deep learning is a subset of machine learning.
"""

paragraphs = paragraph_chunk(text)
# Result: 3 paragraphs separated by content

# Cons: Some docs have inconsistent newlines
```

---

## Intermediate Strategies

### 1. Sentence-Based Chunking
```python
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt')

def sentence_chunk(text, sentences_per_chunk=3, overlap_sentences=0):
    """Group sentences into chunks"""
    sentences = sent_tokenize(text)
    chunks = []
    
    step = sentences_per_chunk - overlap_sentences
    
    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i:i+sentences_per_chunk]
        chunk = " ".join(chunk_sentences)
        chunks.append(chunk)
    
    return chunks

# Example
text = """Python is a high-level language. It's easy to learn. 
         It has a large community. Many libraries are available."""

chunks = sentence_chunk(text, sentences_per_chunk=2, overlap_sentences=1)
# Chunk 1: "Python is a high-level language. It's easy to learn."
# Chunk 2: "It's easy to learn. It has a large community."
# Chunk 3: "It has a large community. Many libraries are available."
```

**Pros**: Respects grammar, natural boundaries
**Cons**: Sentence length varies, may need additional splitting

### 2. Recursive Chunking
```python
def recursive_chunk(text, max_chunk_size=512, overlap=50,
                   separators=["\n\n", "\n", ". ", " "]):
    """
    Recursively split by best separator.
    Tries major separators first (paragraphs),
    then finer ones (sentences, words).
    """
    
    def split_recursive(text, separators):
        if len(text) <= max_chunk_size:
            return [text]
        
        separator = separators[0]
        
        if separator in text:
            # Split by this separator
            parts = text.split(separator)
            good_chunks = []
            current = ""
            
            for part in parts:
                potential = (current + separator + part if current 
                            else part)
                
                if len(potential) <= max_chunk_size:
                    current = potential
                else:
                    if current:
                        good_chunks.append(current)
                    current = part
            
            if current:
                good_chunks.append(current)
            
            # Recursively split large chunks with next separator
            final_chunks = []
            for chunk in good_chunks:
                if len(chunk) > max_chunk_size:
                    final_chunks.extend(
                        split_recursive(chunk, separators[1:])
                    )
                else:
                    final_chunks.append(chunk)
            
            return final_chunks
        
        # No separator found, try next one
        elif len(separators) > 1:
            return split_recursive(text, separators[1:])
        else:
            # Fallback: split evenly
            return [text[i:i+max_chunk_size] 
                   for i in range(0, len(text), max_chunk_size)]
    
    return split_recursive(text, separators)

# Example: Document structure preserved
text = """
## Chapter 1

This is the introduction. It explains the basics.

### Section 1.1

More detailed information about topic 1.
Continuing with topic 1 explanation.

### Section 1.2

Now we discuss topic 2 in detail.
"""

chunks = recursive_chunk(text, max_chunk_size=200)
# Respects: Chapters > Sections > Paragraphs > Sentences > Words
```

**Pros**: Preserves document structure, smart splitting
**Cons**: More complex, slower

### 3. Overlapping Chunks
```python
def overlapping_chunk(text, chunk_size=512, overlap=50):
    """Create chunks with overlap for context preservation"""
    chunks = []
    
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i+chunk_size]
        if len(chunk) > 50:  # Avoid tiny final chunks
            chunks.append(chunk)
    
    return chunks

# Visual example:
# Text: "AAAA|BBBB|CCCC|DDDD"
# chunk_size=4, overlap=2
# 
# Chunk 1: "AAAA|BB"     [0:6]
# Chunk 2: "AAAB|BBBB"   [4:8]
# Chunk 3: "BCCC|CCCC"   [6:10]
# Chunk 4: "CCDD|DDDD"   [8:12]

# Why overlap?
# - Important info might be at chunk boundary
# - Overlap helps retrieve both chunks if query targets boundary
# - Retriever can then see full context
```

**Pros**: Preserves boundary information, better context
**Cons**: Increased storage, redundant data

### 4. Document-Structure-Aware Chunking
```python
import re

def structure_aware_chunk(text, chunk_size=512):
    """Respect document hierarchy (headings, etc.)"""
    
    # Split by headings first
    heading_pattern = r'^#{1,6}\s+'  # Markdown headings
    sections = re.split(heading_pattern, text, flags=re.MULTILINE)
    
    chunks = []
    
    for section in sections:
        if len(section) <= chunk_size:
            chunks.append(section.strip())
        else:
            # Recursively chunk large sections
            sub_chunks = recursive_chunk(section, max_chunk_size=chunk_size)
            chunks.extend(sub_chunks)
    
    return [c for c in chunks if c.strip()]

# Example Markdown
text = """
# Introduction

This is the intro.

## Background

More information here.
And more here.

### Subsection

Details about subsection.
"""

chunks = structure_aware_chunk(text)
# Keeps hierarchy intact
```

---

## Expert Strategies

### 1. Semantic Chunking
```python
from sentence_transformers import SentenceTransformer
import numpy as np

def semantic_chunk(text, embedding_model, 
                  similarity_threshold=0.8):
    """
    Chunk based on semantic similarity.
    If similarity drops below threshold, start new chunk.
    """
    
    sentences = sent_tokenize(text)
    model = SentenceTransformer(embedding_model)
    
    chunks = []
    current_chunk = [sentences[0]]
    current_embedding = model.encode(sentences[0])
    
    for sentence in sentences[1:]:
        new_embedding = model.encode(sentence)
        
        # Calculate similarity
        similarity = cosine_similarity(
            np.array(current_embedding),
            np.array(new_embedding)
        )
        
        # Add to current chunk if similar
        if similarity >= similarity_threshold:
            current_chunk.append(sentence)
        else:
            # Start new chunk
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
        
        current_embedding = new_embedding
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def cosine_similarity(a, b):
    """Cosine similarity between two vectors"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Result: Chunks are semantically coherent
# Topic shifts create chunk boundaries
```

**Pros**: Semantically meaningful chunks, preserves topics
**Cons**: Slower (requires embeddings for every sentence), more expensive

### 2. Context-Aware Chunking with Metadata
```python
from dataclasses import dataclass
from datetime import datetime

@dataclass
class Chunk:
    text: str
    source: str
    section: str
    page_number: int
    timestamp: datetime
    chunk_id: str

def chunking_with_metadata(document, chunk_size=512):
    """Chunk while preserving metadata for retrieval"""
    
    chunks = []
    
    for i, chunk_text in enumerate(recursive_chunk(
        document['text'], 
        max_chunk_size=chunk_size
    )):
        chunk = Chunk(
            text=chunk_text,
            source=document['source'],
            section=extract_section(document, chunk_text),
            page_number=extract_page(document, chunk_text),
            timestamp=document.get('timestamp', datetime.now()),
            chunk_id=f"{document['source']}_{i}"
        )
        chunks.append(chunk)
    
    return chunks

def extract_section(document, chunk_text):
    """Find which section/heading this chunk belongs to"""
    # Search backwards through document to find nearest heading
    pass

# Usage with Vector DB
def store_chunks(chunks, vector_db):
    for chunk in chunks:
        vector_db.upsert(
            id=chunk.chunk_id,
            vector=embedding_model.encode(chunk.text),
            metadata={
                'source': chunk.source,
                'section': chunk.section,
                'page': chunk.page_number,
                'timestamp': chunk.timestamp
            },
            text=chunk.text
        )

# Benefits:
# - Can filter by source, section, date
# - Better retrieval context
# - Easier to trace answer sources
```

### 3. Language-Specific Chunking
```python
def python_code_chunk(code, max_chunk_size=512):
    """Chunk code while preserving structure"""
    
    # Split by class/function definitions
    import re
    
    # Pattern for functions and classes
    pattern = r'(^(?:class|def)\s+\w+.*?:)'
    
    # Split while keeping delimiters
    parts = re.split(pattern, code, flags=re.MULTILINE)
    
    chunks = []
    current = ""
    
    for part in parts:
        potential = current + part
        
        if len(potential) <= max_chunk_size:
            current = potential
        else:
            if current:
                chunks.append(current)
            current = part
    
    if current:
        chunks.append(current)
    
    return chunks

# SQL chunking example
def sql_query_chunk(sql_file, max_chunk_size=512):
    """Chunk SQL while preserving queries"""
    
    # Split by query separators (GO, ;)
    queries = re.split(r';|\bGO\b', sql_file)
    
    chunks = []
    current = ""
    
    for query in queries:
        if len(current) + len(query) <= max_chunk_size:
            current += query + ";"
        else:
            if current:
                chunks.append(current)
            current = query + ";"
    
    return chunks
```

### 4. Adaptive Chunking Pipeline
```python
class AdaptiveChunker:
    """Automatically find best chunk size for your data"""
    
    def __init__(self, embedding_model):
        self.model = embedding_model
    
    def assess_document(self, document, sample_sizes=[256, 512, 1024]):
        """Test different chunk sizes on document"""
        
        results = {}
        
        for size in sample_sizes:
            chunks = recursive_chunk(
                document, 
                max_chunk_size=size
            )
            
            # Metrics
            results[size] = {
                'num_chunks': len(chunks),
                'avg_len': np.mean([len(c) for c in chunks]),
                'retrieval_quality': self.estimate_retrieval_quality(
                    chunks
                ),
                'storage_cost': len(chunks) * size
            }
        
        return results
    
    def estimate_retrieval_quality(self, chunks):
        """Estimate how well these chunks will retrieve"""
        
        # Test: Can we retrieve full context from chunk?
        # Test: Is semantic information preserved?
        
        embeddings = self.model.encode(chunks)
        
        # High variance = good differentiation
        variance = np.var(embeddings, axis=0).mean()
        
        return variance  # Higher is better
    
    def recommend_chunk_size(self, document):
        """Recommend optimal chunk size"""
        
        results = self.assess_document(document)
        
        # Balance: quality + storage
        scores = {}
        for size, metrics in results.items():
            score = (metrics['retrieval_quality'] / 
                    (1 + metrics['storage_cost'] / 10000))
            scores[size] = score
        
        return max(scores, key=scores.get)

# Usage
chunker = AdaptiveChunker(embedding_model)
optimal_size = chunker.recommend_chunk_size(my_document)
```

---

## Comparison & Best Practices

### Strategy Comparison

| Strategy | Speed | Quality | Complexity | Use Case |
|----------|-------|---------|-----------|----------|
| Fixed Char | Fast | Low | Very Low | Quick prototypes |
| Fixed Token | Fast | Medium | Low | General purpose |
| Sentence | Medium | Medium | Low | Standard documents |
| Recursive | Medium | High | Medium | Complex documents |
| Semantic | Slow | Very High | High | Quality-critical |
| Language-Specific | Medium | Very High | High | Code/SQL documents |

### Decision Tree

```
Do you have structured documents (Markdown, code)?
├─ YES → Recursive or Language-Specific
└─ NO → Continue

Are you prioritizing quality over speed?
├─ YES → Semantic chunking
└─ NO → Continue

Do you need fast prototyping?
├─ YES → Fixed token or Sentence
└─ NO → Continue

Do you have diverse document types?
└─ YES → Adaptive chunking
```

### Best Practices

1. **Choose appropriate separator hierarchy**
   ```python
   # Good for most documents
   separators = ["\n\n", "\n", ". ", " "]
   
   # For code
   separators = ["class ", "def ", "\n\n", "\n"]
   
   # For Markdown
   separators = ["# ", "## ", "### ", "\n\n"]
   ```

2. **Add context between chunks**
   ```python
   # Include header context in chunk
   chunk_with_context = f"""
   Source: {header}
   
   {chunk_text}
   """
   ```

3. **Use small overlap for important boundaries**
   ```python
   # If your boundary info is critical
   chunks = overlapping_chunk(text, chunk_size=512, overlap=100)
   ```

4. **Test on real queries**
   ```python
   # Don't just optimize chunk size
   # Test: Can I retrieve answer for common queries?
   
   test_queries = ["What is...?", "How do I...?"]
   for chunk_size in [256, 512, 1024]:
       retrieval_quality = evaluate_chunking(
           test_queries, 
           chunk_size
       )
   ```

5. **Monitor chunk quality in production**
   ```python
   # Track: Are users finding answer in retrieved chunks?
   
   chunk_hit_rate = chunks_containing_answer / total_queries
   
   if chunk_hit_rate < 0.7:
       # Reduce chunk size or improve chunking strategy
   ```

---

## Implementation Summary

```python
# Quick implementation guide

# Step 1: Simple start
chunks = recursive_chunk(text, max_chunk_size=512)

# Step 2: Add overlap if needed
chunks = overlapping_chunk(text, chunk_size=512, overlap=50)

# Step 3: Preserve metadata
chunks_with_meta = [
    {'text': chunk, 'source': doc_source}
    for chunk in chunks
]

# Step 4: Monitor and optimize
evaluate_chunking_strategy(chunks, test_queries)

# Step 5: Upgrade if needed
chunks = semantic_chunk(text, embedding_model)
```

