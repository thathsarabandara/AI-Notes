# 01. LLM Evaluation Methods - Complete Guide

## Table of Contents
1. [Fundamentals](#fundamentals)
2. [Automated Metrics](#automated-metrics)
3. [Semantic Similarity Metrics](#semantic-similarity-metrics)
4. [Custom Evaluation Functions](#custom-evaluation-functions)
5. [Metric Selection Guide](#metric-selection-guide)
6. [Implementation Examples](#implementation-examples)
7. [Common Pitfalls](#common-pitfalls)

---

## Fundamentals

### What is LLM Evaluation?
Evaluation is the process of **measuring how well an LLM performs** on specific tasks.

**Why it matters:**
- ✅ Detect degradation in model outputs
- ✅ Compare different models/prompts
- ✅ Track improvements over time
- ✅ Catch hallucinations before production
- ✅ Justify infrastructure costs

### Types of Evaluation

| Type | Definition | Best For |
|------|-----------|----------|
| **Automated** | Metric-based scoring | Quick feedback loops |
| **Semantic** | Meaning-based comparison | Context/nuance checking |
| **Human** | Expert review | Quality assurance |
| **Hybrid** | Combination of above | Production systems |

### The Evaluation Pipeline

```
Dataset → LLM → Output → Metrics → Score → Analysis → Decision
```

**Each step matters:**
1. **Dataset**: Quality of test cases determines validity
2. **LLM**: Which model/version/parameters
3. **Output**: Raw response from model
4. **Metrics**: Quantify performance
5. **Score**: Single number or multi-dimensional
6. **Analysis**: Interpret results
7. **Decision**: Update or rollback

---

## Automated Metrics

### 1. BLEU (Bilingual Evaluation Understudy)

**What it does**: Measures n-gram overlap between generated and reference text.

**Formula**:
$$BLEU = BP \times \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)$$

Where:
- $p_n$ = precision of n-grams
- $w_n$ = weights (usually 1/N)
- $BP$ = brevity penalty

**When to use:**
- ✅ Machine translation
- ✅ Text summarization
- ✅ Paraphrase generation
- ❌ NOT for conversational AI
- ❌ NOT for creative writing

**Pros & Cons:**
```
✅ Fast computation
✅ Language-agnostic
✅ Well-established baseline
❌ Doesn't capture meaning
❌ Penalizes synonyms
❌ Requires exact matches
```

**Code Example:**
```python
from nltk.translate.bleu_score import sentence_bleu

reference = ["the", "cat", "is", "on", "the", "mat"]
candidate = ["the", "cat", "is", "on", "mat"]

score = sentence_bleu([reference], candidate)
print(f"BLEU Score: {score:.4f}")  # ~0.7507
```

**Interpretation:**
- 0.9-1.0: Excellent match
- 0.7-0.8: Good match
- 0.5-0.6: Acceptable
- <0.5: Poor match

---

### 2. ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

**What it does**: Measures overlap between generated and reference summaries.

**Key Variants:**
- **ROUGE-N**: N-gram overlap
- **ROUGE-L**: Longest common subsequence
- **ROUGE-W**: Weighted LCS

**When to use:**
- ✅ Text summarization (PRIMARY)
- ✅ Abstractive generation
- ✅ Long-form text
- ❌ Short responses
- ❌ Question-answering

**Code Example:**
```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rougeL'], 
    use_stemmer=True
)

reference = "The quick brown fox jumps over the lazy dog"
candidate = "A fast brown fox jumped over a lazy dog"

scores = scorer.score(reference, candidate)
for metric, score in scores.items():
    print(f"{metric}: {score.fmeasure:.4f}")
```

**Output:**
```
rouge1: 0.6667  # 2/3 unigrams match
rougeL: 0.7500  # LCS recall
```

---

### 3. F1 Score (Precision + Recall)

**What it does**: Harmonic mean of precision and recall.

**Formula**:
$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Where:
- **Precision** = Correct predictions / All predictions
- **Recall** = Correct predictions / All ground truth

**When to use:**
- ✅ Classification tasks
- ✅ Named entity recognition
- ✅ Information extraction
- ✅ Question-answering (exact match)

**Code Example:**
```python
from sklearn.metrics import f1_score, precision_score, recall_score

y_true = [1, 1, 0, 1, 0, 1, 0, 0]
y_pred = [1, 1, 0, 0, 0, 1, 1, 0]

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Precision: {precision:.3f}")  # 2/3
print(f"Recall: {recall:.3f}")        # 2/3
print(f"F1: {f1:.3f}")                # 0.667
```

**Interpretation:**
- **High Precision, Low Recall**: Being too conservative
- **Low Precision, High Recall**: Too many false positives
- **Balanced F1**: Good balance

---

### 4. METEOR (Metric for Evaluation of Translation with Explicit ORdering)

**What it does**: Combines exact match, stemmed match, synonyms, and word order.

**When to use:**
- ✅ Machine translation
- ✅ Paraphrase generation
- ✅ Better than BLEU for synonyms
- ❌ Language-specific models

**Advantages over BLEU:**
```
BLEU:   "The cat" vs "A cat" = Poor match
METEOR: "The cat" vs "A cat" = Good match (synonyms)
```

---

## Semantic Similarity Metrics

### 1. Cosine Similarity

**What it does**: Measures angle between two vectors in embedding space.

**Formula**:
$$\text{cosine}(\vec{a}, \vec{b}) = \frac{\vec{a} \cdot \vec{b}}{|\vec{a}| \times |\vec{b}|}$$

**When to use:**
- ✅ Semantic equivalence checking
- ✅ Intent matching
- ✅ Query-document ranking
- ✅ General-purpose similarity

**Code Example:**
```python
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# Reference and candidate answers
reference = "The capital of France is Paris"
candidate = "Paris is the capital city of France"

# Get embeddings
ref_embedding = model.encode(reference)
cand_embedding = model.encode(candidate)

# Calculate similarity
similarity = cosine_similarity(
    [ref_embedding], 
    [cand_embedding]
)[0][0]

print(f"Semantic Similarity: {similarity:.4f}")  # ~0.95
```

**Interpretation:**
- 0.9-1.0: Very similar meaning
- 0.7-0.8: Similar content
- 0.5-0.6: Related but different
- <0.5: Dissimilar

**Advantages:**
```
✅ Captures semantic meaning
✅ Handles paraphrases
✅ Robust to word order
✅ Language-agnostic embeddings
```

---

### 2. BERTScore

**What it does**: Uses BERT embeddings to compute similarity between words in reference and candidate.

**Formula**:
$$\text{Recall} = \frac{1}{|x|} \sum_{x_i \in x} \max_{y_j \in y} \vec{x_i} \cdot \vec{y_j}$$

**When to use:**
- ✅ Neural text evaluation
- ✅ Better correlation with human judgment
- ✅ Handles synonyms well
- ✅ Adversarial examples

**Code Example:**
```python
from bert_score import score

reference = ["The capital of France is Paris"]
candidate = ["The Paris is capital of the France"]

P, R, F1 = score(
    candidate, 
    reference, 
    lang="en",
    model_type="bert-base-uncased"
)

print(f"Precision: {P.mean().item():.4f}")
print(f"Recall: {R.mean().item():.4f}")
print(f"F1: {F1.mean().item():.4f}")
```

**Advantages over BLEU:**
```
BLEU: Exact n-gram match required
BERTScore: Semantic match with embeddings
```

---

### 3. Perplexity

**What it does**: Measures how surprised a language model is by the generated text.

**Formula**:
$$\text{Perplexity} = 2^{-\frac{1}{N}\sum_{i=1}^{N} \log_2 p(w_i)}$$

**When to use:**
- ✅ Language quality assessment
- ✅ Fluency evaluation
- ✅ Comparing language models
- ❌ Semantic correctness

**Code Example:**
```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

text = "The quick brown fox jumps over the lazy dog"
encodings = tokenizer.encode(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(encodings, labels=encodings)
    loss = outputs.loss
    
perplexity = torch.exp(loss)
print(f"Perplexity: {perplexity:.4f}")
```

**Interpretation:**
- Lower = Better language quality
- Each unit represents "branching factor"
- Perplexity of 50 = model equally surprised by 50 tokens

---

## Custom Evaluation Functions

### 1. Exact Match (EM)

**Use case**: Question-answering systems

```python
def exact_match(reference: str, candidate: str) -> bool:
    """Binary exact match evaluation"""
    return reference.lower().strip() == candidate.lower().strip()

# Test
ref = "Paris"
cand = "paris"
print(exact_match(ref, cand))  # True
```

**Pros:**
- ✅ Simple and clear
- ✅ 100% precision

**Cons:**
- ❌ Too strict for paraphrases
- ❌ One word variation fails

---

### 2. Partial Match with Fuzzy Matching

**Use case**: Handling typos and minor variations

```python
from difflib import SequenceMatcher

def fuzzy_match(reference: str, candidate: str, threshold: float = 0.8) -> bool:
    """Fuzzy string matching with threshold"""
    ratio = SequenceMatcher(None, reference.lower(), candidate.lower()).ratio()
    return ratio >= threshold

# Test
print(fuzzy_match("Paris", "Pari"))           # True (0.89)
print(fuzzy_match("Paris", "London", 0.8))    # False (0.0)
```

---

### 3. Information Retrieval Metrics

**Use case**: Ranking and retrieval systems

```python
def mean_reciprocal_rank(rankings: list[list[bool]]) -> float:
    """
    MRR: Average of reciprocal ranks of first relevant item
    
    Args:
        rankings: List of [is_relevant, is_relevant, ...]
    """
    total_mrr = 0
    for ranking in rankings:
        for i, is_relevant in enumerate(ranking, 1):
            if is_relevant:
                total_mrr += 1 / i
                break
    return total_mrr / len(rankings)

# Example: Top-3 results for 2 queries
# Query 1: [relevant, not relevant, not relevant] → rank 1 → MRR = 1/1
# Query 2: [not relevant, not relevant, relevant] → rank 3 → MRR = 1/3
rankings = [
    [True, False, False],
    [False, False, True]
]
print(f"MRR: {mean_reciprocal_rank(rankings):.3f}")  # 0.667
```

---

### 4. Category-Specific Metrics

**Use case**: Specialized evaluation

```python
def sentiment_accuracy(gold_labels: list[str], predictions: list[str]) -> float:
    """Accuracy for sentiment classification"""
    correct = sum(g == p for g, p in zip(gold_labels, predictions))
    return correct / len(gold_labels)

def toxicity_precision(flagged_texts: list[str], actually_toxic: list[bool]) -> float:
    """Precision: Of flagged texts, how many are actually toxic?"""
    if not flagged_texts:
        return 0.0
    true_positives = sum(actually_toxic)
    return true_positives / len(flagged_texts)
```

---

### 5. Custom Business Metrics

**Use case**: Domain-specific requirements

```python
def customer_satisfaction_score(
    responses: list[str],
    keywords_positive: set[str],
    keywords_negative: set[str]
) -> float:
    """Score based on presence of positive/negative keywords"""
    scores = []
    for response in responses:
        response_lower = response.lower()
        pos_count = sum(1 for k in keywords_positive if k in response_lower)
        neg_count = sum(1 for k in keywords_negative if k in response_lower)
        score = (pos_count - neg_count) / (pos_count + neg_count + 1)
        scores.append(score)
    return sum(scores) / len(scores)

# Example
responses = [
    "Great product! Love it!",
    "Terrible quality, very disappointed"
]
keywords_pos = {"great", "love", "excellent"}
keywords_neg = {"terrible", "disappointed", "awful"}

score = customer_satisfaction_score(responses, keywords_pos, keywords_neg)
print(f"Satisfaction Score: {score:.3f}")
```

---

## Metric Selection Guide

### Task → Metric Mapping

| Task | Primary | Secondary | Tertiary |
|------|---------|-----------|----------|
| **Machine Translation** | BLEU | METEOR | BERTScore |
| **Summarization** | ROUGE-L | ROUGE-1 | BERTScore |
| **Q&A (Extraction)** | Exact Match | F1 | Partial Match |
| **Paraphrase** | Cosine Similarity | BERTScore | METEOR |
| **Sentiment** | Accuracy | F1 | Precision |
| **Named Entity Recognition** | F1 (token-level) | Precision | Recall |
| **Dialogue** | BLEU (weak) | BERTScore | Human Eval |
| **Creative Writing** | Human Eval | Cosine Sim | Perplexity |
| **Code Generation** | Exec. Match | CodeBLEU | Unit Tests |

---

### Decision Tree

```
START: Choose evaluation metric
│
├─ Is exact answer expected?
│  ├─ YES → Use Exact Match or F1
│  └─ NO → Continue
│
├─ Is word order important?
│  ├─ YES → Use ROUGE-L or BERTScore
│  └─ NO → Use Cosine Similarity
│
├─ Is semantic meaning priority?
│  ├─ YES → Use BERTScore or Cosine Sim
│  └─ NO → Use BLEU or ROUGE
│
├─ Do you need human correlation?
│  ├─ YES → Use BERTScore
│  └─ NO → Use any automated metric
│
└─ Computational budget?
   ├─ LIMITED → Use BLEU or Cosine Sim
   └─ GENEROUS → Use BERTScore or Human Eval
```

---

## Implementation Examples

### Complete Evaluation Framework

```python
from dataclasses import dataclass
from typing import Callable, Dict, List
from sklearn.metrics import f1_score, precision_score, recall_score

@dataclass
class EvaluationResult:
    metric_name: str
    score: float
    details: Dict = None

class LLMEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def register_metric(self, name: str, func: Callable):
        """Register custom metric"""
        self.metrics[name] = func
    
    def evaluate(
        self,
        references: List[str],
        candidates: List[str],
        metric_names: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate candidates against references using multiple metrics
        """
        results = {}
        
        for metric_name in metric_names:
            if metric_name not in self.metrics:
                raise ValueError(f"Unknown metric: {metric_name}")
            
            metric_func = self.metrics[metric_name]
            scores = [
                metric_func(ref, cand)
                for ref, cand in zip(references, candidates)
            ]
            results[metric_name] = {
                'mean': sum(scores) / len(scores),
                'min': min(scores),
                'max': max(scores),
                'scores': scores
            }
        
        return results

# Usage
evaluator = LLMEvaluator()

# Register metrics
from difflib import SequenceMatcher
evaluator.register_metric(
    'string_similarity',
    lambda ref, cand: SequenceMatcher(None, ref, cand).ratio()
)

# Evaluate
references = ["Paris is the capital of France", "Berlin is the capital of Germany"]
candidates = ["Paris is France's capital", "Berlin is Germany's capital"]

results = evaluator.evaluate(
    references,
    candidates,
    ['string_similarity']
)

for metric, scores in results.items():
    print(f"{metric}: {scores['mean']:.3f} (min: {scores['min']:.3f}, max: {scores['max']:.3f})")
```

---

## Common Pitfalls

### ❌ Pitfall 1: Using Only One Metric

**Problem:**
```python
# WRONG: Only BLEU score
bleu_score = calculate_bleu(reference, candidate)
if bleu_score > 0.8:
    print("Good!")
# BLEU can't detect semantic errors!
```

**Solution:**
```python
# RIGHT: Multiple metrics
from sentence_transformers import SentenceTransformer

evaluator = LLMEvaluator()
evaluator.register_metric('bleu', calculate_bleu)
evaluator.register_metric('semantic', calculate_semantic_sim)
evaluator.register_metric('rouge', calculate_rouge)

results = evaluator.evaluate(references, candidates, ['bleu', 'semantic', 'rouge'])
```

---

### ❌ Pitfall 2: Ignoring Class Imbalance

**Problem:**
```python
# Data: 99% correct, 1% errors
# Accuracy: 99% (misleading!)
accuracy = sum(correct) / len(data)  # Doesn't capture minority class
```

**Solution:**
```python
# Use F1 score for imbalanced data
f1 = f1_score(y_true, y_pred, average='weighted')
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
```

---

### ❌ Pitfall 3: Metric Saturation

**Problem:**
```python
# Model keeps improving on BLEU, but human judges notice no difference
# Metric is saturated—can't distinguish further improvements
```

**Solution:**
```python
# Switch to higher-ceiling metric
# BLEU → BERTScore → Human Evaluation
```

---

### ❌ Pitfall 4: Ignoring Correlation with Humans

**Problem:**
```python
# Metric says "Good!" but humans disagree
# Metric not validated against human judgment
```

**Solution:**
```python
# Calculate Spearman/Pearson correlation with human scores
from scipy.stats import spearmanr

metric_scores = [...]  # Your metric
human_scores = [...]   # Human ratings

correlation, p_value = spearmanr(metric_scores, human_scores)
print(f"Correlation: {correlation:.3f}, p-value: {p_value:.4f}")
# Good threshold: >0.7 correlation
```

---

## Summary

| Metric | When | Pros | Cons |
|--------|------|------|------|
| **BLEU** | Translation | Fast, simple | No semantics |
| **ROUGE** | Summarization | Well-established | N-gram focused |
| **F1** | Classification | Balanced metric | Requires labels |
| **BERTScore** | General | High human correlation | Slow |
| **Cosine Sim** | Semantic | Fast, flexible | Embedding dependent |
| **Perplexity** | Language quality | Language-specific | No task awareness |

**Key Takeaway**: Always combine metrics. No single metric is perfect for LLM evaluation.

---

**Next**: [02_Benchmarking_Outputs.md](02_Benchmarking_Outputs.md)
