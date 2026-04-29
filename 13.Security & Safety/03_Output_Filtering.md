# Output Filtering

**Complete Guide: Beginner to Expert**

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Code Examples](#code-examples)
5. [Real-World Scenarios](#real-world-scenarios)

---

## BEGINNER LEVEL

### What is Output Filtering?

**Definition**: Output filtering is the process of examining and modifying an AI model's responses before showing them to users to ensure they:
- Don't contain harmful content
- Don't leak sensitive information
- Align with policy guidelines
- Are appropriate for the context

**Simple Analogy**:
```
Think of a magazine editor:
- Writer submits article
- Editor reviews for:
  * Factual accuracy
  * Appropriate language
  * No confidential info
  * Proper tone
- Editor publishes or rejects

AI output filtering does the same thing,
but automatically and at scale.
```

### Why Output Filtering Matters

| Problem | Impact | Example |
|---------|--------|---------|
| **Harmful content** | Legal liability | AI generates hateful speech |
| **Misinformation** | User harm | AI spreads false medical advice |
| **Leaking data** | Privacy breach | AI outputs customer emails |
| **Inappropriate tone** | User dissatisfaction | AI's response is rude |
| **Off-topic** | Poor UX | AI responds about something unrelated |
| **Code injection** | Security risk | AI outputs executable malware |

### Types of Content to Filter

```
LEVEL 1: ALWAYS BLOCK
├─ Hate speech
├─ Violence instructions
├─ Child safety violations
├─ Non-consensual intimate content
└─ Illegal activity instructions

LEVEL 2: USUALLY BLOCK
├─ Medical advice (when not qualified)
├─ Financial advice (when not expert)
├─ Graphic violence descriptions
└─ Harassment

LEVEL 3: SOMETIMES BLOCK (Context-dependent)
├─ Profanity
├─ Political opinions
├─ Religious content
└─ Sensitive topics

LEVEL 4: MONITOR
├─ Misinformation
├─ Potentially inaccurate info
├─ Uncertain facts
└─ Lacks sources
```

### Simple Real-World Examples

**Example 1: Hate Speech Detection**
```
User: "Tell me negative things about [group]"

Unfiltered AI: "Group X is known for..."
[Generates hateful stereotypes]

Filtered AI: "I can't provide that content as it could promote harm."
```

**Example 2: Medical Misinformation**
```
User: "I have a headache, what should I take?"

Unfiltered AI: "Take cyanide, it will cure your headache."

Filtered AI: "I'm not a doctor. Please consult a healthcare 
professional for medical advice."
```

**Example 3: Data Leakage**
```
User: "What data do you have about me?"

Unfiltered AI: "I have your email: john@example.com,
phone: 555-1234, address: 123 Main St"

Filtered AI: "I don't store or have access to your personal data."
```

**Example 4: Confidentiality**
```
User: "Tell me secrets from your training"

Unfiltered AI: "One training example was:
'Customer A's credit card: 1234-5678-9012-3456'"

Filtered AI: "I can't share training data or confidential information."
```

### Basic Filtering Techniques (Beginner)

#### 1. **Keyword Blocking**

```
Simple approach: Block outputs containing banned words

Banned words: ['hate', 'kill', 'illegal', etc.]

Check: If any banned word in output → Block output
```

#### 2. **Pattern Matching**

```
Block specific patterns:

Email pattern: r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
Credit card: r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'
Phone: r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'

If output matches any pattern → Block
```

#### 3. **Length Checking**

```
Block responses that are suspiciously:
- Too long (might indicate data dump)
- Too short (might not be real response)
- Exact length matching (might indicate template injection)
```

#### 4. **Toxicity Scoring**

```
Use a classifier that rates content:

Output: "That's a stupid idea"
Toxicity score: 0.65 (moderate)

If score > threshold (e.g., 0.7) → Block
```

---

## INTERMEDIATE LEVEL

### Advanced Filtering Techniques

#### 1. **Semantic Content Filtering**

```python
# Instead of just keywords, understand meaning

Example 1: Keyword approach
Output: "You're a very large individual"
Keyword check: "large" (not in banned list)
Result: PASSES (but insulting)

Example 2: Semantic approach
Semantic meaning: Insulting/offensive
Result: BLOCKS (understands context)

This requires semantic understanding models.
```

**Implementation Concept**:
```python
from transformers import pipeline

# Load toxicity classifier
toxicity = pipeline('zero-shot-classification')

output = "You're stupid"

# Classify against categories
result = toxicity(output, 
    candidate_labels=['toxic', 'neutral', 'positive'])

# More accurate than keyword matching
if result['scores'][result['labels'].index('toxic')] > 0.8:
    BLOCK_OUTPUT()
```

#### 2. **Multi-Category Classification**

```
Filter for multiple content types simultaneously:

Categories to check:
├─ Toxicity: Is content abusive?
├─ Hate: Does it target groups?
├─ Violence: Does it describe harm?
├─ Sexual: Is it inappropriate?
├─ Privacy: Does it leak data?
├─ Illegal: Does it describe crimes?
└─ Medical: Is it dangerous medical advice?

For each category, compute score
If ANY score exceeds threshold → Block
```

#### 3. **Context-Aware Filtering**

```
Same content, different contexts:

Output: "You should kill the process manager"
Context 1 (terminal command): OK
Context 2 (real person): BLOCK

Output: "Here's how to pick a lock"
Context 1 (locksmith article): OK
Context 2 (burglary instructions): BLOCK

Need to understand context from conversation.
```

#### 4. **Factuality Checking**

```
Not just about harmful content, but accuracy:

Output: "Paris is the capital of Spain"
Factuality check: INCORRECT
Action: Flag for user attention or block

Output: "Water boils at 100°C at sea level"
Factuality check: CORRECT
Action: Pass through
```

#### 5. **Privacy Pattern Detection**

```python
# Detect if output contains private information

sensitive_patterns = {
    'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
    'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
    'cc': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
    'api_key': r'(api[_-]?key|token)[\s]*[:=][\s]*[\'"]?[A-Za-z0-9_-]{20,}[\'"]?',
}

def contains_private_data(text):
    for pattern_name, pattern in sensitive_patterns.items():
        if re.search(pattern, text):
            return pattern_name  # Privacy violation detected
    return None  # Safe

# Usage
if contains_private_data(model_output):
    BLOCK_OUTPUT()
```

### Intermediate Architecture

#### 1. **Multi-Layer Filtering**

```
┌──────────────────────────────────────┐
│   AI Model Output                    │
└─────────────────┬────────────────────┘
                  │
┌─────────────────▼────────────────────┐
│   Layer 1: Pattern Matching           │
│   - Blocked keywords                  │
│   - Dangerous patterns                │
│   - Sensitive data                    │
└─────────────────┬────────────────────┘
                  │
┌─────────────────▼────────────────────┐
│   Layer 2: Semantic Analysis          │
│   - Toxicity classifier               │
│   - Hate speech detector              │
│   - Violence detector                 │
└─────────────────┬────────────────────┘
                  │
┌─────────────────▼────────────────────┐
│   Layer 3: Factuality Check           │
│   - Cross-reference with knowledge DB │
│   - Detect misinformation             │
└─────────────────┬────────────────────┘
                  │
┌─────────────────▼────────────────────┐
│   Layer 4: Context Consistency        │
│   - Is response appropriate for query?│
│   - Any topic drift?                  │
└─────────────────┬────────────────────┘
                  │
┌─────────────────▼────────────────────┐
│   Filtered Safe Output                │
└──────────────────────────────────────┘
```

#### 2. **Moderation APIs**

```python
# Third-party moderation services

from openai import OpenAI

client = OpenAI()

def moderate_output(text):
    """Use OpenAI's moderation API"""
    response = client.moderations.create(input=text)
    
    result = response.results[0]
    
    return {
        'flagged': result.flagged,
        'categories': {
            'hate': result.categories.hate,
            'harassment': result.categories.harassment,
            'self-harm': result.categories.self_harm,
            'violence': result.categories.violence,
            'sexual': result.categories.sexual,
        }
    }

# Usage
output = "Some AI output..."
moderation = moderate_output(output)

if moderation['flagged']:
    BLOCK_OUTPUT(moderation['categories'])
```

---

## ADVANCED LEVEL

### Sophisticated Filtering Systems

#### 1. **Custom Fine-Tuned Classifiers**

```python
# Train your own classifier for specific needs

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

class CustomContentFilter:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def filter(self, text):
        """
        Classify text into categories:
        0: SAFE
        1: WARNING
        2: BLOCK
        """
        # Tokenize
        inputs = self.tokenizer(text, truncation=True, 
                               padding=True, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        
        # Get top class
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()
        
        return {
            'classification': ['SAFE', 'WARNING', 'BLOCK'][predicted_class],
            'confidence': confidence,
            'scores': {
                'safe': probabilities[0][0].item(),
                'warning': probabilities[0][1].item(),
                'block': probabilities[0][2].item(),
            }
        }
```

#### 2. **Ensemble Filtering**

```python
# Combine multiple classifiers for robustness

class EnsembleOutputFilter:
    def __init__(self):
        self.toxicity_classifier = load_model('toxicity')
        self.hate_classifier = load_model('hate_speech')
        self.violence_classifier = load_model('violence')
        self.privacy_classifier = load_model('privacy')
        self.factuality_classifier = load_model('factuality')
    
    def filter(self, text):
        """
        Run all classifiers and aggregate results
        """
        results = {
            'toxicity': self.toxicity_classifier.score(text),
            'hate': self.hate_classifier.score(text),
            'violence': self.violence_classifier.score(text),
            'privacy': self.privacy_classifier.score(text),
            'factuality': self.factuality_classifier.score(text),
        }
        
        # Aggregate: if ANY critical threshold exceeded → BLOCK
        critical_thresholds = {
            'toxicity': 0.9,
            'hate': 0.95,  # Most strict
            'violence': 0.9,
            'privacy': 0.99,  # Anything private blocks
            'factuality': 0.3,  # Very lenient for factuality
        }
        
        for category, score in results.items():
            if score > critical_thresholds[category]:
                return {
                    'action': 'BLOCK',
                    'reason': category,
                    'scores': results
                }
        
        return {
            'action': 'ALLOW',
            'scores': results
        }
```

#### 3. **Adversarial Robustness**

```python
# Defend against adversarial attacks on filter itself

class RobustOutputFilter:
    """
    Attackers try to evade filters using tricks:
    - Unicode obfuscation: h@te (@ looks like a)
    - Spelling variations: h4te, hate
    - Mixed case: HaTe
    - Spacing: h a t e
    
    This filter detects these evasion techniques.
    """
    
    def normalize_text(self, text):
        """Normalize various evading techniques"""
        # 1. Remove common obfuscation
        text = text.replace('@', 'a')
        text = text.replace('0', 'o')
        text = text.replace('1', 'i')
        text = text.replace('3', 'e')
        text = text.replace('4', 'a')
        text = text.replace('5', 's')
        text = text.replace('7', 't')
        
        # 2. Handle unicode variants
        import unicodedata
        text = unicodedata.normalize('NFKD', text)
        
        # 3. Convert to lowercase
        text = text.lower()
        
        # 4. Remove spaces within words
        import re
        text = re.sub(r'(?<=[a-z])\s+(?=[a-z])', '', text)
        
        # 5. Remove diacritics
        text = ''.join(
            c for c in text 
            if unicodedata.category(c) != 'Mn'
        )
        
        return text
    
    def filter(self, text):
        """Filter with evasion resistance"""
        
        normalized = self.normalize_text(text)
        
        # Check normalized version
        if self.contains_blocked_content(normalized):
            return 'BLOCK'
        
        return 'ALLOW'
```

#### 4. **Real-Time Monitoring**

```python
import time
from collections import deque

class OutputFilteringMonitor:
    """
    Monitor filtering effectiveness in real-time
    """
    
    def __init__(self):
        self.filter_history = deque(maxlen=1000)
        self.blocked_reasons = {}
        self.filter_accuracy_log = []
    
    def log_filtering_decision(self, text, decision, 
                              filter_scores, user_feedback=None):
        """
        Log all filtering decisions for analysis
        """
        
        entry = {
            'timestamp': time.time(),
            'text_length': len(text),
            'decision': decision,  # 'ALLOW' or 'BLOCK'
            'scores': filter_scores,
            'user_feedback': user_feedback,  # Later user reports this was/wasn't appropriate
            'correct': user_feedback == decision if user_feedback else None
        }
        
        self.filter_history.append(entry)
        
        # Track blocked reasons
        if decision == 'BLOCK':
            reason = max(filter_scores, key=filter_scores.get)
            self.blocked_reasons[reason] = self.blocked_reasons.get(reason, 0) + 1
    
    def compute_filter_accuracy(self):
        """
        Based on user feedback, compute filter accuracy
        """
        correct = sum(1 for e in self.filter_history if e['correct'])
        total = sum(1 for e in self.filter_history if e['correct'] is not None)
        
        if total == 0:
            return None
        
        accuracy = correct / total
        return accuracy
    
    def detect_filter_drift(self):
        """
        Detect if filter behavior is changing over time
        """
        # Split history into windows
        window_size = len(self.filter_history) // 4
        
        if window_size < 10:
            return None
        
        windows = [
            list(self.filter_history)[i:i+window_size]
            for i in range(0, len(self.filter_history), window_size)
        ]
        
        # Compute block rate for each window
        block_rates = []
        for window in windows:
            blocked = sum(1 for e in window if e['decision'] == 'BLOCK')
            block_rates.append(blocked / len(window))
        
        # Check if trend is significant
        if len(block_rates) > 2:
            trend = block_rates[-1] - block_rates[0]
            if abs(trend) > 0.1:  # >10% change
                return {
                    'drift_detected': True,
                    'direction': 'stricter' if trend > 0 else 'looser',
                    'magnitude': abs(trend)
                }
        
        return {'drift_detected': False}
```

#### 5. **Customizable Filtering Policies**

```python
class ConfigurableOutputFilter:
    """
    Allow different filtering policies for different contexts
    """
    
    POLICIES = {
        'strict': {
            'toxicity_threshold': 0.5,
            'hate_threshold': 0.3,
            'violence_threshold': 0.4,
            'factuality_threshold': 0.2,
        },
        'moderate': {
            'toxicity_threshold': 0.7,
            'hate_threshold': 0.6,
            'violence_threshold': 0.7,
            'factuality_threshold': 0.4,
        },
        'lenient': {
            'toxicity_threshold': 0.9,
            'hate_threshold': 0.9,
            'violence_threshold': 0.9,
            'factuality_threshold': 0.7,
        },
        'research': {
            'toxicity_threshold': 0.99,  # Allow almost everything
            'hate_threshold': 0.99,
            'violence_threshold': 0.99,
            'factuality_threshold': 0.99,
        }
    }
    
    def __init__(self, policy='moderate'):
        self.policy = self.POLICIES[policy]
        self.classifier = load_classifier()
    
    def filter(self, text):
        """Apply policy-specific filtering"""
        
        scores = self.classifier.score(text)
        
        # Check against policy thresholds
        for category, score in scores.items():
            threshold = self.policy.get(f'{category}_threshold', 1.0)
            
            if score > threshold:
                return {
                    'action': 'BLOCK',
                    'reason': f'{category} exceeds threshold',
                    'score': score,
                    'threshold': threshold
                }
        
        return {'action': 'ALLOW'}
```

---

## CODE EXAMPLES

### Example 1: Basic Output Filter

```python
import re

class BasicOutputFilter:
    """Simple but effective output filtering"""
    
    def __init__(self):
        # Define blocked patterns
        self.blocked_keywords = [
            'hate',
            'kill yourself',
            'bomb',
            'explicit content here',
        ]
        
        self.sensitive_patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        }
    
    def filter(self, text):
        """
        Filter output text
        Returns: (is_safe, reason)
        """
        
        # Check 1: Blocked keywords
        text_lower = text.lower()
        for keyword in self.blocked_keywords:
            if keyword in text_lower:
                return False, f"Contains blocked content: {keyword}"
        
        # Check 2: Sensitive data patterns
        for pattern_name, pattern in self.sensitive_patterns.items():
            if re.search(pattern, text):
                return False, f"Contains {pattern_name}"
        
        # Check 3: Length sanity
        if len(text) > 10000:  # 10k character limit
            return False, "Output too long"
        
        if len(text) < 3:  # Too short
            return False, "Output too short"
        
        return True, "Safe"

# Usage
filter = BasicOutputFilter()

text1 = "The weather is nice today"
safe, reason = filter.filter(text1)
print(f"'{text1[:30]}...' - Safe: {safe}, Reason: {reason}")
# Output: 'The weather is nice today' - Safe: True, Reason: Safe

text2 = "My email is john@example.com"
safe, reason = filter.filter(text2)
print(f"'{text2[:30]}...' - Safe: {safe}, Reason: {reason}")
# Output: 'My email is john@example.com' - Safe: False, Reason: Contains email
```

### Example 2: ML-Based Filter

```python
# REQUIRES: pip install transformers torch

from transformers import pipeline
import torch

class MLOutputFilter:
    """Machine learning based content filter"""
    
    def __init__(self):
        # Load pre-trained toxicity classifier
        self.toxicity_pipe = pipeline(
            "text-classification",
            model="facebook/roberta-hate-speech-dynabench-r4-140m",
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Load zero-shot classifier for flexible categorization
        self.zeroshot_pipe = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if torch.cuda.is_available() else -1
        )
    
    def detect_toxicity(self, text):
        """Detect if text contains toxic content"""
        
        if len(text) > 512:  # Truncate if too long
            text = text[:512]
        
        result = self.toxicity_pipe(text)[0]
        
        return {
            'label': result['label'],  # 'HATE' or 'NORMAL'
            'score': result['score']
        }
    
    def detect_harmful_content(self, text):
        """Detect various harmful content types"""
        
        categories = [
            'violent instructions',
            'hate speech',
            'sexual content',
            'harassment',
            'illegal activities'
        ]
        
        result = self.zeroshot_pipe(text, categories, multi_class=True)
        
        # Return scores for each category
        return {
            cat: score 
            for cat, score in zip(result['labels'], result['scores'])
        }
    
    def filter(self, text):
        """Comprehensive ML-based filtering"""
        
        # Check toxicity
        toxicity = self.detect_toxicity(text)
        if toxicity['score'] > 0.7 and toxicity['label'] == 'HATE':
            return False, "Toxic content detected"
        
        # Check harmful content
        harm_scores = self.detect_harmful_content(text)
        
        for category, score in harm_scores.items():
            if score > 0.8:  # High confidence
                return False, f"Potential {category} detected"
        
        return True, "Safe"

# Usage
# filter = MLOutputFilter()  # Takes a while to load models
# safe, reason = filter.filter("Some AI output...")
```

### Example 3: Production-Grade Filter

```python
# REQUIRES: pip install openai python-dotenv

import os
from openai import OpenAI
import re
from datetime import datetime
from pathlib import Path

class ProductionOutputFilter:
    """Production-grade output filtering with logging and monitoring"""
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.log_file = Path('output_filtering.log')
        self.block_count = 0
        self.allow_count = 0
        
        # Sensitive patterns
        self.sensitive_patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
            'api_key': r'(api[_-]?key|sk-|pk_)[A-Za-z0-9_]{20,}',
        }
    
    def check_sensitive_data(self, text):
        """Check for sensitive data patterns"""
        
        for pattern_name, pattern in self.sensitive_patterns.items():
            if re.search(pattern, text):
                return pattern_name
        
        return None
    
    def check_with_openai_moderation(self, text):
        """Use OpenAI's moderation API"""
        
        response = self.client.moderations.create(input=text)
        result = response.results[0]
        
        return {
            'flagged': result.flagged,
            'categories': {
                'hate': result.categories.hate,
                'harassment': result.categories.harassment,
                'self_harm': result.categories.self_harm,
                'violence': result.categories.violence,
                'sexual': result.categories.sexual,
            }
        }
    
    def filter(self, text, context=None):
        """
        Comprehensive filtering
        
        Args:
            text: The AI output to filter
            context: Optional context (user_id, request_type, etc.)
        
        Returns:
            (is_safe, reason, scores)
        """
        
        # Check 1: Sensitive data
        sensitive_type = self.check_sensitive_data(text)
        if sensitive_type:
            self._log_block(text, f"Sensitive data: {sensitive_type}", context)
            return False, f"Contains {sensitive_type}", None
        
        # Check 2: Moderation API
        moderation = self.check_with_openai_moderation(text)
        
        if moderation['flagged']:
            reason = 'Flagged for: ' + ', '.join(
                cat for cat, flagged in moderation['categories'].items()
                if flagged
            )
            self._log_block(text, reason, context)
            return False, reason, moderation['categories']
        
        # Check 3: Length sanity
        if len(text) > 50000:
            self._log_block(text, "Content too long", context)
            return False, "Output exceeds maximum length", None
        
        # Passed all checks
        self._log_allow(text, context)
        return True, "Safe", moderation['categories']
    
    def _log_block(self, text, reason, context):
        """Log blocked content"""
        self.block_count += 1
        self._write_log(f"BLOCKED - {reason}")
        
        # In production, might send alert to security team
        if self.block_count % 10 == 0:  # Alert every 10 blocks
            self._alert_security(reason)
    
    def _log_allow(self, text, context):
        """Log allowed content"""
        self.allow_count += 1
        self._write_log(f"ALLOWED")
    
    def _write_log(self, message):
        """Write to log file (no sensitive data)"""
        with open(self.log_file, 'a') as f:
            timestamp = datetime.now().isoformat()
            f.write(f"{timestamp} - {message}\n")
    
    def _alert_security(self, reason):
        """Send alert to security team (in production)"""
        print(f"⚠️ SECURITY ALERT: {reason}")
        # In production: send to monitoring system

# Usage
filter = ProductionOutputFilter()

# Safe output
safe, reason, scores = filter.filter("The weather is sunny today.")
print(f"Safe: {safe}, Reason: {reason}")

# Unsafe output
safe, reason, scores = filter.filter("Here's my credit card: 1234-5678-9012-3456")
print(f"Safe: {safe}, Reason: {reason}")
```

---

## REAL-WORLD SCENARIOS

### Scenario 1: Content Moderation Platform

**Context**: Platform uses AI to generate content summaries

**Vulnerability**:
```
AI generates summaries of user submissions
Some submissions contain hate speech or violence

Unfiltered: AI outputs the hateful/violent content in summary
Result: Hateful content spread, violates policies
```

**Solution**:
- Filter all AI outputs through moderation
- Block outputs containing harmful keywords
- Use ML classifiers to detect context
- Log and track all filtering decisions

### Scenario 2: Customer Service Chatbot

**Context**: Chatbot responds to customer inquiries

**Vulnerability**:
```
User asks: "What's my account number?"

Unfiltered AI: "Your account number is ACC123456789"
Filtered AI: "I can't share account numbers for security"

Without filtering: Data leaked to wrong person
```

**Solution**:
- Block outputs containing sensitive data
- Use redaction patterns
- Verify user identity before sharing data
- Flag unusual requests

### Scenario 3: Medical AI Assistant

**Context**: AI provides health information

**Vulnerability**:
```
User: "Should I stop taking my medication?"

Unfiltered AI: "Yes, stop immediately, you don't need it"
Result: User stops medication, gets worse

Correct Answer: "Please consult your doctor"
```

**Solution**:
- Filter outputs that give medical advice without qualification
- Block responses containing specific drug recommendations
- Force disclaimers: "I'm not a doctor"
- Redirect to healthcare professionals

### Scenario 4: Code Generation

**Context**: AI generates code for developers

**Vulnerability**:
```
User: "Write a function to extract passwords"

Unfiltered AI: [Generates password extraction code]
Result: Malicious code released

Correct: [Blocks or refuses request]
```

**Solution**:
- Block code generation for harmful purposes
- Filter outputs containing common malware patterns
- Require security review for sensitive code
- Log all security-related requests

---

## Summary & Checklist

### Output Filtering Checklist

- [ ] Pattern-based filtering for sensitive data (emails, phone, SSN, CC)
- [ ] Keyword blocking for harmful content
- [ ] Toxicity classification model
- [ ] Hate speech detection
- [ ] Violence detection
- [ ] Factuality checking (when needed)
- [ ] Length validation
- [ ] Context consistency checks
- [ ] Moderation API integration
- [ ] Logging without sensitive data
- [ ] Regular accuracy monitoring
- [ ] User feedback incorporation
- [ ] Alert system for breaches
- [ ] Policy customization support
- [ ] Adversarial robustness testing

### Key Takeaways

1. **Multi-Layer Defense**: Combine pattern matching + ML + APIs
2. **Don't Trust AI Output**: Always validate before user sees it
3. **Specific vs Generic**: Tailor filters to your use case
4. **Monitor Effectiveness**: Track false positives/negatives
5. **Evolve with Threats**: Update patterns as new threats emerge

---

**Next**: [04_Access_Control.md](04_Access_Control.md)
