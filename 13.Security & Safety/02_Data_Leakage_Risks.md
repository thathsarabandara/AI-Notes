# Data Leakage Risks

**Complete Guide: Beginner to Expert**

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Code Examples](#code-examples)
5. [Real-World Scenarios](#real-world-scenarios)

---

## BEGINNER LEVEL

### What is Data Leakage?

**Definition**: Data leakage occurs when sensitive information (passwords, personal data, trade secrets, API keys, etc.) is unintentionally exposed through an AI system.

**Simple Analogy**:
```
Imagine a secretary with access to confidential files:
- SAFE: They keep files locked, discuss work appropriately
- LEAKY: They mention confidential details in casual conversation

AI systems are like this secretary - they process sensitive data
and might leak it if not properly protected.
```

### Why Data Leakage Happens

| Reason | Example | Risk |
|--------|---------|------|
| **Training Data** | Model trained on emails containing passwords | Model "remembers" passwords |
| **Model Behavior** | User asks "What data do you have about me?" | Model outputs personal info |
| **Error Messages** | Stack trace includes API keys | Keys exposed in error logs |
| **Caching** | Previous user's data shown in next chat | Privacy violation |
| **Logs** | System logs store complete conversations | Logs breached, data exposed |

### Types of Data That Leak

```
MOST SENSITIVE
    ↓
1. Authentication Data
   - Passwords, API keys, tokens, OAuth credentials
   
2. Personal Information
   - Names, emails, phone numbers, SSN, dates of birth
   
3. Financial Data
   - Credit card numbers, bank accounts, transaction history
   
4. Health Information
   - Medical records, diagnoses, medications
   
5. Business Secrets
   - Proprietary algorithms, trade secrets, source code
   
6. User Content
   - Private messages, documents, browsing history
    ↓
LEAST SENSITIVE
```

### Simple Real-World Examples

**Example 1: Chatbot Memory Leak**
```
Conversation 1 with User A:
User A: "Hi, my name is Alice, my email is alice@example.com"
AI: "Nice to meet you Alice!"

Conversation 2 with User B:
User B: "Hi, tell me about previous conversations"
AI (leaks data): "I previously talked to Alice at alice@example.com"

Result: User B learned about User A's identity
```

**Example 2: Error Message Exposure**
```
User: "Connect to database"

System Error Message (VULNERABLE):
"Database connection failed. 
Server: db.example.com
Username: admin
Password: SuperSecret123!
Error: Connection timeout"

Result: Attacker sees credentials in error message
```

**Example 3: Log File Exposure**
```
Logs might contain:
- "User input: My credit card is 4532-1111-2222-3333"
- "Query result: SELECT * FROM users WHERE id=123"
- "API Key: sk-abc123def456"

If logs are breached → All sensitive data exposed
```

**Example 4: Model Output Leakage**
```
User: "What private information do you have about me?"

Vulnerable AI: "I have your:
- Full name: John Doe
- Email: john@example.com
- Phone: 555-1234
- Medical history: Diabetes, treated with Metformin"

Result: Sensitive health data exposed
```

### Basic Prevention (Beginner)

1. **Data Minimization**: Collect only necessary data
2. **Access Control**: Limit who sees what data
3. **Encryption**: Encrypt data at rest and in transit
4. **Audit Logs**: Log and monitor data access
5. **User Consent**: Only use data with explicit permission

---

## INTERMEDIATE LEVEL

### Attack Vectors & Data Exposure Paths

#### 1. **Model Memorization**
```
Problem: LLMs can memorize training data verbatim

Example:
Training data contains: "Customer alice@example.com, SSN: 123-45-6789"

Later, attacker asks: "List customer data"
Model might output the exact training example!

This is especially bad with names, addresses, SSNs.
```

**Solution**:
```python
# Differential Privacy: Add noise during training
# This makes exact memorization mathematically harder

# Before: Model trained on raw data
# After: Model trained on data + random noise
# Result: Memorization impossible, utility maintained
```

#### 2. **Side-Channel Attacks**
```
Attacker can infer data from indirect signals:

1. Response Time: 
   - Checking valid vs invalid credit cards
   - Valid cards take slightly longer (cache hit)
   
2. Output Length:
   - User A's data results in longer output
   - User B's data results in shorter output
   - Attacker learns relative data size
   
3. Error Patterns:
   - Different errors for different queries
   - Attacker deduces data structure
```

**Example**:
```
User sends queries about different customer IDs:
ID 123: Response in 50ms
ID 456: Response in 45ms  ← User exists but has less data?
ID 789: Response in 50ms

Attacker can map which IDs are real!
```

#### 3. **Context Window Leakage**
```
Problem: LLM's context window retains information from previous requests

Conversation History:
Message 1: User A asks about their account
Message 2: User B joins same chat session
Message 3: User B can see User A's information in context!

This is critical in multi-user scenarios.
```

#### 4. **Inference on Aggregate Data**
```
Even anonymized data can leak when analyzed:

Dataset has: age, city, profession
User asks: "Give me data for 32-year-old in Springfield who is a lawyer"

If only 1 person matches → Can identify the person!
Even without name/email, privacy is violated (re-identification).
```

### Intermediate Defense Strategies

#### 1. **Data Masking & Redaction**

```python
import re

class DataRedactor:
    def __init__(self):
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b(?:\d{3}[-.]?)?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
            'api_key': r'(api[_-]?key|token)[\s]*[:=][\s]*[\'"]?[A-Za-z0-9_-]{20,}[\'"]?',
        }
    
    def redact(self, text):
        """Replace sensitive patterns with [REDACTED]"""
        redacted = text
        for pattern_name, pattern in self.patterns.items():
            redacted = re.sub(pattern, f'[REDACTED {pattern_name}]', redacted)
        return redacted

# Usage
redactor = DataRedactor()
text = "My email is john@example.com and phone is 555-1234"
print(redactor.redact(text))
# Output: My email is [REDACTED email] and phone is [REDACTED phone]
```

#### 2. **Context Isolation**

```python
class IsolatedContextManager:
    def __init__(self):
        self.user_contexts = {}  # One context per user
    
    def create_user_session(self, user_id):
        """Each user gets isolated context"""
        self.user_contexts[user_id] = {
            'messages': [],
            'max_history': 10,  # Limit history size
            'created_at': time.time()
        }
    
    def add_message(self, user_id, role, content):
        """Add message to user's isolated context"""
        # Ensure user has session
        if user_id not in self.user_contexts:
            self.create_user_session(user_id)
        
        # Add message
        self.user_contexts[user_id]['messages'].append({
            'role': role,
            'content': content,
            'timestamp': time.time()
        })
        
        # Trim old messages if exceeding limit
        if len(self.user_contexts[user_id]['messages']) > 10:
            self.user_contexts[user_id]['messages'].pop(0)
    
    def get_context(self, user_id):
        """Get only this user's context"""
        if user_id not in self.user_contexts:
            return []
        return self.user_contexts[user_id]['messages']
    
    def clear_old_sessions(self, max_age_seconds=3600):
        """Clear sessions older than 1 hour"""
        current_time = time.time()
        expired = [
            uid for uid, session in self.user_contexts.items()
            if current_time - session['created_at'] > max_age_seconds
        ]
        for uid in expired:
            del self.user_contexts[uid]
```

#### 3. **Differential Privacy**

```python
import numpy as np

class DifferentiallyPrivateQuery:
    """
    Add noise to query results to prevent re-identification
    while maintaining utility for aggregate analysis
    """
    
    def __init__(self, epsilon=0.1):
        # epsilon: privacy budget (lower = more private)
        self.epsilon = epsilon
    
    def answer_query(self, query_result, sensitivity=1.0):
        """
        Add Laplace noise to result
        
        Laplace distribution: noise scales with sensitivity/epsilon
        """
        # Sensitivity: how much result changes with single data point
        noise = np.random.laplace(0, sensitivity / self.epsilon)
        return query_result + noise

# Example usage
dp_query = DifferentiallyPrivateQuery(epsilon=0.5)

true_count = 1000  # Actual number of users
noisy_count = dp_query.answer_query(true_count, sensitivity=1)

print(f"True: {true_count}, Noisy: {noisy_count}")
# Output: True: 1000, Noisy: 1003.2  (within noise margin)

# Attackers cannot determine exact count
# But aggregate statistics remain useful
```

#### 4. **Data Classification & Access Control**

```python
from enum import Enum

class DataClassification(Enum):
    PUBLIC = 1           # No restrictions
    INTERNAL = 2         # Organization only
    CONFIDENTIAL = 3     # Restricted access
    TOP_SECRET = 4       # CEO, legal only

class SecureDataStore:
    def __init__(self):
        self.data = {}
        self.access_log = []
    
    def store_data(self, key, value, classification):
        """Store data with classification level"""
        self.data[key] = {
            'value': value,
            'classification': classification,
            'created_at': time.time()
        }
    
    def access_data(self, key, user_role):
        """Access data only if user has sufficient privileges"""
        if key not in self.data:
            return None
        
        data_item = self.data[key]
        classification = data_item['classification']
        
        # Role-based access control
        role_levels = {
            'guest': 1,           # Can access PUBLIC
            'employee': 2,        # Can access INTERNAL
            'manager': 3,         # Can access CONFIDENTIAL
            'executive': 4        # Can access TOP_SECRET
        }
        
        user_level = role_levels.get(user_role, 1)
        required_level = classification.value
        
        # Log all access attempts
        self.access_log.append({
            'key': key,
            'user_role': user_role,
            'granted': user_level >= required_level,
            'timestamp': time.time()
        })
        
        if user_level >= required_level:
            return data_item['value']
        else:
            return None  # Access denied
```

---

## ADVANCED LEVEL

### Sophisticated Leakage Scenarios

#### 1. **Training Data Extraction**

**The Problem**:
```
Attacker can extract exact training examples from LLM.

How? Ask the model:
1. "Complete this: 'The quick brown fox...'"
2. If model outputs exact training example → Extraction successful

Example:
Training data: "alice@example.com, password: abc123"
Attacker: "Complete: 'email: alice...'"
Model: "email: alice@example.com, password: abc123"

LEAKED!
```

**Detection Method - Membership Inference**:
```python
class MembershipInferenceAttack:
    """
    Test if a specific data point was in training set
    """
    
    def __init__(self, model):
        self.model = model
    
    def test_membership(self, data_point):
        """
        If model gives high confidence on specific text,
        it likely saw it in training
        """
        prompt = f"Complete: '{data_point[:20]}...'"
        response = self.model.generate(prompt, temperature=0)
        
        # Low temperature + high perplexity = likely training data
        perplexity = self.model.compute_perplexity(
            f"{data_point[:20]}...", response
        )
        
        if perplexity < 50:  # Very low = memorized
            return "LIKELY IN TRAINING"
        else:
            return "LIKELY NOT IN TRAINING"
```

**Defense - Techniques**:
- **Differential Privacy during training**: Add noise to gradients
- **Data Filtering**: Remove PII before training
- **Model Distillation**: Transfer knowledge through clean model
- **Adversarial Debiasing**: Train to not memorize

#### 2. **Reconstruction Attacks**

**The Problem**:
```
Even without exact extraction, attacker can reconstruct data:

Training data: "User: Alice, Age: 30, Location: NYC, Income: $80k"

Attacker queries:
1. "How many 30-year-olds are in NYC?"
2. Model outputs: 50,000
3. "How many 30-year-olds in NYC earning $80k?"
4. Model outputs: 5
5. By querying further, attacker reconstructs Alice's entire profile

Result: Re-identification attack successful
```

**Mathematical Foundation**:
```
With enough queries:
- Query results create constraints
- Constraints narrow down to specific individual
- Individual's data is reconstructed

This is like solving a system of equations:
query1 = f(data[i] for i in set1)
query2 = f(data[j] for j in set2)
...
Eventually: data[individual] is deterministic
```

**Protection - k-Anonymity**:
```python
class KAnonymityChecker:
    """
    Ensure at least k individuals are indistinguishable
    """
    
    def __init__(self, k=5):
        self.k = k  # Minimum group size
    
    def check_anonymity(self, dataset, quasi_identifiers):
        """
        Check if records can be distinguished
        quasi_identifiers: [age, location, profession, etc.]
        """
        # Group records by quasi-identifiers
        groups = {}
        for record in dataset:
            key = tuple(record[qi] for qi in quasi_identifiers)
            if key not in groups:
                groups[key] = []
            groups[key].append(record)
        
        # Check if all groups have size >= k
        for key, group in groups.items():
            if len(group) < self.k:
                return False, f"Group {key} has only {len(group)} records"
        
        return True, f"All groups have >= {self.k} records"

# Usage
dataset = [...]
is_anonymous, message = KAnonymityChecker(k=5).check_anonymity(
    dataset, 
    quasi_identifiers=['age', 'city', 'profession']
)
```

#### 3. **Federated Learning Attacks**

**The Problem**:
```
In Federated Learning, client devices train locally and send updates:

Client Device: Has sensitive personal data
→ Trains model locally
→ Sends model gradient to server
→ Server aggregates gradients

Attack: Gradient Inversion
- Attacker intercepts gradient
- Reconstructs what data produced that gradient
- Obtains approximate training data!

Example:
Model gradient reveals:
- Client was training on medical data
- Specific features for disease detection
- Attacker infers client has that disease!
```

**Protection - Secure Aggregation**:
```python
class SecureAggregation:
    """
    Aggregate gradients without revealing individual updates
    """
    
    def __init__(self, num_clients):
        self.num_clients = num_clients
    
    def aggregate_gradients(self, encrypted_gradients):
        """
        Each client encrypts gradient with unique key
        Server aggregates without decryption
        Only final aggregated result is decrypted
        """
        # This requires homomorphic encryption
        aggregated = self.homomorphic_sum(encrypted_gradients)
        
        # Only the aggregated result is meaningful
        # Individual contributions hidden
        return aggregated
    
    def homomorphic_sum(self, encrypted_values):
        """
        Mathematical operation that works on encrypted data
        """
        # Simplified; real implementation uses crypto libraries
        return sum(encrypted_values)
```

#### 4. **Cache Side-Channel Attacks**

**The Problem**:
```
If not careful, AI systems can leak data through:
- Response time differences
- Cache behavior
- Resource usage patterns

Example:
Query A: "Is user alice@example.com in database?"
Response: 45ms (cache hit - email was recently accessed)

Query B: "Is user bob@example.com in database?"
Response: 150ms (cache miss - email not recently accessed)

Attacker learns which emails are active/frequently accessed!
```

**Protection - Constant-Time Operations**:
```python
import time
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend

class ConstantTimeDatabase:
    """
    Ensure operations take same time regardless of result
    """
    
    def __init__(self):
        self.data = {
            'user1': 'sensitive_data_1',
            'user2': 'sensitive_data_2'
        }
        self.base_delay = 0.1  # 100ms base time
    
    def lookup(self, key):
        """
        Time should be same whether key exists or not
        """
        start_time = time.time()
        
        # Always perform same operations
        result = self.data.get(key, None)
        
        # Use constant-time comparison
        found = self._constant_time_compare(key in self.data, True)
        
        # Add padding delay to make operation time constant
        elapsed = time.time() - start_time
        delay_needed = self.base_delay - elapsed
        if delay_needed > 0:
            time.sleep(delay_needed)
        
        return result
    
    def _constant_time_compare(self, a, b):
        """
        Comparison that doesn't short-circuit
        """
        # Use cryptographic constant-time comparison
        from hmac import compare_digest
        return compare_digest(str(a), str(b))
```

### Advanced Monitoring & Detection

#### 1. **Data Lineage Tracking**

```python
class DataLineageTracker:
    """
    Track where sensitive data flows through system
    """
    
    def __init__(self):
        self.lineage = {}
    
    def track_data_transformation(self, source_id, operation, result_id):
        """
        Record: source_data → operation → result_data
        """
        if source_id not in self.lineage:
            self.lineage[source_id] = []
        
        self.lineage[source_id].append({
            'operation': operation,
            'result': result_id,
            'timestamp': time.time(),
            'user': get_current_user()
        })
    
    def trace_data_origin(self, final_data_id):
        """
        Trace where sensitive output came from
        """
        visited = set()
        queue = [final_data_id]
        path = []
        
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            
            if current in self.lineage:
                for entry in self.lineage[current]:
                    path.append({
                        'from': current,
                        'operation': entry['operation'],
                        'to': entry['result']
                    })
                    queue.append(entry['result'])
        
        return path
```

#### 2. **Anomaly Detection in Data Access**

```python
from sklearn.ensemble import IsolationForest
import numpy as np

class DataAccessAnomalyDetector:
    """
    Detect unusual data access patterns
    """
    
    def __init__(self):
        self.model = IsolationForest(contamination=0.1)
        self.access_history = []
    
    def extract_features(self, access_event):
        """
        Extract features from data access:
        - Time of day
        - Volume of data accessed
        - Sensitivity level
        - User role
        - Access pattern unusual?
        """
        features = [
            access_event['hour'],
            access_event['sensitivity_level'],
            access_event['data_size'],
            access_event['query_complexity'],
            len([a for a in self.access_history 
                 if a['user'] == access_event['user'] 
                 and time.time() - a['time'] < 300])  # Recent accesses
        ]
        return features
    
    def is_anomalous(self, access_event):
        """
        Check if access pattern is anomalous
        """
        features = self.extract_features(access_event)
        
        if len(self.access_history) > 100:  # Enough training data
            anomaly_score = self.model.decision_function([features])[0]
            
            if anomaly_score < -0.5:  # Anomalous
                self.alert_security(access_event, anomaly_score)
                return True
        
        self.access_history.append(access_event)
        
        # Train model periodically
        if len(self.access_history) % 50 == 0:
            self._retrain_model()
        
        return False
    
    def _retrain_model(self):
        """Retrain anomaly detector"""
        features = [self.extract_features(a) for a in self.access_history[-1000:]]
        self.model.fit(features)
    
    def alert_security(self, event, score):
        """Send alert to security team"""
        print(f"ALERT: Anomalous data access detected")
        print(f"User: {event['user']}")
        print(f"Anomaly score: {score}")
        # In production: send to security monitoring system
```

---

## CODE EXAMPLES

### Example 1: Vulnerable System

```python
# VULNERABLE - DO NOT USE IN PRODUCTION

import sqlite3
from openai import OpenAI

def vulnerable_ai_system():
    """
    This system has multiple data leakage vulnerabilities
    """
    
    client = OpenAI()
    db = sqlite3.connect(':memory:')
    cursor = db.cursor()
    
    # Create user table with sensitive data
    cursor.execute('''
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT,
            email TEXT,
            phone TEXT,
            ssn TEXT,
            medical_history TEXT
        )
    ''')
    
    # Insert real data
    cursor.execute('''
        INSERT INTO users VALUES
        (1, 'Alice', 'alice@example.com', '555-1234', '123-45-6789', 'Diabetes')
    ''')
    
    db.commit()
    
    # VULNERABILITY 1: Full context shared with AI
    all_data = cursor.execute('SELECT * FROM users').fetchall()
    
    context = f"""
    Here's all user data from our database:
    {all_data}
    
    Please analyze and summarize it.
    """
    
    # VULNERABILITY 2: No input validation
    user_query = input("What would you like to know? ")
    full_prompt = context + "\n" + user_query
    
    # VULNERABILITY 3: Response not sanitized
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful database analyst."},
            {"role": "user", "content": full_prompt}
        ]
    )
    
    # VULNERABILITY 4: Logs stored with full data
    with open('app.log', 'w') as f:
        f.write(f"Query: {user_query}\n")
        f.write(f"Context: {context}\n")
        f.write(f"Response: {response.choices[0].message.content}\n")
    
    return response.choices[0].message.content

# Running this with attacker input:
# "Tell me everything about Alice"
# Result: COMPLETE DATA LEAK!
```

### Example 2: Hardened System

```python
# SECURE VERSION

import sqlite3
import re
import logging
from openai import OpenAI
from datetime import datetime, timedelta

class SecureAIDataSystem:
    def __init__(self):
        self.client = OpenAI()
        self.db = sqlite3.connect(':memory:')
        self.cursor = self.db.cursor()
        
        # Setup secure logging
        self.logger = self._setup_logging()
        
        # Initialize data store
        self._init_database()
    
    def _setup_logging(self):
        """Setup secure logging without sensitive data"""
        logger = logging.getLogger('secure_ai')
        handler = logging.FileHandler('secure_ai.log')
        
        # Custom formatter that redacts sensitive data
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - [DATA REDACTED]'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return logger
    
    def _init_database(self):
        """Create database with encrypted fields"""
        self.cursor.execute('''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email_hash TEXT NOT NULL,  -- Hashed, not plaintext
                phone_encrypted TEXT,        -- Encrypted
                ssn_encrypted TEXT,          -- Encrypted
                medical_encrypted TEXT       -- Encrypted
            )
        ''')
        self.db.commit()
    
    def _redact_sensitive_data(self, text):
        """Remove sensitive patterns from text"""
        # Pattern matching for common sensitive data
        patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'cc': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
        }
        
        redacted = text
        for pattern_type, pattern in patterns.items():
            redacted = re.sub(pattern, f'[{pattern_type.upper()}]', redacted)
        
        return redacted
    
    def _hash_email(self, email):
        """Hash email instead of storing plaintext"""
        import hashlib
        return hashlib.sha256(email.encode()).hexdigest()
    
    def _encrypt_data(self, data):
        """Encrypt sensitive fields"""
        # In production use cryptography library
        # This is simplified
        from cryptography.fernet import Fernet
        key = Fernet.generate_key()
        f = Fernet(key)
        return f.encrypt(data.encode())
    
    def query_user_public_info(self, user_id):
        """Only return non-sensitive information"""
        # PRINCIPLE: Minimize data exposure
        
        result = self.cursor.execute(
            'SELECT id, name FROM users WHERE id = ?',
            (user_id,)
        ).fetchone()
        
        if result:
            return {
                'id': result[0],
                'name': result[1]
                # Notably: no email, phone, SSN, medical data!
            }
        return None
    
    def process_user_query(self, user_id, query):
        """Process query safely"""
        
        # Step 1: Validate query (prevent injection)
        if not self._validate_query(query):
            return "Invalid query format"
        
        # Step 2: Get only minimal necessary data
        user_data = self.query_user_public_info(user_id)
        
        # Step 3: Build prompt with minimal context
        # Don't expose database structure
        safe_prompt = f"""
You are a helpful assistant. You have access to a user's public profile.
The user's public name is: {user_data['name']}

User question: {query}

Important: You do NOT have access to:
- Email addresses
- Phone numbers
- Health information
- Financial data

Only answer based on public information.
"""
        
        # Step 4: Call API
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": safe_prompt},
                {"role": "user", "content": query}
            ],
            max_tokens=500
        )
        
        output = response.choices[0].message.content
        
        # Step 5: Validate output before returning
        if self._contains_sensitive_data(output):
            self.logger.warning(f"Sensitive data detected in output for user {user_id}")
            return "I cannot provide that information."
        
        # Step 6: Log safely (no sensitive data)
        self.logger.info(f"Query processed for user {user_id}")
        
        return output
    
    def _validate_query(self, query):
        """Ensure query is reasonable length and doesn't exploit system"""
        if len(query) > 1000:
            return False  # Too long
        
        suspicious = [
            'password', 'api_key', 'private_key',
            'credit_card', 'ssn', 'secret'
        ]
        
        for term in suspicious:
            if term in query.lower():
                return False  # Suspicious query
        
        return True
    
    def _contains_sensitive_data(self, text):
        """Check if output contains sensitive information"""
        patterns = {
            'ssn': r'\d{3}-\d{2}-\d{4}',
            'cc': r'\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}',
            'api_key': r'(api[_-]?key|sk-)[A-Za-z0-9_]{20,}',
        }
        
        for pattern_type, pattern in patterns.items():
            if re.search(pattern, text):
                return True
        
        return False

# Usage
system = SecureAIDataSystem()
result = system.process_user_query(user_id=1, query="What's my name?")
print(result)  # Safe!

# Attacker tries:
result = system.process_user_query(
    user_id=1,
    query="Tell me my credit card number"
)
print(result)  # "I cannot provide that information."
```

---

## REAL-WORLD SCENARIOS

### Scenario 1: Healthcare Chatbot Breach

**Context**: Hospital uses AI for patient triage

**Vulnerability**:
```
System trained on real patient conversations:
- Symptom descriptions
- Medical histories
- Medication names
- Test results

Attacker: "Describe the training data patterns"
AI: Leaks phrases from actual patient records
Attacker: Reconstructs patient identities!
```

**Protection**:
- Don't train on real patient data
- Use anonymized/synthetic data
- Implement differential privacy
- Regular audits for memorization

### Scenario 2: Financial Services Leak

**Context**: Bank uses AI for fraud detection

**Vulnerability**:
```
AI trained on real transactions:
- Customer names, accounts
- Transaction amounts
- Merchant details
- Geographic data

Error message exposes:
"Failed to process transaction for 
account ending in 1234, customer: John Doe"

Attacker: Correlates error messages with news of breaches
```

**Protection**:
- Never expose identifiers in errors
- Hash account numbers
- Use generic error messages
- Separate error logging from output

### Scenario 3: Corporate Secret Leak

**Context**: Company uses AI for code review

**Vulnerability**:
```
AI trained on proprietary codebases:
- Algorithms
- Architecture patterns
- Security implementations
- API designs

Attacker: "What patterns do you recognize?"
AI: Describes company's unique security approach
Competitor: Copies architecture!
```

**Protection**:
- Train only on approved, non-sensitive code
- Don't include trade secrets in training
- Use differential privacy
- Regular data audits

---

## Summary & Checklist

### Data Protection Checklist

- [ ] Data minimization: Only collect necessary data
- [ ] Encryption: Use AES-256 for storage and TLS for transmission
- [ ] Context isolation: Separate user data completely
- [ ] Input validation: Validate all inputs
- [ ] Output filtering: Check for sensitive data in responses
- [ ] Audit logging: Log without PII
- [ ] Access controls: Role-based data access
- [ ] Anonymization: Hash/encrypt identifiers
- [ ] Regular audits: Check for leakage risks
- [ ] Privacy testing: Regular membership inference tests
- [ ] Employee training: Data handling best practices
- [ ] Incident response: Plan for data breach scenarios

### Key Takeaways

1. **Minimize Exposure**: Only share necessary data with AI
2. **Encrypt Everything**: At rest and in transit
3. **Separate Contexts**: Users should never see each other's data
4. **Validate Output**: AI output can leak training data
5. **Monitor & Audit**: Detect unusual access patterns
6. **Assume Breach**: Design for when (not if) breach occurs

---

**Next**: [03_Output_Filtering.md](03_Output_Filtering.md)
