# Data Ingestion Pipelines - Complete Guide

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Real-World Examples](#real-world-examples)

---

## Beginner Level

### What is Data Ingestion?

Data ingestion is the process of collecting raw data from various sources and bringing it into your system for processing. Think of it as the "mouth" of your data pipeline.

**Simple Example:**
```
Data Sources → Ingestion Layer → Processing System
```

### Types of Data Sources

1. **APIs** - Web services that return data
2. **Databases** - Structured data from relational/NoSQL databases
3. **Files** - CSV, JSON, Parquet, XML files
4. **Streams** - Real-time data from sensors, logs, user events
5. **Web Scraping** - Extracting data from websites
6. **Sensors/IoT** - Real-world device measurements

### Basic Ingestion Pattern

```python
import requests
import json
from datetime import datetime

# Example 1: Fetching from REST API
def ingest_from_api(api_url):
    """Simple API data ingestion"""
    try:
        response = requests.get(api_url)
        response.raise_for_status()  # Raise error for bad status
        data = response.json()
        
        # Add metadata
        data['ingestion_timestamp'] = datetime.now().isoformat()
        data['source'] = api_url
        
        return data
    except requests.RequestException as e:
        print(f"Error fetching data: {e}")
        return None

# Example 2: Reading from CSV file
import csv

def ingest_from_csv(filepath):
    """Simple file-based ingestion"""
    rows = []
    try:
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                row['ingestion_timestamp'] = datetime.now().isoformat()
                rows.append(row)
        return rows
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return []
```

### Key Concepts

**Idempotency**: Ingesting the same data multiple times produces the same result
- Prevents duplicate processing
- Makes pipelines reliable

**Schema Validation**: Ensure incoming data matches expected format
```python
def validate_schema(data, expected_keys):
    """Check if data has required keys"""
    if not isinstance(data, dict):
        return False
    return all(key in data for key in expected_keys)
```

**Error Handling**: Gracefully handle failures
```python
def safe_ingest(source, retry_count=3):
    """Ingest with retry logic"""
    for attempt in range(retry_count):
        try:
            return ingest_from_api(source)
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            if attempt == retry_count - 1:
                raise  # Re-raise on final attempt
            time.sleep(2 ** attempt)  # Exponential backoff
```

---

## Intermediate Level

### Advanced Ingestion Patterns

#### 1. **Incremental Ingestion (Delta Ingestion)**

Only fetch data that's changed since last run:

```python
import json
from pathlib import Path
from datetime import datetime, timedelta

class IncrementalIngester:
    def __init__(self, state_file='ingestion_state.json'):
        self.state_file = state_file
        self.state = self.load_state()
    
    def load_state(self):
        """Load last ingestion state"""
        if Path(self.state_file).exists():
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {'last_ingestion': None}
    
    def save_state(self):
        """Save current ingestion state"""
        self.state['last_ingestion'] = datetime.now().isoformat()
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f)
    
    def ingest_changed_data(self, api_endpoint):
        """Only fetch data modified since last ingestion"""
        last_time = self.state.get('last_ingestion')
        
        params = {}
        if last_time:
            params['modified_since'] = last_time
        
        response = requests.get(api_endpoint, params=params)
        data = response.json()
        
        self.save_state()
        return data

# Usage
ingester = IncrementalIngester()
new_data = ingester.ingest_changed_data('https://api.example.com/data')
```

#### 2. **Batch Ingestion with Parallelization**

```python
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

class BatchIngester:
    def __init__(self, max_workers=4):
        self.max_workers = max_workers
    
    def ingest_urls_parallel(self, urls):
        """Fetch from multiple URLs in parallel"""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(requests.get, url) 
                for url in urls
            ]
            
            for future in futures:
                try:
                    response = future.result()
                    results.append(response.json())
                except Exception as e:
                    print(f"Error: {e}")
        
        return results
    
    def ingest_large_csv_chunked(self, filepath, chunksize=10000):
        """Read large CSV in chunks to save memory"""
        chunks = []
        for chunk in pd.read_csv(filepath, chunksize=chunksize):
            # Process each chunk
            chunks.append(chunk)
        
        return pd.concat(chunks, ignore_index=True)

# Usage
ingester = BatchIngester(max_workers=8)
urls = ['https://api.example.com/data/1', 'https://api.example.com/data/2']
data = ingester.ingest_urls_parallel(urls)
```

#### 3. **Connector Pattern for Multiple Sources**

```python
from abc import ABC, abstractmethod

class DataConnector(ABC):
    """Abstract base for data connectors"""
    
    @abstractmethod
    def connect(self):
        pass
    
    @abstractmethod
    def ingest(self):
        pass
    
    @abstractmethod
    def close(self):
        pass

class APIConnector(DataConnector):
    def __init__(self, base_url, headers=None):
        self.base_url = base_url
        self.headers = headers or {}
        self.session = None
    
    def connect(self):
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def ingest(self, endpoint, params=None):
        url = f"{self.base_url}/{endpoint}"
        response = self.session.get(url, params=params)
        return response.json()
    
    def close(self):
        if self.session:
            self.session.close()

class DatabaseConnector(DataConnector):
    def __init__(self, connection_string):
        self.connection_string = connection_string
        self.connection = None
    
    def connect(self):
        import sqlite3  # or psycopg2, pymongo, etc.
        self.connection = sqlite3.connect(self.connection_string)
    
    def ingest(self, query):
        cursor = self.connection.cursor()
        cursor.execute(query)
        return cursor.fetchall()
    
    def close(self):
        if self.connection:
            self.connection.close()

# Usage
api_connector = APIConnector('https://api.example.com')
api_connector.connect()
data = api_connector.ingest('users', {'limit': 100})
api_connector.close()
```

#### 4. **Retry Logic with Circuit Breaker**

```python
import time
from enum import Enum

class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered

class CircuitBreaker:
    def __init__(self, failure_threshold=5, recovery_timeout=60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.state = CircuitState.CLOSED
        self.last_failure_time = None
    
    def call(self, func, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self.on_success()
            return result
        except Exception as e:
            self.on_failure()
            raise
    
    def on_success(self):
        self.failure_count = 0
        self.state = CircuitState.CLOSED
    
    def on_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN

# Usage
breaker = CircuitBreaker(failure_threshold=3)

def fetch_data(url):
    return requests.get(url).json()

try:
    data = breaker.call(fetch_data, 'https://api.example.com/data')
except Exception as e:
    print(f"Failed to fetch: {e}")
```

---

## Advanced Level

### 1. **Streaming Ingestion with Kafka**

```python
from kafka import KafkaConsumer
import json
from datetime import datetime

class KafkaIngester:
    def __init__(self, bootstrap_servers=['localhost:9092']):
        self.consumer = KafkaConsumer(
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset='earliest',
            value_deserializer=lambda x: json.loads(x.decode('utf-8'))
        )
    
    def ingest_stream(self, topic, process_func=None):
        """Continuously ingest from Kafka topic"""
        self.consumer.subscribe([topic])
        
        for message in self.consumer:
            data = message.value
            data['ingestion_time'] = datetime.now().isoformat()
            
            if process_func:
                process_func(data)
            else:
                yield data
    
    def close(self):
        self.consumer.close()

# Usage
ingester = KafkaIngester()

def process_message(msg):
    print(f"Received: {msg}")
    # Store to database, transform, etc.

# ingester.ingest_stream('user-events', process_message)
```

### 2. **Schema Registry Pattern**

```python
import json
from jsonschema import validate, ValidationError

class SchemaRegistry:
    def __init__(self):
        self.schemas = {}
    
    def register_schema(self, name, schema_def):
        """Register a schema for a data type"""
        self.schemas[name] = schema_def
    
    def validate_data(self, data, schema_name):
        """Validate data against registered schema"""
        if schema_name not in self.schemas:
            raise ValueError(f"Schema '{schema_name}' not found")
        
        try:
            validate(instance=data, schema=self.schemas[schema_name])
            return True, None
        except ValidationError as e:
            return False, str(e)

# Usage
registry = SchemaRegistry()

user_schema = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "email": {"type": "string", "format": "email"},
        "age": {"type": "integer", "minimum": 0}
    },
    "required": ["id", "name", "email"]
}

registry.register_schema('user', user_schema)

# Validate incoming data
user_data = {"id": 1, "name": "John", "email": "john@example.com"}
is_valid, error = registry.validate_data(user_data, 'user')

if is_valid:
    print("Data is valid!")
else:
    print(f"Validation failed: {error}")
```

### 3. **Data Quality Metrics During Ingestion**

```python
from dataclasses import dataclass
from typing import Any, Dict

@dataclass
class IngestionMetrics:
    total_records: int
    valid_records: int
    invalid_records: int
    duplicates: int
    missing_fields: int
    errors: list
    
    @property
    def quality_score(self):
        """Calculate data quality percentage"""
        if self.total_records == 0:
            return 100
        return (self.valid_records / self.total_records) * 100

class QualityAwareIngester:
    def __init__(self):
        self.metrics = IngestionMetrics(
            total_records=0,
            valid_records=0,
            invalid_records=0,
            duplicates=0,
            missing_fields=0,
            errors=[]
        )
    
    def ingest_with_quality_check(self, data_list, required_fields):
        """Ingest data while tracking quality metrics"""
        seen_hashes = set()
        
        for record in data_list:
            self.metrics.total_records += 1
            
            # Check for required fields
            missing = [f for f in required_fields if f not in record]
            if missing:
                self.metrics.missing_fields += 1
                self.metrics.invalid_records += 1
                self.metrics.errors.append({
                    'record': record,
                    'error': f'Missing fields: {missing}'
                })
                continue
            
            # Check for duplicates
            record_hash = hash(json.dumps(record, sort_keys=True))
            if record_hash in seen_hashes:
                self.metrics.duplicates += 1
                continue
            seen_hashes.add(record_hash)
            
            self.metrics.valid_records += 1
        
        return self.metrics

# Usage
ingester = QualityAwareIngester()
data = [
    {"id": 1, "name": "John", "email": "john@example.com"},
    {"id": 2, "name": "Jane"},  # Missing email
    {"id": 1, "name": "John", "email": "john@example.com"},  # Duplicate
]

metrics = ingester.ingest_with_quality_check(data, ['id', 'name', 'email'])
print(f"Quality Score: {metrics.quality_score:.2f}%")
print(f"Metrics: {metrics}")
```

---

## Real-World Examples

### Example 1: Financial Data Ingestion Pipeline

```python
class FinancialDataPipeline:
    """Ingest stock market data from multiple exchanges"""
    
    def __init__(self):
        self.data_buffer = []
        self.batch_size = 100
    
    def ingest_stock_prices(self, symbols):
        """Fetch stock prices for multiple symbols"""
        for symbol in symbols:
            try:
                url = f"https://api.example.com/stock/{symbol}"
                response = requests.get(url, timeout=5)
                data = response.json()
                
                # Enrich data
                data['symbol'] = symbol
                data['fetch_time'] = datetime.now().isoformat()
                
                self.data_buffer.append(data)
                
                # Batch processing
                if len(self.data_buffer) >= self.batch_size:
                    self.process_batch()
            
            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
    
    def process_batch(self):
        """Process accumulated data"""
        # Save to database, transform, etc.
        print(f"Processing batch of {len(self.data_buffer)} records")
        self.data_buffer = []
```

### Example 2: IoT Sensor Data Ingestion

```python
class IoTDataPipeline:
    """Ingest real-time sensor data from IoT devices"""
    
    def __init__(self, mqtt_broker='localhost'):
        import paho.mqtt.client as mqtt
        self.client = mqtt.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.connect(mqtt_broker, 1883, 60)
    
    def on_connect(self, client, userdata, flags, rc):
        print(f"Connected with code {rc}")
        # Subscribe to sensor topics
        client.subscribe("sensors/+/data")
    
    def on_message(self, client, userdata, msg):
        """Process incoming sensor message"""
        try:
            data = json.loads(msg.payload.decode())
            data['timestamp'] = datetime.now().isoformat()
            data['topic'] = msg.topic
            
            # Process sensor data
            self.process_sensor_reading(data)
        except Exception as e:
            print(f"Error processing message: {e}")
    
    def process_sensor_reading(self, data):
        """Process individual sensor reading"""
        # Validate, transform, store
        print(f"Processed: {data}")
    
    def start(self):
        self.client.loop_forever()
```

---

## Key Takeaways

✅ **Best Practices:**
1. Always validate schema and data types
2. Implement retry logic with exponential backoff
3. Monitor ingestion metrics and quality
4. Keep audit trails of ingestion
5. Design for idempotency
6. Handle errors gracefully
7. Scale ingestion independently from processing

✅ **Common Pitfalls:**
- ❌ No error handling
- ❌ Ignoring duplicate data
- ❌ No monitoring or alerting
- ❌ Tight coupling between sources and processing
- ❌ Not tracking data provenance

---

## Next Steps

Move on to [02_Data_Cleaning_and_Validation.md](02_Data_Cleaning_and_Validation.md) to learn how to clean and prepare your ingested data.
