# Real-Time vs Batch Processing - Complete Guide

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Real-World Examples](#real-world-examples)

---

## Beginner Level

### What is Batch Processing vs Real-Time?

**Batch Processing:** Process data in chunks at scheduled times
- Process 1000 records every hour
- Process all data at midnight
- Lower latency requirements, higher throughput

**Real-Time (Streaming):** Process data as it arrives
- Process each event immediately
- Low latency requirements (milliseconds)
- Handle data continuously

### Comparison Table

| Aspect | Batch Processing | Real-Time Processing |
|--------|------------------|----------------------|
| **Latency** | Minutes to hours | Milliseconds |
| **Throughput** | Very high | Medium to high |
| **Cost** | Lower (efficient) | Higher (always running) |
| **Complexity** | Lower | Higher |
| **Use Case** | Reports, ML training | Live dashboards, alerts |
| **Storage** | Database, data warehouse | Streaming platform |
| **Example** | Daily sales report | Stock price updates |

### Simple Batch Processing

```python
import pandas as pd
from datetime import datetime
import time

class BatchProcessor:
    """Simple batch processing system"""
    
    def __init__(self, batch_size=100):
        self.batch_size = batch_size
        self.data_buffer = []
    
    def add_data(self, record):
        """Add record to buffer"""
        self.data_buffer.append(record)
        
        # Process when batch is full
        if len(self.data_buffer) >= self.batch_size:
            self.process_batch()
    
    def process_batch(self):
        """Process accumulated data"""
        if not self.data_buffer:
            return
        
        df = pd.DataFrame(self.data_buffer)
        print(f"Processing batch of {len(df)} records at {datetime.now()}")
        
        # Example: Calculate statistics
        result = {
            'timestamp': datetime.now(),
            'batch_size': len(df),
            'avg_value': df['value'].mean() if 'value' in df.columns else None
        }
        
        print(f"Result: {result}")
        self.data_buffer = []

# Usage
processor = BatchProcessor(batch_size=3)
for i in range(10):
    processor.add_data({'id': i, 'value': i * 10})

# Process remaining data
if processor.data_buffer:
    processor.process_batch()
```

### Simple Real-Time Processing

```python
import threading
import queue
from datetime import datetime

class RealtimeProcessor:
    """Simple real-time processing system"""
    
    def __init__(self):
        self.queue = queue.Queue()
        self.running = False
    
    def add_data(self, record):
        """Add record to queue for processing"""
        self.queue.put(record)
    
    def start(self):
        """Start processing thread"""
        self.running = True
        processor_thread = threading.Thread(target=self._process_stream)
        processor_thread.daemon = True
        processor_thread.start()
    
    def _process_stream(self):
        """Continuously process incoming data"""
        while self.running:
            try:
                record = self.queue.get(timeout=1)
                
                # Process immediately
                print(f"Processing: {record} at {datetime.now()}")
                
                # Example: Check threshold
                if record.get('value', 0) > 50:
                    print(f"Alert! High value detected: {record['value']}")
                
                self.queue.task_done()
            
            except queue.Empty:
                continue
    
    def stop(self):
        """Stop processing"""
        self.running = False

# Usage
processor = RealtimeProcessor()
processor.start()

import time
for i in range(10):
    processor.add_data({'id': i, 'value': i * 15})
    time.sleep(0.5)

processor.stop()
```

---

## Intermediate Level

### 1. **Scheduled Batch Processing with Scheduling**

```python
import schedule
import pandas as pd
from datetime import datetime
import json

class ScheduledBatchProcessor:
    """Batch processor with scheduling"""
    
    def __init__(self, output_dir='./batch_results'):
        self.output_dir = output_dir
        self.data_buffer = []
        self.processing_history = []
    
    def collect_data(self, data_source):
        """Collect data from source"""
        # Simulate data collection
        df = self.fetch_data(data_source)
        self.data_buffer.append(df)
    
    def fetch_data(self, source):
        """Fetch data from source"""
        # Placeholder: fetch from database, API, etc.
        return pd.DataFrame({
            'id': range(100),
            'value': range(100),
            'timestamp': datetime.now()
        })
    
    def transform_data(self, df):
        """Transform data"""
        df['hour'] = df['timestamp'].dt.hour
        df['value_squared'] = df['value'] ** 2
        return df
    
    def process_batch(self):
        """Process accumulated data"""
        if not self.data_buffer:
            print("No data to process")
            return
        
        start_time = datetime.now()
        print(f"Starting batch processing at {start_time}")
        
        # Combine all collected data
        combined_df = pd.concat(self.data_buffer, ignore_index=True)
        
        # Transform
        transformed_df = self.transform_data(combined_df)
        
        # Aggregate
        aggregated = transformed_df.groupby('hour')['value'].agg(['sum', 'mean', 'count'])
        
        # Save results
        result = {
            'processed_at': datetime.now().isoformat(),
            'total_records': len(combined_df),
            'summary': aggregated.to_dict()
        }
        
        # Save to file
        filename = f"{self.output_dir}/batch_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        
        self.processing_history.append({
            'timestamp': start_time,
            'records_processed': len(combined_df),
            'status': 'completed'
        })
        
        # Clear buffer
        self.data_buffer = []
        
        print(f"Batch processing completed in {(datetime.now() - start_time).total_seconds():.2f}s")
        return result
    
    def schedule_jobs(self):
        """Schedule batch jobs"""
        schedule.every().day.at("02:00").do(self.collect_data, 'data_source_1')
        schedule.every().day.at("03:00").do(self.process_batch)
        
        # Run scheduler
        while True:
            schedule.run_pending()
            time.sleep(60)

# Usage
processor = ScheduledBatchProcessor()
processor.collect_data('data_source_1')
processor.process_batch()
```

### 2. **Stream Processing with Window Functions**

```python
from collections import deque
from datetime import datetime, timedelta

class WindowedStreamProcessor:
    """Stream processor with window aggregations"""
    
    def __init__(self, window_size_seconds=60, slide_size_seconds=10):
        self.window_size = window_size_seconds
        self.slide_size = slide_size_seconds
        self.data_window = deque()
        self.last_slide_time = datetime.now()
    
    def add_event(self, event):
        """Add event to stream"""
        event['timestamp'] = datetime.now()
        self.data_window.append(event)
        
        # Check if we should slide the window
        self._slide_window()
    
    def _slide_window(self):
        """Remove old data from window"""
        now = datetime.now()
        cutoff_time = now - timedelta(seconds=self.window_size)
        
        # Remove data older than window
        while self.data_window and self.data_window[0]['timestamp'] < cutoff_time:
            self.data_window.popleft()
    
    def get_window_stats(self):
        """Calculate statistics for current window"""
        if not self.data_window:
            return None
        
        values = [e.get('value', 0) for e in self.data_window]
        
        return {
            'window_size': len(self.data_window),
            'sum': sum(values),
            'avg': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'timestamp': datetime.now()
        }
    
    def process_events(self, events):
        """Process stream of events"""
        results = []
        for event in events:
            self.add_event(event)
            
            # Emit result every slide interval
            if (datetime.now() - self.last_slide_time).total_seconds() >= self.slide_size:
                stats = self.get_window_stats()
                if stats:
                    results.append(stats)
                    print(f"Window stats: {stats}")
                self.last_slide_time = datetime.now()
        
        return results

# Usage
processor = WindowedStreamProcessor(window_size_seconds=10, slide_size_seconds=2)

# Simulate stream of events
import time
for i in range(20):
    processor.add_event({'id': i, 'value': i * 5})
    time.sleep(0.5)
```

### 3. **Hybrid Batch + Stream Architecture**

```python
class HybridProcessor:
    """Combines batch and stream processing"""
    
    def __init__(self, batch_size=100, batch_timeout_seconds=60):
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout_seconds
        
        self.stream_buffer = []
        self.last_batch_time = datetime.now()
        
        self.real_time_results = []
        self.batch_results = []
    
    def add_data(self, record):
        """Add data to hybrid processor"""
        self.stream_buffer.append(record)
        
        # Real-time analysis
        rt_result = self._analyze_realtime(record)
        if rt_result:
            self.real_time_results.append(rt_result)
        
        # Check if batch should be triggered
        should_process = (
            len(self.stream_buffer) >= self.batch_size or
            (datetime.now() - self.last_batch_time).total_seconds() > self.batch_timeout
        )
        
        if should_process:
            self._process_batch()
    
    def _analyze_realtime(self, record):
        """Real-time analysis on individual record"""
        # Immediate checks, alerts, etc.
        if record.get('value', 0) > 1000:
            return {
                'type': 'alert',
                'message': f"High value detected: {record['value']}",
                'timestamp': datetime.now()
            }
        return None
    
    def _process_batch(self):
        """Batch processing of accumulated data"""
        if not self.stream_buffer:
            return
        
        df = pd.DataFrame(self.stream_buffer)
        
        # Aggregate operations
        result = {
            'processed_at': datetime.now(),
            'batch_size': len(df),
            'summary': {
                'avg_value': df['value'].mean() if 'value' in df.columns else None,
                'max_value': df['value'].max() if 'value' in df.columns else None,
                'record_count': len(df)
            }
        }
        
        self.batch_results.append(result)
        self.stream_buffer = []
        self.last_batch_time = datetime.now()
        
        print(f"Batch processed: {result}")
    
    def get_results(self):
        """Get all results"""
        return {
            'real_time_alerts': self.real_time_results,
            'batch_summaries': self.batch_results
        }

# Usage
hybrid = HybridProcessor(batch_size=5)
for i in range(15):
    hybrid.add_data({'id': i, 'value': 100 + i * 50})

results = hybrid.get_results()
print(results)
```

---

## Advanced Level

### 1. **Distributed Batch Processing with Spark**

```python
# PySpark example (conceptual)
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, max as spark_max, min as spark_min

class SparkBatchProcessor:
    """Distributed batch processing with Apache Spark"""
    
    def __init__(self, app_name="batch_processor"):
        self.spark = SparkSession.builder \
            .appName(app_name) \
            .getOrCreate()
    
    def process_data(self, input_path):
        """Process data with Spark"""
        # Read data
        df = self.spark.read.csv(input_path, header=True, inferSchema=True)
        
        # Transformations (lazy evaluation)
        processed = (df
            .filter(col("value") > 0)  # Filter negative values
            .groupBy("category")
            .agg(
                count("*").alias("count"),
                avg("value").alias("avg_value"),
                spark_max("value").alias("max_value")
            )
        )
        
        return processed
    
    def save_results(self, df, output_path):
        """Save results (triggers execution)"""
        df.write.mode("overwrite").parquet(output_path)

# Usage:
# processor = SparkBatchProcessor()
# df = processor.process_data("hdfs://path/to/data/*.csv")
# processor.save_results(df, "hdfs://path/to/output")
```

### 2. **Event-Driven Stream Processing**

```python
import asyncio
from typing import Callable, List

class EventDrivenStreamProcessor:
    """Event-driven stream processing system"""
    
    def __init__(self):
        self.handlers: List[Callable] = []
        self.event_queue = asyncio.Queue()
    
    def register_handler(self, handler: Callable):
        """Register event handler"""
        self.handlers.append(handler)
    
    async def process_event(self, event):
        """Process event through all handlers"""
        for handler in self.handlers:
            result = await handler(event)
            if result:
                print(f"Handler result: {result}")
    
    async def stream(self, event_source):
        """Process stream of events"""
        async for event in event_source:
            await self.process_event(event)
    
    async def start(self):
        """Start processing"""
        while True:
            try:
                event = await asyncio.wait_for(
                    self.event_queue.get(),
                    timeout=1.0
                )
                await self.process_event(event)
            except asyncio.TimeoutError:
                continue
    
    async def emit_event(self, event):
        """Emit event"""
        await self.event_queue.put(event)

# Usage with async handlers
async def alert_handler(event):
    if event.get('value', 0) > 500:
        return f"Alert: {event['value']}"
    return None

async def logging_handler(event):
    print(f"Logged: {event}")
    return None

# processor = EventDrivenStreamProcessor()
# processor.register_handler(alert_handler)
# processor.register_handler(logging_handler)
# asyncio.run(processor.start())
```

### 3. **Fault-Tolerant Stream Processing**

```python
class FaultTolerantStreamProcessor:
    """Stream processor with fault tolerance"""
    
    def __init__(self, checkpoint_dir="./checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        self.processed_events = set()
        self.processing_state = {}
    
    def load_checkpoint(self):
        """Load last checkpoint"""
        import os
        checkpoint_file = f"{self.checkpoint_dir}/latest.json"
        if os.path.exists(checkpoint_file):
            with open(checkpoint_file, 'r') as f:
                self.processing_state = json.load(f)
                self.processed_events = set(self.processing_state.get('processed_ids', []))
                print(f"Loaded checkpoint with {len(self.processed_events)} processed events")
    
    def save_checkpoint(self):
        """Save current processing state"""
        import os
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'timestamp': datetime.now().isoformat(),
            'processed_ids': list(self.processed_events),
            'state': self.processing_state
        }
        
        with open(f"{self.checkpoint_dir}/latest.json", 'w') as f:
            json.dump(checkpoint, f)
    
    def process_event(self, event):
        """Process event with idempotency"""
        event_id = event.get('id')
        
        # Skip if already processed (idempotency)
        if event_id in self.processed_events:
            print(f"Skipping already processed event: {event_id}")
            return
        
        try:
            # Process event
            result = self._transform(event)
            
            # Mark as processed
            self.processed_events.add(event_id)
            
            # Checkpoint periodically
            if len(self.processed_events) % 10 == 0:
                self.save_checkpoint()
            
            return result
        
        except Exception as e:
            print(f"Error processing event {event_id}: {e}")
            raise
    
    def _transform(self, event):
        """Transform event"""
        return {
            'id': event['id'],
            'processed_value': event.get('value', 0) * 2,
            'timestamp': datetime.now()
        }

# Usage
processor = FaultTolerantStreamProcessor()
processor.load_checkpoint()

for i in range(100):
    try:
        result = processor.process_event({'id': i, 'value': i * 10})
        print(f"Processed: {result}")
    except Exception as e:
        print(f"Processing failed: {e}")
        break

processor.save_checkpoint()
```

---

## Real-World Examples

### Example 1: E-Commerce Order Processing

```python
class EcommerceOrderProcessor:
    """Process orders in real-time and batch"""
    
    def __init__(self):
        self.realtime_alerts = []
        self.batch_orders = []
    
    def process_order_realtime(self, order):
        """Real-time processing"""
        # Fraud detection
        if order['amount'] > 10000:
            self.realtime_alerts.append({
                'type': 'fraud_alert',
                'order_id': order['id'],
                'amount': order['amount']
            })
        
        # Payment validation (immediate)
        if self._validate_payment(order):
            print(f"Order {order['id']}: Payment authorized")
        
        self.batch_orders.append(order)
    
    def process_orders_batch(self):
        """Batch processing"""
        if not self.batch_orders:
            return
        
        df = pd.DataFrame(self.batch_orders)
        
        # Inventory updates (batch)
        # Shipping label generation (batch)
        # Analytics and reporting (batch)
        
        print(f"Batch processed {len(df)} orders")
        self.batch_orders = []
    
    def _validate_payment(self, order):
        return order.get('payment_status') == 'pending'

# Usage
processor = EcommerceOrderProcessor()
processor.process_order_realtime({'id': 1, 'amount': 500, 'payment_status': 'pending'})
processor.process_order_realtime({'id': 2, 'amount': 15000, 'payment_status': 'pending'})
processor.process_orders_batch()
```

### Example 2: IoT Sensor Monitoring

```python
class IoTSensorProcessor:
    """Real-time sensor monitoring with batch analytics"""
    
    def __init__(self):
        self.sensor_readings = []
        self.anomalies = []
    
    def process_sensor_reading(self, reading):
        """Real-time sensor processing"""
        # Immediate alerts
        if reading['temperature'] > 100:
            self.anomalies.append({
                'type': 'high_temperature',
                'sensor_id': reading['sensor_id'],
                'temperature': reading['temperature'],
                'timestamp': datetime.now()
            })
        
        self.sensor_readings.append(reading)
    
    def run_batch_analytics(self):
        """Batch analytics on accumulated sensor data"""
        if not self.sensor_readings:
            return
        
        df = pd.DataFrame(self.sensor_readings)
        
        # Calculate daily averages
        daily_stats = df.groupby('sensor_id')['temperature'].agg(['mean', 'std'])
        
        print(f"Daily statistics:\n{daily_stats}")
        self.sensor_readings = []
```

---

## Decision Matrix: When to Use What?

```python
def recommend_processing_strategy(requirements):
    """Recommend processing strategy based on requirements"""
    
    recommendations = {
        'batch': {
            'latency_tolerance': '> 1 minute',
            'best_for': 'high volume, complex aggregations',
            'examples': ['daily reports', 'ML training', 'data warehouse updates']
        },
        'real_time': {
            'latency_tolerance': '< 1 second',
            'best_for': 'immediate response, monitoring',
            'examples': ['fraud detection', 'alerts', 'live dashboards']
        },
        'hybrid': {
            'latency_tolerance': 'variable',
            'best_for': 'combination of real-time alerts and batch analysis',
            'examples': ['e-commerce', 'IoT platforms', 'financial systems']
        }
    }
    
    latency = requirements.get('max_latency_ms', float('inf'))
    
    if latency < 1000:
        return 'real_time'
    elif latency > 60000:
        return 'batch'
    else:
        return 'hybrid'

# Usage
requirements = {'max_latency_ms': 5000}
strategy = recommend_processing_strategy(requirements)
print(f"Recommended strategy: {strategy}")
```

---

## Key Takeaways

✅ **Batch Processing:**
- ✓ Cost-efficient for large volumes
- ✓ Easy to implement and scale
- ✓ Good for non-time-sensitive operations
- ✗ High latency
- ✗ Not suitable for real-time requirements

✅ **Real-Time Processing:**
- ✓ Low latency
- ✓ Immediate response capabilities
- ✓ Good for monitoring and alerts
- ✗ Higher infrastructure cost
- ✗ More complex to implement and maintain

✅ **Hybrid Approach:**
- ✓ Combines benefits of both
- ✓ Real-time alerts + batch analytics
- ✓ Balanced cost and responsiveness
- ✗ Increased complexity

---

## Next Steps

Move on to [04_Data_Storage_Strategies.md](04_Data_Storage_Strategies.md) to learn about storing processed data.
