# Tool Calling via MCP — Comprehensive Guide

## Table of Contents
1. [Tool Calling Basics](#tool-calling-basics)
2. [Defining Tools](#defining-tools)
3. [Tool Invocation](#tool-invocation)
4. [Advanced Patterns](#advanced-patterns)
5. [Error Handling](#error-handling)
6. [Performance Optimization](#performance-optimization)

---

## Tool Calling Basics

### What is Tool Calling?

Tool calling is the mechanism by which AI models request execution of external functions through MCP.

**Flow Diagram:**
```
AI Model: "I need to book a flight"
   ↓
MCP Client: Sees tools available
   ↓
AI Model: "Call search_flights tool with..."
   ↓
MCP Client: Sends request to MCP Server
   ↓
MCP Server: Executes search_flights()
   ↓
Server → Client: Returns flight results
   ↓
AI Model: "I found these options..."
```

### Key Principles

1. **AI Model Initiates**: Model decides to call a tool
2. **Standardized Format**: All tools follow same interface
3. **Stateless**: Each call is independent (unless context provided)
4. **Type-Safe**: Schema validation before execution
5. **Error Recoverable**: Failed calls don't crash the system

---

## Defining Tools

### Tool Schema

Every tool in MCP must define a schema:

```json
{
  "name": "tool_name",
  "description": "What this tool does",
  "inputSchema": {
    "type": "object",
    "properties": {
      "param1": {
        "type": "string",
        "description": "Description of param1"
      },
      "param2": {
        "type": "number",
        "description": "Description of param2"
      }
    },
    "required": ["param1"]
  }
}
```

### Example 1: Simple Query Tool

**Beginner Level**

```python
from mcp.server import Server

server = Server("weather-server")

# Define tool schema
TOOLS = [
    {
        "name": "get_weather",
        "description": "Get current weather for a location",
        "inputSchema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name (e.g., 'New York', 'London')"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["location"]
        }
    }
]

# Register tools
server.tools = TOOLS

# Implement tool handler
@server.tool("get_weather")
async def get_weather(location: str, unit: str = "fahrenheit") -> dict:
    """Get weather data for location"""
    # Placeholder implementation
    weather_data = {
        "location": location,
        "temperature": 72,
        "unit": unit,
        "condition": "Sunny",
        "humidity": 65
    }
    return weather_data
```

### Example 2: Complex Action Tool

**Intermediate Level**

```python
from mcp.server import Server
from datetime import datetime
import json

server = Server("task-manager")

TOOLS = [
    {
        "name": "create_task",
        "description": "Create a new task with subtasks and due date",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Task title"
                },
                "description": {
                    "type": "string",
                    "description": "Detailed task description"
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Task priority level"
                },
                "due_date": {
                    "type": "string",
                    "format": "date",
                    "description": "Due date (YYYY-MM-DD)"
                },
                "subtasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of subtasks"
                },
                "assignee": {
                    "type": "string",
                    "description": "Person to assign task to"
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Task tags for categorization"
                }
            },
            "required": ["title", "priority"]
        }
    }
]

@server.tool("create_task")
async def create_task(
    title: str,
    description: str = "",
    priority: str = "medium",
    due_date: str = None,
    subtasks: list = None,
    assignee: str = None,
    tags: list = None
) -> dict:
    """Create and store a task"""
    
    # Validate inputs
    if priority not in ["low", "medium", "high", "critical"]:
        raise ValueError(f"Invalid priority: {priority}")
    
    if due_date:
        try:
            datetime.strptime(due_date, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"Invalid date format: {due_date}")
    
    # Create task object
    task = {
        "id": generate_task_id(),
        "title": title,
        "description": description,
        "priority": priority,
        "due_date": due_date,
        "subtasks": subtasks or [],
        "assignee": assignee,
        "tags": tags or [],
        "created_at": datetime.now().isoformat(),
        "status": "pending"
    }
    
    # Store task (in real implementation, save to database)
    store_task(task)
    
    return {
        "success": True,
        "task_id": task["id"],
        "message": f"Task '{title}' created successfully"
    }

def generate_task_id():
    """Generate unique task ID"""
    import uuid
    return str(uuid.uuid4())

def store_task(task):
    """Store task (placeholder)"""
    pass
```

### Example 3: Advanced Tool with State

**Advanced Level**

```python
from mcp.server import Server
from typing import Optional, Dict, List
import asyncio
from datetime import datetime

server = Server("data-processor")

class DataProcessor:
    """Stateful tool for processing data"""
    
    def __init__(self):
        self.sessions = {}
        self.locks = {}
    
    async def process_dataset(
        self,
        dataset_id: str,
        operations: List[Dict],
        output_format: str = "json"
    ) -> Dict:
        """Process dataset with multiple operations"""
        
        # Acquire lock for this dataset
        if dataset_id not in self.locks:
            self.locks[dataset_id] = asyncio.Lock()
        
        async with self.locks[dataset_id]:
            # Load dataset
            data = await self.load_dataset(dataset_id)
            
            # Apply operations sequentially
            for operation in operations:
                data = await self.apply_operation(data, operation)
            
            # Format output
            if output_format == "json":
                result = self.to_json(data)
            elif output_format == "csv":
                result = self.to_csv(data)
            else:
                raise ValueError(f"Unknown format: {output_format}")
            
            return {
                "success": True,
                "dataset_id": dataset_id,
                "operations_applied": len(operations),
                "output_format": output_format,
                "result": result
            }
    
    async def load_dataset(self, dataset_id: str):
        """Load dataset asynchronously"""
        # Placeholder: simulate data loading
        await asyncio.sleep(0.1)
        return {"rows": [], "metadata": {}}
    
    async def apply_operation(self, data, operation):
        """Apply single operation to data"""
        op_type = operation.get("type")
        
        if op_type == "filter":
            return await self.filter_data(data, operation)
        elif op_type == "transform":
            return await self.transform_data(data, operation)
        elif op_type == "aggregate":
            return await self.aggregate_data(data, operation)
        else:
            raise ValueError(f"Unknown operation: {op_type}")
    
    async def filter_data(self, data, operation):
        await asyncio.sleep(0.05)
        return data
    
    async def transform_data(self, data, operation):
        await asyncio.sleep(0.05)
        return data
    
    async def aggregate_data(self, data, operation):
        await asyncio.sleep(0.05)
        return data
    
    def to_json(self, data):
        import json
        return json.dumps(data)
    
    def to_csv(self, data):
        return "csv_output"

processor = DataProcessor()

TOOLS = [
    {
        "name": "process_dataset",
        "description": "Process dataset with multiple operations",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset_id": {"type": "string"},
                "operations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["filter", "transform", "aggregate"]},
                            "params": {"type": "object"}
                        }
                    }
                },
                "output_format": {"type": "string", "enum": ["json", "csv"]}
            },
            "required": ["dataset_id", "operations"]
        }
    }
]

@server.tool("process_dataset")
async def process_dataset_handler(
    dataset_id: str,
    operations: List[Dict],
    output_format: str = "json"
):
    return await processor.process_dataset(dataset_id, operations, output_format)
```

---

## Tool Invocation

### Client-Side Invocation

#### Basic Invocation (Beginner)

```python
from mcp.client import Client

async def invoke_tool():
    client = Client()
    await client.connect("http://localhost:8000")
    
    # Call tool
    result = await client.call_tool(
        "get_weather",
        {"location": "New York"}
    )
    
    print(result)
    # Output: {"location": "New York", "temperature": 72, ...}
```

#### With Error Handling (Intermediate)

```python
from mcp.client import Client
from mcp.types import ToolError

async def safe_invoke_tool():
    client = Client()
    
    try:
        await client.connect("http://localhost:8000")
        
        # Call tool with validation
        result = await client.call_tool(
            "create_task",
            {
                "title": "Complete project",
                "priority": "high",
                "due_date": "2025-12-31"
            },
            timeout=10  # 10 second timeout
        )
        
        if result.get("success"):
            print(f"Task created: {result['task_id']}")
        else:
            print(f"Failed: {result.get('error')}")
    
    except ToolError as e:
        print(f"Tool error: {e.message}")
    except ConnectionError as e:
        print(f"Connection error: {e}")
    finally:
        await client.disconnect()
```

#### Batch Invocation (Advanced)

```python
from mcp.client import Client
import asyncio

async def batch_invoke():
    client = Client()
    await client.connect("http://localhost:8000")
    
    tasks = [
        ("get_weather", {"location": "NYC"}),
        ("get_weather", {"location": "LA"}),
        ("get_weather", {"location": "Chicago"}),
    ]
    
    # Execute all concurrently
    results = await asyncio.gather(
        *[client.call_tool(name, params) for name, params in tasks],
        return_exceptions=True
    )
    
    for task, result in zip(tasks, results):
        if isinstance(result, Exception):
            print(f"Error calling {task[0]}: {result}")
        else:
            print(f"Result: {result}")
```

---

## Advanced Patterns

### Pattern 1: Tool Chaining

Execute tools sequentially, using output of one as input to another.

```python
async def weather_advisory():
    """Get weather and suggest activities"""
    client = Client()
    await client.connect("http://localhost:8000")
    
    # Step 1: Get weather
    weather = await client.call_tool(
        "get_weather",
        {"location": "New York"}
    )
    
    # Step 2: Use weather data for next tool
    temperature = weather["temperature"]
    activities = await client.call_tool(
        "suggest_activities",
        {"temperature": temperature, "location": "New York"}
    )
    
    return activities
```

### Pattern 2: Conditional Tool Calling

Choose which tool to call based on context.

```python
async def smart_query(query: str):
    """Intelligently route query to appropriate tool"""
    client = Client()
    await client.connect("http://localhost:8000")
    
    if "weather" in query.lower():
        location = extract_location(query)
        return await client.call_tool("get_weather", {"location": location})
    
    elif "task" in query.lower():
        title = extract_title(query)
        return await client.call_tool("create_task", {"title": title})
    
    elif "data" in query.lower():
        dataset = extract_dataset(query)
        return await client.call_tool("analyze_data", {"dataset_id": dataset})
    
    else:
        return {"error": "Unable to determine tool"}
```

### Pattern 3: Fallback & Retry

Handle failures gracefully.

```python
import asyncio

async def call_with_retry(
    client: Client,
    tool_name: str,
    params: dict,
    max_retries: int = 3,
    backoff_ms: int = 100
):
    """Call tool with exponential backoff"""
    
    for attempt in range(max_retries):
        try:
            return await client.call_tool(tool_name, params)
        
        except Exception as e:
            if attempt == max_retries - 1:
                raise  # Last attempt, raise error
            
            # Wait with exponential backoff
            wait_time = (backoff_ms * (2 ** attempt)) / 1000
            print(f"Attempt {attempt + 1} failed. Retrying in {wait_time}s...")
            await asyncio.sleep(wait_time)
```

### Pattern 4: Parallel Tool Execution

Call multiple independent tools concurrently.

```python
async def parallel_analysis():
    """Analyze from multiple data sources simultaneously"""
    client = Client()
    await client.connect("http://localhost:8000")
    
    # Start all operations concurrently
    weather_task = client.call_tool("get_weather", {"location": "NYC"})
    traffic_task = client.call_tool("get_traffic", {"city": "NYC"})
    news_task = client.call_tool("get_news", {"category": "weather"})
    
    # Wait for all to complete
    weather, traffic, news = await asyncio.gather(
        weather_task,
        traffic_task,
        news_task
    )
    
    return {
        "weather": weather,
        "traffic": traffic,
        "news": news
    }
```

---

## Error Handling

### Common Error Types

```python
from mcp.types import ToolError, ValidationError

# 1. Tool Not Found
try:
    await client.call_tool("nonexistent_tool", {})
except ToolError as e:
    print(f"Tool not found: {e}")

# 2. Invalid Parameters
try:
    await client.call_tool("get_weather", {"invalid_param": "value"})
except ValidationError as e:
    print(f"Invalid parameters: {e}")

# 3. Execution Error
try:
    await client.call_tool("database_query", {"query": "SELECT * FROM nonexistent"})
except Exception as e:
    print(f"Execution failed: {e}")

# 4. Timeout
try:
    await client.call_tool(
        "long_operation",
        {},
        timeout=5
    )
except asyncio.TimeoutError:
    print("Tool execution timed out")
```

### Structured Error Responses

```python
@server.tool("safe_operation")
async def safe_operation(data: dict) -> dict:
    """Tool with comprehensive error handling"""
    
    try:
        # Validate input
        if not data:
            return {
                "success": False,
                "error": "INVALID_INPUT",
                "message": "Data cannot be empty"
            }
        
        # Process data
        result = process_data(data)
        
        return {
            "success": True,
            "data": result
        }
    
    except ValueError as e:
        return {
            "success": False,
            "error": "VALUE_ERROR",
            "message": str(e)
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": "INTERNAL_ERROR",
            "message": "An unexpected error occurred"
        }
```

---

## Performance Optimization

### 1. Caching Results

```python
from functools import lru_cache
import hashlib

class CachedToolServer:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    def get_cache_key(self, tool_name: str, params: dict) -> str:
        """Generate cache key from tool name and params"""
        params_str = str(sorted(params.items()))
        return hashlib.md5(f"{tool_name}:{params_str}".encode()).hexdigest()
    
    async def cached_call(self, tool_name: str, params: dict):
        """Call tool with caching"""
        
        cache_key = self.get_cache_key(tool_name, params)
        
        # Check cache
        if cache_key in self.cache:
            entry = self.cache[cache_key]
            if datetime.now().timestamp() - entry["timestamp"] < self.cache_ttl:
                return entry["result"]
        
        # Execute tool
        result = await self.execute_tool(tool_name, params)
        
        # Store in cache
        self.cache[cache_key] = {
            "result": result,
            "timestamp": datetime.now().timestamp()
        }
        
        return result
```

### 2. Batch Processing

```python
async def batch_process_tasks(
    tasks: List[tuple],
    batch_size: int = 10,
    max_concurrent: int = 5
):
    """Process many tasks efficiently"""
    
    client = Client()
    await client.connect("http://localhost:8000")
    
    results = []
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def process_with_limit(tool_name, params):
        async with semaphore:
            return await client.call_tool(tool_name, params)
    
    # Process in batches
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i + batch_size]
        batch_results = await asyncio.gather(
            *[process_with_limit(name, params) for name, params in batch],
            return_exceptions=True
        )
        results.extend(batch_results)
    
    return results
```

---

## Best Practices

1. **Clear Descriptions**: Write detailed tool descriptions for AI models
2. **Strict Schema**: Define comprehensive input schemas
3. **Timeout Handling**: Always set timeouts for tool calls
4. **Error Recovery**: Implement graceful failure handling
5. **Logging**: Log all tool invocations for debugging
6. **Testing**: Test tools independently before integration
7. **Versioning**: Version your tools as they evolve
8. **Performance**: Monitor and optimize slow tools

---

## Next Steps

- 📖 Read: [03_Context_Sharing.md](03_Context_Sharing.md)
- 📖 Read: [04_Agent_Communication.md](04_Agent_Communication.md)
- 💻 Practice: Build tools in the mini project
