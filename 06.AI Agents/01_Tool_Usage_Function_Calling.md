# Tool Usage & Function Calling in AI Agents

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Best Practices](#best-practices)

---

## Beginner Level

### What is a Tool in an AI Agent?

A **tool** is a function that an AI agent can call to interact with the external world. Instead of just generating text, tools allow agents to:
- Execute code
- Query databases
- Call APIs
- Perform calculations
- Read/write files

### Why Does an Agent Need Tools?

Think of it like this: A human with only a keyboard can't do much. But give them access to tools (calculator, phone, internet), and they can accomplish much more.

```
Without tools: Agent generates text about "what the weather is"
With tools: Agent calls weather_api() and gets actual data
```

### Basic Concept: Function Calling

**Function calling** is when an AI model decides it needs to use a tool and specifies:
1. Which tool to use
2. What parameters to pass

Example:
```
Agent thinks: "I need to know the current weather"
Agent decides: Use `get_weather(city="New York")`
System executes: Calls the weather API
Agent receives: Weather data
Agent continues: Generates response based on data
```

### Simple Tool Definition

A tool is typically defined with:
- **Name**: Identifier for the tool
- **Description**: What the tool does
- **Parameters**: Inputs the tool needs
- **Implementation**: The actual function

```python
def calculator_tool(operation: str, a: float, b: float) -> float:
    """
    A simple calculator tool.
    
    operation: "add", "subtract", "multiply", "divide"
    a, b: numbers to operate on
    """
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        return a / b if b != 0 else None
```

### How an Agent Uses Tools (Basic Flow)

```
1. User: "What is 5 * 7?"
   ↓
2. Agent processes the question
   ↓
3. Agent decides: "I need the calculator tool"
   ↓
4. Agent calls: calculator_tool(operation="multiply", a=5, b=7)
   ↓
5. System executes and returns: 35
   ↓
6. Agent generates: "5 * 7 = 35"
   ↓
7. User receives answer
```

### Tool Schema (How AI Models Understand Tools)

AI models need to understand what tools are available. This is done through a **schema**:

```json
{
  "name": "calculator_tool",
  "description": "Performs mathematical operations",
  "parameters": {
    "type": "object",
    "properties": {
      "operation": {
        "type": "string",
        "description": "add, subtract, multiply, or divide"
      },
      "a": {
        "type": "number",
        "description": "First number"
      },
      "b": {
        "type": "number",
        "description": "Second number"
      }
    },
    "required": ["operation", "a", "b"]
  }
}
```

### Tool Calling Loop (Beginner View)

```python
def agent_with_tools(user_query):
    # 1. Send query and available tools to LLM
    response = llm.chat(
        messages=[{"role": "user", "content": user_query}],
        tools=[calculator_tool_schema]
    )
    
    # 2. Check if LLM wants to use a tool
    if response.tool_call:
        tool_name = response.tool_call.name
        tool_args = response.tool_call.arguments
        
        # 3. Execute the tool
        result = execute_tool(tool_name, tool_args)
        
        # 4. Send result back to LLM
        response = llm.chat(
            messages=[
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": response},
                {"role": "user", "content": f"Tool result: {result}"}
            ]
        )
    
    return response.text
```

---

## Intermediate Level

### Multiple Tools and Tool Selection

Real agents have access to many tools. The agent must:
1. Understand what each tool does
2. Decide which tool(s) to use
3. Call them in the right order

Example tools:
- `search_web(query)` - Search the internet
- `calculate(expression)` - Math calculations
- `read_file(path)` - Read files
- `send_email(to, subject, body)` - Send emails

```python
TOOLS = {
    "search_web": search_web_function,
    "calculate": calculate_function,
    "read_file": read_file_function,
    "send_email": send_email_function,
}

def agent_with_multiple_tools(query):
    messages = [{"role": "user", "content": query}]
    
    while True:
        # Get response from LLM with all tools
        response = llm.chat(
            messages=messages,
            tools=[tool.schema for tool in TOOLS.values()]
        )
        
        # If no tool call, agent is done
        if not response.tool_calls:
            return response.text
        
        # Process all tool calls
        tool_results = []
        for tool_call in response.tool_calls:
            tool_func = TOOLS[tool_call.name]
            result = tool_func(**tool_call.arguments)
            tool_results.append({
                "tool_name": tool_call.name,
                "result": result
            })
        
        # Add assistant response and tool results to messages
        messages.append({"role": "assistant", "content": response.text})
        for tool_result in tool_results:
            messages.append({
                "role": "user",
                "content": f"Tool {tool_result['tool_name']} returned: {tool_result['result']}"
            })
```

### Tool Chaining

Sometimes an agent needs to chain multiple tool calls:

```
User: "What's the population of France and what's 100 * that population?"

Agent flow:
1. Call search_web("France population") → Gets "67 million"
2. Call calculate("100 * 67000000") → Gets "6700000000"
3. Generates response with both results
```

### Error Handling in Tools

Tools can fail. Good agents handle this gracefully:

```python
def safe_tool_call(tool_func, tool_args):
    try:
        result = tool_func(**tool_args)
        return {"success": True, "result": result}
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": f"Tool failed: {tool_func.__name__}"
        }

def agent_with_error_handling(query):
    messages = [{"role": "user", "content": query}]
    
    while True:
        response = llm.chat(messages=messages, tools=TOOLS)
        
        if not response.tool_calls:
            return response.text
        
        # Execute with error handling
        tool_results = []
        for tool_call in response.tool_calls:
            tool_func = TOOLS[tool_call.name]
            result = safe_tool_call(tool_func, tool_call.arguments)
            tool_results.append(result)
        
        messages.append({"role": "assistant", "content": response.text})
        for result in tool_results:
            messages.append({
                "role": "user",
                "content": str(result)
            })
```

### Tool Context and Descriptions

Clear tool descriptions help agents use them correctly:

```python
# ❌ Bad: Vague description
{
    "name": "get_data",
    "description": "Gets data",
    "parameters": {}
}

# ✓ Good: Clear, specific description
{
    "name": "search_github_repositories",
    "description": "Search for GitHub repositories by query. Returns top 10 results with repository name, URL, stars, and description.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query (e.g., 'python machine learning'). Use specific keywords for better results."
            },
            "language": {
                "type": "string",
                "description": "Filter by programming language (e.g., 'python', 'javascript'). Optional."
            },
            "sort_by": {
                "type": "string",
                "enum": ["stars", "forks", "updated"],
                "description": "Sort results by stars (popularity), forks, or recent updates"
            }
        },
        "required": ["query"]
    }
}
```

### Parallel Tool Calling

Modern LLMs can call multiple tools simultaneously:

```python
def agent_with_parallel_tools(query):
    messages = [{"role": "user", "content": query}]
    response = llm.chat(messages=messages, tools=TOOLS)
    
    # LLM can return multiple tool calls at once
    if response.tool_calls:
        # Execute all in parallel
        results = []
        with ThreadPoolExecutor() as executor:
            futures = []
            for tool_call in response.tool_calls:
                future = executor.submit(
                    TOOLS[tool_call.name],
                    **tool_call.arguments
                )
                futures.append(future)
            
            results = [f.result() for f in futures]
        
        # Continue with results...
```

---

## Advanced Level

### Custom Tool Systems

Building a robust tool system:

```python
from abc import ABC, abstractmethod
from typing import Any, Dict

class Tool(ABC):
    """Base class for all tools"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def execute(self, **kwargs) -> Any:
        """Execute the tool"""
        pass
    
    @abstractmethod
    def get_schema(self) -> Dict:
        """Return JSON schema for this tool"""
        pass


class SearchTool(Tool):
    def __init__(self):
        super().__init__(
            "search",
            "Search the web for information"
        )
    
    def execute(self, query: str, max_results: int = 5) -> list:
        # Implementation
        return search_api(query, max_results)
    
    def get_schema(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }


class ToolManager:
    """Manages a collection of tools"""
    
    def __init__(self):
        self.tools = {}
    
    def register_tool(self, tool: Tool):
        self.tools[tool.name] = tool
    
    def get_schemas(self) -> list:
        return [tool.get_schema() for tool in self.tools.values()]
    
    def execute(self, tool_name: str, **kwargs) -> Any:
        if tool_name not in self.tools:
            raise ValueError(f"Tool {tool_name} not found")
        return self.tools[tool_name].execute(**kwargs)
```

### Tool Validation and Constraints

Ensure tools are called safely:

```python
from pydantic import BaseModel, validator

class CalculatorInput(BaseModel):
    operation: str
    a: float
    b: float
    
    @validator('operation')
    def validate_operation(cls, v):
        valid = {'add', 'subtract', 'multiply', 'divide'}
        if v not in valid:
            raise ValueError(f"Operation must be one of {valid}")
        return v
    
    @validator('b')
    def validate_division(cls, v, values):
        if values.get('operation') == 'divide' and v == 0:
            raise ValueError("Cannot divide by zero")
        return v

def safe_calculator(**kwargs):
    input_data = CalculatorInput(**kwargs)
    # Safe to execute now
    return execute_calculation(input_data)
```

### Tool Versioning and Updates

Managing tool evolution:

```python
class ToolRegistry:
    def __init__(self):
        self.tools = {}  # name -> {version -> tool_function}
    
    def register_tool(self, name: str, version: str, tool_func):
        if name not in self.tools:
            self.tools[name] = {}
        self.tools[name][version] = tool_func
    
    def get_latest_tool(self, name: str):
        versions = list(self.tools[name].keys())
        # Get newest version
        return self.tools[name][sorted(versions)[-1]]
    
    def call_tool(self, name: str, version: str = None, **kwargs):
        if version:
            tool = self.tools[name][version]
        else:
            tool = self.get_latest_tool(name)
        return tool(**kwargs)

# Usage
registry = ToolRegistry()
registry.register_tool("search", "1.0", search_v1)
registry.register_tool("search", "2.0", search_v2)  # Better version

# Agents use latest by default
result = registry.call_tool("search", query="AI agents")
```

### Tool Monitoring and Analytics

Track tool usage:

```python
import time
from collections import defaultdict

class ToolAnalytics:
    def __init__(self):
        self.usage = defaultdict(int)
        self.timing = defaultdict(list)
        self.errors = defaultdict(int)
    
    def track_call(self, tool_name: str, duration: float, success: bool):
        self.usage[tool_name] += 1
        self.timing[tool_name].append(duration)
        if not success:
            self.errors[tool_name] += 1
    
    def get_stats(self, tool_name: str):
        times = self.timing[tool_name]
        return {
            "calls": self.usage[tool_name],
            "errors": self.errors[tool_name],
            "avg_time": sum(times) / len(times) if times else 0,
            "max_time": max(times) if times else 0,
            "min_time": min(times) if times else 0,
        }

def execute_with_monitoring(tool_func, tool_name: str, analytics: ToolAnalytics, **kwargs):
    start = time.time()
    try:
        result = tool_func(**kwargs)
        duration = time.time() - start
        analytics.track_call(tool_name, duration, success=True)
        return result
    except Exception as e:
        duration = time.time() - start
        analytics.track_call(tool_name, duration, success=False)
        raise
```

### Conditional Tool Availability

Tools that are only available under certain conditions:

```python
class ConditionalTool(Tool):
    def __init__(self, name, description, condition_func):
        super().__init__(name, description)
        self.condition_func = condition_func
    
    def is_available(self, context: Dict) -> bool:
        """Check if tool is available in current context"""
        return self.condition_func(context)

class ContextAwareToolManager(ToolManager):
    def get_available_schemas(self, context: Dict) -> list:
        schemas = []
        for tool in self.tools.values():
            if isinstance(tool, ConditionalTool):
                if tool.is_available(context):
                    schemas.append(tool.get_schema())
            else:
                schemas.append(tool.get_schema())
        return schemas
    
    def execute(self, tool_name: str, context: Dict, **kwargs):
        tool = self.tools[tool_name]
        if isinstance(tool, ConditionalTool):
            if not tool.is_available(context):
                raise PermissionError(f"Tool {tool_name} not available in current context")
        return tool.execute(**kwargs)

# Usage: Only allow payment tool if user is authenticated
payment_tool = ConditionalTool(
    "process_payment",
    "Process a payment",
    condition_func=lambda ctx: ctx.get('user_authenticated', False)
)
```

---

## Best Practices

### 1. Clear Tool Descriptions
```python
# ❌ Bad
"description": "Does stuff"

# ✓ Good
"description": "Searches the web for current information about a query. Returns top 10 results with URLs and summaries. Good for fact-checking and finding recent news."
```

### 2. Atomic Tools
Each tool should do one thing well:
```python
# ❌ Bad: Tool does too much
def do_everything(query, filter, sort, format):
    pass

# ✓ Good: Separate concerns
def search_repositories(query, language=None):
    pass

def filter_repositories(repos, language=None, min_stars=0):
    pass
```

### 3. Input Validation
```python
def robust_tool(user_input: str) -> str:
    # Validate
    if not user_input:
        raise ValueError("Input cannot be empty")
    if len(user_input) > 1000:
        raise ValueError("Input too long (max 1000 chars)")
    
    # Process
    return process(user_input)
```

### 4. Timeout Protection
```python
from signal import signal, SIGALRM, alarm

def tool_with_timeout(tool_func, timeout_seconds=5):
    def handler(signum, frame):
        raise TimeoutError(f"Tool timed out after {timeout_seconds}s")
    
    signal(SIGALRM, handler)
    alarm(timeout_seconds)
    try:
        return tool_func()
    finally:
        alarm(0)
```

### 5. Logging Tool Calls
```python
import logging

logger = logging.getLogger(__name__)

def logged_tool_call(tool_name: str, arguments: dict):
    logger.info(f"Tool called: {tool_name} with args {arguments}")
    try:
        result = execute_tool(tool_name, arguments)
        logger.info(f"Tool {tool_name} succeeded")
        return result
    except Exception as e:
        logger.error(f"Tool {tool_name} failed: {str(e)}")
        raise
```

### 6. Tool Versioning Strategy
```
- Maintain backward compatibility where possible
- Use semantic versioning (major.minor.patch)
- Major: Breaking changes
- Minor: New features
- Patch: Bug fixes
```

### 7. Rate Limiting and Cost Management
```python
from functools import wraps
import time

class RateLimiter:
    def __init__(self, calls_per_minute: int):
        self.calls_per_minute = calls_per_minute
        self.call_times = []
    
    def __call__(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            now = time.time()
            # Remove calls older than 1 minute
            self.call_times = [t for t in self.call_times if now - t < 60]
            
            if len(self.call_times) >= self.calls_per_minute:
                raise Exception("Rate limit exceeded")
            
            self.call_times.append(now)
            return func(*args, **kwargs)
        return wrapper

@RateLimiter(calls_per_minute=100)
def expensive_api_call():
    pass
```

---

## Summary

**Function calling** enables agents to interact with tools beyond text generation. Key concepts:

1. **Define tools** with clear schemas
2. **Let LLM decide** which tools to use
3. **Execute safely** with error handling
4. **Chain tools** for complex tasks
5. **Monitor usage** for optimization
6. **Validate inputs** to prevent errors
7. **Manage costs** and rate limits

This foundation enables building intelligent agents that can take real-world actions.
