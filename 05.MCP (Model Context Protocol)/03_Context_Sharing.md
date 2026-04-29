# Context Sharing Across Systems in MCP

## Table of Contents
1. [Context Fundamentals](#context-fundamentals)
2. [Resources in MCP](#resources-in-mcp)
3. [Context Propagation](#context-propagation)
4. [State Management](#state-management)
5. [Cross-System Integration](#cross-system-integration)
6. [Advanced Patterns](#advanced-patterns)

---

## Context Fundamentals

### What is Context?

Context is the **information and state shared between systems** that enables AI models and tools to make informed decisions.

**Levels of Context:**

```
┌─────────────────────────────────────┐
│   Global Context                    │
│   (Across entire application)       │
├─────────────────────────────────────┤
│   Session Context                   │
│   (Per user/conversation)           │
├─────────────────────────────────────┤
│   Tool Context                      │
│   (Within specific tool scope)      │
├─────────────────────────────────────┤
│   Request Context                   │
│   (Single tool invocation)          │
└─────────────────────────────────────┘
```

### Why Context Matters

1. **Continuity**: AI remembers previous decisions
2. **Coherence**: Related operations use consistent data
3. **Efficiency**: Avoid redundant data fetching
4. **Security**: Control what context is visible
5. **Personalization**: Tailor responses to user/scenario

---

## Resources in MCP

### Resource Concept

Resources are **data sources** that MCP servers expose for context.

**Resource Types:**
- **Files**: Code, documents, configurations
- **Database Records**: Tables, documents, records
- **API Endpoints**: Real-time data, external services
- **Code References**: Functions, classes, modules
- **Structured Data**: JSON, YAML, configuration

### Resource Definition

```json
{
  "uri": "resource://path/to/resource",
  "name": "Resource Name",
  "description": "What this resource contains",
  "mimeType": "application/json",
  "contents": ["...resource content..."]
}
```

---

## Basic Resource Examples

### Example 1: File Resource (Beginner)

```python
from mcp.server import Server
from mcp.types import Resource
import os

server = Server("file-server")

@server.resource("file://")
async def read_file(uri: str) -> Resource:
    """Read file and expose as resource"""
    
    # Parse URI to get file path
    file_path = uri.replace("file://", "")
    
    # Security: ensure path is within allowed directory
    allowed_dir = "/app/documents"
    full_path = os.path.join(allowed_dir, file_path)
    
    if not full_path.startswith(allowed_dir):
        raise PermissionError(f"Access denied: {file_path}")
    
    # Read file
    with open(full_path, 'r') as f:
        content = f.read()
    
    return Resource(
        uri=uri,
        name=os.path.basename(file_path),
        mimeType="text/plain",
        contents=content
    )

# Resources list endpoint
@server.list_resources()
async def list_files() -> list:
    """List available files"""
    return [
        {
            "uri": "file://documents/readme.md",
            "name": "README",
            "description": "Project documentation"
        },
        {
            "uri": "file://config/settings.json",
            "name": "Settings",
            "description": "Application configuration"
        }
    ]
```

### Example 2: Database Context Resource (Intermediate)

```python
from mcp.server import Server
from mcp.types import Resource
import json
from typing import Optional

class DatabaseResource:
    """Access database as MCP resource"""
    
    def __init__(self, db_connection):
        self.db = db_connection
    
    async def get_user_context(self, user_id: str) -> Resource:
        """Get complete user context"""
        
        # Fetch user data
        query = """
        SELECT id, name, email, status, created_at
        FROM users WHERE id = ?
        """
        user = self.db.execute(query, (user_id,)).fetchone()
        
        if not user:
            raise ValueError(f"User not found: {user_id}")
        
        # Fetch related data
        orders_query = "SELECT id, status, total FROM orders WHERE user_id = ?"
        orders = self.db.execute(orders_query, (user_id,)).fetchall()
        
        preferences_query = "SELECT key, value FROM user_preferences WHERE user_id = ?"
        preferences = self.db.execute(preferences_query, (user_id,)).fetchall()
        
        # Build context
        context = {
            "user": {
                "id": user[0],
                "name": user[1],
                "email": user[2],
                "status": user[3],
                "created_at": user[4]
            },
            "orders": [
                {"id": o[0], "status": o[1], "total": o[2]}
                for o in orders
            ],
            "preferences": {
                k: v for k, v in preferences
            }
        }
        
        return Resource(
            uri=f"database://users/{user_id}",
            name=f"User {user_id}",
            description=f"Context for user {user[1]}",
            mimeType="application/json",
            contents=json.dumps(context, indent=2)
        )

server = Server("database-server")
db_resource = DatabaseResource(db_connection)

@server.resource("database://")
async def get_database_resource(uri: str) -> Resource:
    """Expose database as resource"""
    
    if "users" in uri:
        user_id = uri.split("/")[-1]
        return await db_resource.get_user_context(user_id)
    
    raise ValueError(f"Unknown resource: {uri}")
```

### Example 3: Multi-Source Context (Advanced)

```python
from mcp.server import Server
from mcp.types import Resource
import json
from typing import Dict
import aiohttp

class AggregatedContext:
    """Aggregate context from multiple sources"""
    
    def __init__(self, sources: Dict):
        self.sources = sources  # {"database": db, "api": api_client, "cache": cache}
    
    async def get_project_context(self, project_id: str) -> Resource:
        """Get comprehensive project context"""
        
        context = {
            "project_id": project_id,
            "timestamp": datetime.now().isoformat(),
            "metadata": None,
            "team_members": [],
            "recent_activity": [],
            "dependencies": [],
            "performance_metrics": {}
        }
        
        # 1. Get project metadata from database
        db = self.sources["database"]
        project = db.query(f"SELECT * FROM projects WHERE id = {project_id}")
        context["metadata"] = project
        
        # 2. Get team from cache (fast)
        cache = self.sources["cache"]
        team = await cache.get(f"team:{project_id}")
        if not team:
            # Fallback to database
            team = db.query(f"SELECT * FROM team_members WHERE project_id = {project_id}")
            await cache.set(f"team:{project_id}", team, ttl=3600)
        context["team_members"] = team
        
        # 3. Get recent activity from API
        api = self.sources["api"]
        activity = await api.get(f"/projects/{project_id}/activity")
        context["recent_activity"] = activity
        
        # 4. Get dependencies (could be from service mesh)
        deps = db.query(f"SELECT * FROM dependencies WHERE project_id = {project_id}")
        context["dependencies"] = deps
        
        # 5. Get performance metrics from monitoring system
        monitoring = self.sources.get("monitoring")
        if monitoring:
            metrics = await monitoring.get_metrics(project_id)
            context["performance_metrics"] = metrics
        
        return Resource(
            uri=f"project://{project_id}",
            name=f"Project {project_id}",
            description="Complete project context from multiple sources",
            mimeType="application/json",
            contents=json.dumps(context, indent=2)
        )

server = Server("context-aggregator")
agg_context = AggregatedContext(sources={...})

@server.resource("project://")
async def get_project_context(uri: str) -> Resource:
    """Get project context"""
    project_id = uri.split("//")[1]
    return await agg_context.get_project_context(project_id)
```

---

## Context Propagation

### Passing Context Between Tool Calls

#### Pattern 1: Direct Context Passing

```python
async def multi_step_workflow():
    """Pass context from one tool to next"""
    
    client = Client()
    await client.connect("http://localhost:8000")
    
    # Step 1: Get user context
    user_context = await client.get_resource("database://users/user123")
    user_data = json.loads(user_context.contents)
    
    # Step 2: Use user data in next tool call
    recommendation = await client.call_tool(
        "get_recommendations",
        {
            "user_id": user_data["id"],
            "preferences": user_data["preferences"],
            "purchase_history": user_data["orders"]
        }
    )
    
    # Step 3: Create personalized offer
    offer = await client.call_tool(
        "create_offer",
        {
            "user_id": user_data["id"],
            "recommended_items": recommendation["items"],
            "user_tier": user_data["status"]
        }
    )
    
    return offer
```

#### Pattern 2: Session Context Store

```python
from typing import Dict, Any
import asyncio

class SessionContextStore:
    """Maintain context across multiple tool calls"""
    
    def __init__(self):
        self.sessions = {}  # session_id -> context
        self.locks = {}     # session_id -> asyncio.Lock
    
    async def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """Get context for session"""
        if session_id not in self.sessions:
            self.sessions[session_id] = {}
            self.locks[session_id] = asyncio.Lock()
        return self.sessions[session_id]
    
    async def update_context(
        self,
        session_id: str,
        key: str,
        value: Any
    ):
        """Update context value"""
        async with self.locks[session_id]:
            self.sessions[session_id][key] = value
    
    async def get_context_value(self, session_id: str, key: str, default=None):
        """Get specific context value"""
        context = await self.get_session_context(session_id)
        return context.get(key, default)
    
    async def clear_session(self, session_id: str):
        """Clear session context"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            del self.locks[session_id]

# Usage
store = SessionContextStore()

async def workflow_with_context(session_id: str):
    # Initialize context
    await store.update_context(session_id, "user_id", "user123")
    
    # Step 1: Get user
    user_id = await store.get_context_value(session_id, "user_id")
    user = fetch_user(user_id)
    await store.update_context(session_id, "user_data", user)
    
    # Step 2: Get orders (uses context from step 1)
    user_data = await store.get_context_value(session_id, "user_data")
    orders = fetch_orders(user_data["id"])
    await store.update_context(session_id, "orders", orders)
    
    # Step 3: Create summary (uses all context)
    summary = await store.get_context_value(session_id, "user_data")
    summary["orders"] = await store.get_context_value(session_id, "orders")
    
    return summary
```

#### Pattern 3: Message-Based Context

```python
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class ContextMessage:
    """Message carrying context"""
    tool_name: str
    params: Dict[str, Any]
    context: Dict[str, Any]
    result: Any = None

async def context_aware_workflow():
    """Workflow using context messages"""
    
    # Initial context
    context_msg = ContextMessage(
        tool_name="get_user",
        params={"user_id": "user123"},
        context={"session_id": "sess_xyz", "timestamp": datetime.now()}
    )
    
    # Step 1
    context_msg.result = await execute_tool(context_msg)
    context_msg.context["user"] = context_msg.result
    
    # Step 2
    context_msg.tool_name = "get_recommendations"
    context_msg.params = {"user": context_msg.result}
    context_msg.result = await execute_tool(context_msg)
    context_msg.context["recommendations"] = context_msg.result
    
    # Step 3
    context_msg.tool_name = "create_offer"
    context_msg.params = {"recommendations": context_msg.result}
    context_msg.result = await execute_tool(context_msg)
    
    return context_msg
```

---

## State Management

### Context Lifecycle

```
┌─────────────────┐
│  Create Context │ (Initialize)
└────────┬────────┘
         │
┌────────▼────────┐
│  Add Context    │ (Populate with data)
└────────┬────────┘
         │
┌────────▼────────┐
│  Use Context    │ (Tool calls reference it)
└────────┬────────┘
         │
┌────────▼────────┐
│  Update Context │ (Modify based on results)
└────────┬────────┘
         │
┌────────▼────────┐
│  Clear Context  │ (Cleanup)
└─────────────────┘
```

### Context Versioning

```python
from datetime import datetime
import json

class VersionedContext:
    """Context with version control"""
    
    def __init__(self, context_id: str):
        self.context_id = context_id
        self.versions = []  # List of versions
        self.current_version = -1
    
    def create_version(self, data: dict) -> int:
        """Create new version of context"""
        version = {
            "id": len(self.versions),
            "data": json.loads(json.dumps(data)),  # Deep copy
            "timestamp": datetime.now().isoformat(),
            "hash": self._compute_hash(data)
        }
        self.versions.append(version)
        self.current_version = len(self.versions) - 1
        return version["id"]
    
    def get_version(self, version_id: int) -> dict:
        """Get specific version"""
        if version_id < 0 or version_id >= len(self.versions):
            raise ValueError(f"Version not found: {version_id}")
        return self.versions[version_id]["data"]
    
    def rollback(self, version_id: int):
        """Rollback to previous version"""
        if version_id < 0 or version_id >= len(self.versions):
            raise ValueError(f"Cannot rollback to version: {version_id}")
        self.current_version = version_id
    
    def get_current(self) -> dict:
        """Get current version"""
        if self.current_version < 0:
            return {}
        return self.versions[self.current_version]["data"]
    
    def diff_versions(self, v1: int, v2: int) -> dict:
        """Show differences between versions"""
        data1 = self.get_version(v1)
        data2 = self.get_version(v2)
        
        return {
            "added": {k: v for k, v in data2.items() if k not in data1},
            "removed": {k: v for k, v in data1.items() if k not in data2},
            "modified": {k: {"before": data1[k], "after": data2[k]}
                        for k in data1 if k in data2 and data1[k] != data2[k]}
        }
    
    @staticmethod
    def _compute_hash(data: dict) -> str:
        """Compute hash of data for integrity"""
        import hashlib
        return hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest()

# Usage
context = VersionedContext("workflow_123")

# Version 1: Initial data
context.create_version({"user_id": "user123", "status": "new"})

# Version 2: After first tool call
context.create_version({"user_id": "user123", "status": "processed", "score": 85})

# Version 3: After second tool call
context.create_version({"user_id": "user123", "status": "complete", "score": 85, "reward": 10})

# See what changed between versions
diff = context.diff_versions(0, 2)
print(diff)

# Rollback if needed
context.rollback(1)
```

---

## Cross-System Integration

### Integrating Multiple MCP Servers

```python
from mcp.client import Client
from typing import Dict, List

class MultiServerContextManager:
    """Manage context across multiple MCP servers"""
    
    def __init__(self):
        self.clients = {}  # server_name -> client
        self.context = {}  # shared context
    
    async def add_server(self, name: str, url: str) -> None:
        """Register MCP server"""
        client = Client()
        await client.connect(url)
        self.clients[name] = client
    
    async def get_context_from_server(
        self,
        server_name: str,
        resource_uri: str
    ) -> Dict:
        """Get resource from specific server"""
        if server_name not in self.clients:
            raise ValueError(f"Server not found: {server_name}")
        
        client = self.clients[server_name]
        resource = await client.get_resource(resource_uri)
        
        # Store in shared context
        self.context[resource_uri] = resource.contents
        
        return json.loads(resource.contents)
    
    async def aggregate_context(
        self,
        requests: List[tuple]  # [(server_name, resource_uri), ...]
    ) -> Dict:
        """Get context from multiple servers"""
        
        results = {}
        for server_name, resource_uri in requests:
            results[resource_uri] = await self.get_context_from_server(
                server_name,
                resource_uri
            )
        
        return results

# Usage
manager = MultiServerContextManager()

# Register servers
await manager.add_server("database", "http://localhost:8001")
await manager.add_server("file", "http://localhost:8002")
await manager.add_server("api", "http://localhost:8003")

# Get aggregated context
context = await manager.aggregate_context([
    ("database", "database://users/user123"),
    ("file", "file://config/user_settings.json"),
    ("api", "api://profile/user123")
])

print(context)
```

---

## Advanced Patterns

### Pattern 1: Context Filtering

```python
class ContextFilter:
    """Filter context based on rules"""
    
    def __init__(self):
        self.rules = []
    
    def add_rule(self, rule_name: str, predicate, transformer=None):
        """Add filtering rule"""
        self.rules.append({
            "name": rule_name,
            "predicate": predicate,
            "transformer": transformer or (lambda x: x)
        })
    
    def apply(self, context: Dict) -> Dict:
        """Apply all rules to context"""
        filtered = context.copy()
        
        for rule in self.rules:
            if rule["predicate"](filtered):
                filtered = rule["transformer"](filtered)
        
        return filtered

# Usage
filter = ContextFilter()

# Only include sensitive data if user is admin
filter.add_rule(
    "admin_only",
    lambda ctx: ctx.get("user_role") != "admin",
    lambda ctx: {k: v for k, v in ctx.items() if k not in ["salary", "ssn"]}
)

# Remove deprecated fields
filter.add_rule(
    "remove_deprecated",
    lambda ctx: "legacy_field" in ctx,
    lambda ctx: {k: v for k, v in ctx.items() if k != "legacy_field"}
)

filtered_context = filter.apply(user_context)
```

### Pattern 2: Context Caching with Invalidation

```python
from datetime import datetime, timedelta
import asyncio

class CachedContext:
    """Cache context with TTL and invalidation"""
    
    def __init__(self, ttl_seconds: int = 300):
        self.cache = {}
        self.ttl = ttl_seconds
        self.invalidation_listeners = {}
    
    async def get_or_fetch(
        self,
        key: str,
        fetch_fn
    ):
        """Get cached context or fetch new"""
        
        # Check cache
        if key in self.cache:
            entry = self.cache[key]
            age = datetime.now() - entry["timestamp"]
            if age < timedelta(seconds=self.ttl):
                return entry["data"]
        
        # Fetch new
        data = await fetch_fn()
        self.cache[key] = {
            "data": data,
            "timestamp": datetime.now()
        }
        
        return data
    
    async def invalidate(self, key: str):
        """Invalidate cache entry"""
        if key in self.cache:
            del self.cache[key]
            
            # Notify listeners
            if key in self.invalidation_listeners:
                for listener in self.invalidation_listeners[key]:
                    await listener()
    
    def on_invalidate(self, key: str, listener):
        """Register invalidation listener"""
        if key not in self.invalidation_listeners:
            self.invalidation_listeners[key] = []
        self.invalidation_listeners[key].append(listener)
```

### Pattern 3: Context Transactions

```python
from enum import Enum

class TransactionStatus(Enum):
    PENDING = "pending"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"

class ContextTransaction:
    """ACID-like context transactions"""
    
    def __init__(self):
        self.status = TransactionStatus.PENDING
        self.original_context = {}
        self.current_context = {}
        self.changes = []
    
    def begin(self, context: Dict):
        """Begin transaction"""
        self.original_context = json.loads(json.dumps(context))
        self.current_context = json.loads(json.dumps(context))
        self.changes = []
        self.status = TransactionStatus.PENDING
    
    def update(self, key: str, value: Any):
        """Update value in transaction"""
        if self.status != TransactionStatus.PENDING:
            raise RuntimeError("Transaction not active")
        
        old_value = self.current_context.get(key)
        self.current_context[key] = value
        self.changes.append({
            "key": key,
            "old_value": old_value,
            "new_value": value
        })
    
    def commit(self) -> Dict:
        """Commit transaction"""
        self.status = TransactionStatus.COMMITTED
        return self.current_context
    
    def rollback(self) -> Dict:
        """Rollback transaction"""
        self.status = TransactionStatus.ROLLED_BACK
        return self.original_context
    
    def get_changes(self) -> List:
        """Get all changes in transaction"""
        return self.changes

# Usage
tx = ContextTransaction()
tx.begin({"count": 0, "status": "pending"})

tx.update("count", 1)
tx.update("status", "processing")

# Verify changes before commit
if len(tx.get_changes()) > 0:
    result = tx.commit()
    print(result)  # {"count": 1, "status": "processing"}
```

---

## Best Practices

1. **Minimize Context**: Only share necessary data
2. **Version Everything**: Track context changes
3. **Cache Wisely**: Balance performance and staleness
4. **Validate**: Ensure context is always consistent
5. **Document**: Clear resource definitions
6. **Test**: Verify context flows correctly
7. **Monitor**: Track context usage patterns
8. **Secure**: Protect sensitive context data

---

## Next Steps

- 📖 Read: [04_Agent_Communication.md](04_Agent_Communication.md)
- 💻 Practice: Build context-aware tools in the mini project
