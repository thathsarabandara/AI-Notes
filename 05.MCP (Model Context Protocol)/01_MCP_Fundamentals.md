# MCP (Model Context Protocol) — Fundamentals

## Table of Contents
1. [What is MCP?](#what-is-mcp)
2. [Why MCP Matters](#why-mcp-matters)
3. [MCP Architecture](#mcp-architecture)
4. [Core Concepts](#core-concepts)
5. [MCP vs Other Protocols](#mcp-vs-other-protocols)
6. [Getting Started](#getting-started)

---

## What is MCP?

### Definition
**Model Context Protocol (MCP)** is a standardized protocol for integrating external tools, data sources, and services with AI models. It enables seamless communication between:
- AI models (Claude, GPT, etc.)
- LLM applications
- External tools and services
- Data repositories

### Simple Analogy
Think of MCP as a **standardized plug-and-play system** for AI applications:
- Before MCP: Each AI tool needed custom integration → fragmented ecosystem
- With MCP: Use a standard interface → plug in any tool compatible with MCP

### Official Definition
MCP is an **open protocol** that allows applications to safely expose tools, data, and services to Claude and other AI models in a consistent, interoperable way.

---

## Why MCP Matters

### Problems MCP Solves

#### 1. **Integration Fragmentation**
```
Before MCP:
- Tool A → Custom wrapper for ChatGPT
- Tool B → Custom wrapper for Claude
- Tool C → Custom wrapper for Gemini
- Each requires different code, different testing
```

```
With MCP:
- Tool A → MCP adapter (works everywhere)
- Tool B → MCP adapter (works everywhere)
- Tool C → MCP adapter (works everywhere)
```

#### 2. **Security & Sandboxing**
- MCP provides clear boundaries between AI models and external systems
- Each tool runs in isolated process
- Only exposed capabilities can be accessed

#### 3. **Standardization**
- No need to learn different integration patterns
- One standard = one set of best practices
- Easier collaboration across teams

### Real-World Use Cases

1. **Code Analysis Agents**
   - Access to git repositories
   - Code linting tools
   - Testing frameworks
   - All exposed via MCP

2. **Data Query Agents**
   - Connect to databases
   - Data warehouses
   - APIs
   - Consistent interface for all

3. **Autonomous Workflows**
   - Scheduling systems
   - Email/communication tools
   - File management
   - CRM systems

4. **AI Assistants**
   - Document processing
   - Web scraping
   - Internal tool access
   - Knowledge base queries

---

## MCP Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────┐
│                    AI Model/LLM                          │
│                   (Claude, GPT, etc.)                    │
└────────────────────────┬────────────────────────────────┘
                         │
                    MCP Protocol
                    (Standardized)
                         │
        ┌────────────────┼────────────────┐
        │                │                │
    ┌───▼───┐       ┌────▼─────┐     ┌──▼───────┐
    │ Tool 1│       │  Tool 2   │     │  Tool N  │
    │(MCP   │       │  (MCP     │     │  (MCP    │
    │Server)│       │  Server)  │     │  Server) │
    └───────┘       └───────────┘     └──────────┘
        │                │                │
    ┌───▼────┐       ┌───▼────┐     ┌───▼────┐
    │Database│       │File FS │     │Web API │
    │        │       │        │     │        │
    └────────┘       └────────┘     └────────┘
```

### Key Components

#### 1. **MCP Client**
- Runs within the AI application
- Sends requests to MCP servers
- Handles tool invocation
- Manages context

#### 2. **MCP Server**
- Exposes tools and resources
- Listens for client requests
- Executes operations
- Returns results

#### 3. **Transport Layer**
- Handles communication (stdio, HTTP, WebSocket)
- Manages message serialization
- Ensures reliable delivery

#### 4. **Protocol Definition**
- Standardized message format
- Tool/resource discovery
- Error handling
- Context management

---

## Core Concepts

### 1. **Resources**
Represent data sources that MCP servers expose.

**Examples:**
- Database tables
- File system paths
- API endpoints
- Git repositories

**Key Features:**
- Read-only or read-write access
- Fine-grained permissions
- Content caching support
- Subscription support

### 2. **Tools**
Functions that AI models can call to perform actions.

**Structure:**
```json
{
  "name": "create_task",
  "description": "Create a new task in the system",
  "inputSchema": {
    "type": "object",
    "properties": {
      "title": {"type": "string"},
      "priority": {"type": "string", "enum": ["low", "medium", "high"]}
    },
    "required": ["title"]
  }
}
```

**Tool Categories:**
- Action tools (create, update, delete)
- Query tools (search, list, get)
- Analysis tools (calculate, predict)
- Transformation tools (convert, format)

### 3. **Prompts**
Reusable prompt templates that guide AI behavior.

**Use Cases:**
- System prompts for specific domains
- Task-specific instructions
- Few-shot examples
- Safety guidelines

### 4. **Sampling**
AI models requesting context or clarification.

**Workflow:**
1. Model needs more context
2. Model sends sampling request
3. MCP client provides information
4. Model continues reasoning

---

## MCP vs Other Protocols

### Comparison with Alternative Approaches

| Feature | MCP | OpenAI Plugins | Custom APIs | LangChain |
|---------|-----|-----------------|-------------|-----------|
| **Standardization** | Yes, emerging standard | Proprietary | None | Framework-specific |
| **Multi-model support** | Yes (Claude, others) | OpenAI only | Manual | LangChain only |
| **Security isolation** | Built-in | Plugin sandbox | Varies | Depends |
| **Tool discovery** | Automatic | Manual registration | Manual | Manual |
| **Context sharing** | First-class | Limited | Custom | Framework bound |
| **Ease of integration** | High | Medium | Low | Medium |

### Why Choose MCP?

✅ **Interoperability**: Works with multiple AI models  
✅ **Security**: Built-in isolation and permissions  
✅ **Standardization**: One protocol for all use cases  
✅ **Scalability**: Designed for many tools  
✅ **Future-proof**: Industry-backed standard  

---

## Getting Started

### Prerequisites
- Basic understanding of APIs and HTTP
- Familiarity with JSON
- Basic Python or TypeScript knowledge
- Understanding of AI/LLM concepts

### MCP Ecosystem

#### Official Implementations
1. **Claude SDK** - MCP client built-in
2. **OpenAI Adapter** - Bridge to OpenAI
3. **Anthropic Tools** - Tool standardization

#### Community Servers
- Database adapters
- File system accessors
- Web scraping tools
- Git integration
- Cloud service connectors

### Installation & Setup

#### Install MCP SDK
```bash
# Python
pip install mcp

# Node.js
npm install @modelcontextprotocol/sdk
```

#### Basic Server Setup (Python)
```python
from mcp.server import Server
from mcp.types import Tool, Resource

# Create server
server = Server("my-app")

# Define a tool
@server.tool()
async def get_weather(location: str) -> str:
    """Get weather for a location"""
    return f"Weather for {location}: Sunny, 72°F"

# Run server
server.run()
```

#### Basic Client Setup (Python)
```python
from mcp.client import Client

# Create client
client = Client()

# Connect to server
await client.connect("http://localhost:8000")

# Call tool
result = await client.call_tool("get_weather", {"location": "NYC"})
print(result)
```

---

## MCP Maturity Levels

### Level 1: Basics
- ✅ Connect client to server
- ✅ Expose simple tools
- ✅ Handle basic errors
- ✅ Understand message format

### Level 2: Intermediate
- ✅ Implement resources
- ✅ Handle context
- ✅ Use prompts
- ✅ Manage multiple tools

### Level 3: Advanced
- ✅ Implement sampling
- ✅ Complex context sharing
- ✅ Performance optimization
- ✅ Multi-server coordination

### Level 4: Expert
- ✅ Build sophisticated agents
- ✅ Implement custom protocols
- ✅ Distributed systems
- ✅ Production deployments

---

## Key Takeaways

1. **MCP is a standardized protocol** for connecting AI models with tools and data
2. **Solves fragmentation** by providing one interface for all integrations
3. **Built-in security** with process isolation and permission management
4. **Three core abstractions**: Resources, Tools, and Prompts
5. **Industry standard** backed by Anthropic and community

---

## Next Steps

- 📖 Read: [02_Tool_Calling_in_MCP.md](02_Tool_Calling_in_MCP.md)
- 📖 Read: [03_Context_Sharing.md](03_Context_Sharing.md)
- 💻 Build: Start with simple tools and gradually increase complexity
