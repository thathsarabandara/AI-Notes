# Agent Communication via MCP

## Table of Contents
1. [Multi-Agent Architecture](#multi-agent-architecture)
2. [Agent Communication Patterns](#agent-communication-patterns)
3. [Message Protocols](#message-protocols)
4. [Coordination & Orchestration](#coordination--orchestration)
5. [Distributed Agents](#distributed-agents)
6. [Consensus & Conflict Resolution](#consensus--conflict-resolution)

---

## Multi-Agent Architecture

### What is a Multi-Agent System?

A **multi-agent system** is a collection of autonomous agents that work together to accomplish shared goals.

**Characteristics:**
- **Autonomy**: Each agent makes own decisions
- **Decentralization**: No single point of control
- **Heterogeneity**: Different agent types with different capabilities
- **Communication**: Agents exchange information
- **Cooperation**: Work toward common objectives

### Architecture Patterns

#### Pattern 1: Hub-and-Spoke

```
┌──────────┐
│  Agent 1 │
└────┬─────┘
     │
     ├──────┐
     │      │
┌────▼──────▼───┐
│   Coordinator  │
└────▲──────▲───┘
     │      │
┌────┴──────┴───┐
│  Agent 2 │ Agent 3 │
└─────────────────┘
```

One central coordinator manages all agents.

```python
class Coordinator:
    """Central hub for agent coordination"""
    
    def __init__(self):
        self.agents = {}
        self.message_queue = asyncio.Queue()
        self.task_assignments = {}
    
    def register_agent(self, agent_id: str, agent):
        """Register new agent"""
        self.agents[agent_id] = agent
    
    async def dispatch_task(
        self,
        agent_id: str,
        task: Dict
    ):
        """Assign task to specific agent"""
        agent = self.agents.get(agent_id)
        if not agent:
            raise ValueError(f"Agent not found: {agent_id}")
        
        task_id = str(uuid.uuid4())
        self.task_assignments[task_id] = {
            "agent_id": agent_id,
            "task": task,
            "status": "pending"
        }
        
        result = await agent.execute(task)
        self.task_assignments[task_id]["status"] = "completed"
        self.task_assignments[task_id]["result"] = result
        
        return result
```

#### Pattern 2: Peer-to-Peer

```
    Agent 1 ─────── Agent 2
       │  \        / │
       │   \      /  │
       │    \    /   │
       └─────Agent 3─┘
```

Agents communicate directly with each other.

```python
class PeerAgent:
    """Agent that communicates with peers"""
    
    def __init__(self, agent_id: str):
        self.id = agent_id
        self.peers = {}  # peer_id -> peer_agent
        self.message_handlers = {}
    
    def register_peer(self, peer_id: str, peer_agent):
        """Register peer agent"""
        self.peers[peer_id] = peer_agent
    
    async def send_message(
        self,
        peer_id: str,
        message: Dict
    ) -> Dict:
        """Send message to peer"""
        peer = self.peers.get(peer_id)
        if not peer:
            raise ValueError(f"Peer not found: {peer_id}")
        
        return await peer.receive_message(self.id, message)
    
    async def broadcast_message(self, message: Dict):
        """Send message to all peers"""
        tasks = [
            self.send_message(peer_id, message)
            for peer_id in self.peers
        ]
        return await asyncio.gather(*tasks)
```

#### Pattern 3: Hierarchical

```
        ┌─────────────┐
        │ Boss Agent  │
        └──────┬──────┘
               │
        ┌──────┴──────┐
        │             │
    ┌───▼───┐     ┌──▼────┐
    │Manager│     │Manager2│
    └───┬───┘     └──┬─────┘
        │            │
    ┌───┴────┬───┐   │
    │        │   │   │
  ┌─▼──┐ ┌──▼──┐ ┌─▼──┐
  │Work│ │Work2│ │Work3│
  │er1 │ │     │ │     │
  └────┘ └─────┘ └─────┘
```

Hierarchy with delegation and supervision.

```python
class SupervisorAgent:
    """Agent that supervises subordinates"""
    
    def __init__(self, agent_id: str):
        self.id = agent_id
        self.subordinates = {}
        self.parent = None
    
    def add_subordinate(self, subordinate):
        """Add agent under supervision"""
        self.subordinates[subordinate.id] = subordinate
        subordinate.set_supervisor(self)
    
    async def delegate_task(
        self,
        task: Dict,
        preferred_subordinate: str = None
    ) -> Dict:
        """Delegate task to best subordinate"""
        
        if preferred_subordinate:
            sub = self.subordinates.get(preferred_subordinate)
            if sub:
                return await sub.execute(task)
        
        # Find best subordinate (by load, capability, etc.)
        best_sub = self._find_best_subordinate()
        return await best_sub.execute(task)
    
    def _find_best_subordinate(self):
        """Find subordinate with lowest load"""
        return min(
            self.subordinates.values(),
            key=lambda s: s.get_current_load()
        )
```

---

## Agent Communication Patterns

### Pattern 1: Request-Reply

Synchronous communication: Agent A sends request, waits for reply.

```python
class RequestReplyAgent:
    """Agent using request-reply pattern"""
    
    async def send_request(
        self,
        target_agent_id: str,
        request: Dict,
        timeout: int = 30
    ) -> Dict:
        """Send request and wait for reply"""
        
        request["request_id"] = str(uuid.uuid4())
        
        try:
            reply = await asyncio.wait_for(
                self._wait_for_reply(request["request_id"]),
                timeout=timeout
            )
            return reply
        except asyncio.TimeoutError:
            raise TimeoutError(f"No reply from {target_agent_id}")
    
    async def _wait_for_reply(self, request_id: str):
        """Wait for reply to specific request"""
        while True:
            reply = await self.reply_queue.get()
            if reply.get("response_to") == request_id:
                return reply
            else:
                # Put back in queue for other requests
                await self.reply_queue.put(reply)
```

### Pattern 2: Publish-Subscribe

Asynchronous event-based communication.

```python
from typing import Callable, List

class PubSubAgent:
    """Agent using publish-subscribe pattern"""
    
    def __init__(self, agent_id: str):
        self.id = agent_id
        self.subscribers = {}  # event_type -> list of handlers
        self.publishers = {}   # event_type -> event_data
    
    def subscribe(
        self,
        event_type: str,
        handler: Callable
    ):
        """Subscribe to events"""
        if event_type not in self.subscribers:
            self.subscribers[event_type] = []
        self.subscribers[event_type].append(handler)
    
    async def publish(self, event_type: str, event_data: Dict):
        """Publish event"""
        
        # Store event
        if event_type not in self.publishers:
            self.publishers[event_type] = []
        self.publishers[event_type].append(event_data)
        
        # Notify subscribers
        handlers = self.subscribers.get(event_type, [])
        tasks = [handler(event_data) for handler in handlers]
        await asyncio.gather(*tasks, return_exceptions=True)

# Usage
agent1 = PubSubAgent("agent1")
agent2 = PubSubAgent("agent2")

# Agent 2 subscribes to agent 1's events
async def handle_status_event(event):
    print(f"Received status: {event}")

agent1.subscribe("status_change", handle_status_event)

# Agent 1 publishes event
await agent1.publish("status_change", {
    "source": "agent1",
    "status": "processing",
    "progress": 50
})
```

### Pattern 3: FIPA Contract Net Protocol

Agents negotiate to achieve task allocation.

```python
from enum import Enum
from datetime import datetime

class ContractState(Enum):
    CALL_FOR_PROPOSAL = "cfp"
    PROPOSAL = "proposal"
    ACCEPTANCE = "acceptance"
    REJECTION = "rejection"
    COMPLETION = "completion"

class ContractNetAgent:
    """Agent using FIPA contract net protocol"""
    
    async def call_for_proposals(
        self,
        task: Dict,
        contractor_ids: List[str]
    ) -> Dict:
        """Manager calls for proposals"""
        
        task_id = str(uuid.uuid4())
        proposals = []
        
        # Send CFP to contractors
        cfp_tasks = [
            self._send_cfp(contractor_id, task_id, task)
            for contractor_id in contractor_ids
        ]
        
        # Collect proposals with timeout
        proposals = await asyncio.wait_for(
            asyncio.gather(*cfp_tasks, return_exceptions=True),
            timeout=30
        )
        
        # Evaluate proposals
        best_proposal = self._evaluate_proposals(proposals)
        
        # Accept best, reject others
        if best_proposal:
            await self._accept_proposal(best_proposal)
            others = [p for p in proposals if p != best_proposal]
            for prop in others:
                await self._reject_proposal(prop)
        
        return best_proposal
    
    async def _send_cfp(self, contractor_id, task_id, task):
        """Send Call For Proposal"""
        # Send request and wait for proposal
        return await self._wait_for_proposal(contractor_id, task_id)
    
    def _evaluate_proposals(self, proposals) -> Dict:
        """Evaluate all proposals and select best"""
        return min(
            [p for p in proposals if p and p.get("valid")],
            key=lambda p: p.get("cost", float('inf')),
            default=None
        )
    
    async def _accept_proposal(self, proposal):
        """Accept winning proposal"""
        await self._notify_contractor(
            proposal["contractor_id"],
            ContractState.ACCEPTANCE
        )
    
    async def _reject_proposal(self, proposal):
        """Reject proposal"""
        await self._notify_contractor(
            proposal["contractor_id"],
            ContractState.REJECTION
        )

# Contractor Agent
class ContractorAgent:
    """Agent that responds to contract proposals"""
    
    async def receive_cfp(
        self,
        task_id: str,
        task: Dict
    ) -> Dict:
        """Receive call for proposal"""
        
        # Evaluate if we can do it
        if self._can_execute(task):
            # Calculate cost and time
            cost = self._calculate_cost(task)
            estimated_time = self._estimate_time(task)
            
            return {
                "task_id": task_id,
                "contractor_id": self.id,
                "valid": True,
                "cost": cost,
                "estimated_time": estimated_time
            }
        else:
            return {
                "task_id": task_id,
                "contractor_id": self.id,
                "valid": False,
                "reason": "Insufficient resources"
            }
```

---

## Message Protocols

### Message Structure

```python
from dataclasses import dataclass
from typing import Optional, Dict, Any
from datetime import datetime

@dataclass
class AgentMessage:
    """Standard message format for agent communication"""
    
    message_id: str          # Unique identifier
    sender_id: str          # Who sent it
    recipient_id: str       # Who receives it
    message_type: str       # Type of message
    content: Dict[str, Any] # Message content
    timestamp: datetime     # When sent
    
    # Optional fields
    correlation_id: Optional[str] = None  # Links to related messages
    reply_to: Optional[str] = None        # Message this replies to
    priority: int = 5                     # 1-10, higher = more important
    ttl: int = 300                        # Time to live in seconds
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "message_type": self.message_type,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "reply_to": self.reply_to,
            "priority": self.priority,
            "ttl": self.ttl
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        """Create from dictionary"""
        return cls(
            message_id=data["message_id"],
            sender_id=data["sender_id"],
            recipient_id=data["recipient_id"],
            message_type=data["message_type"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            correlation_id=data.get("correlation_id"),
            reply_to=data.get("reply_to"),
            priority=data.get("priority", 5),
            ttl=data.get("ttl", 300)
        )
```

### Message Types

```python
class MessageType:
    """Standard message types"""
    
    # Requests
    REQUEST = "request"
    QUERY = "query"
    COMMAND = "command"
    
    # Responses
    REPLY = "reply"
    RESULT = "result"
    ERROR = "error"
    
    # Events
    INFORM = "inform"
    NOTIFY = "notify"
    
    # Negotiation
    PROPOSAL = "proposal"
    ACCEPT = "accept"
    REJECT = "reject"
    
    # Lifecycle
    SUBSCRIBE = "subscribe"
    UNSUBSCRIBE = "unsubscribe"
```

### Message Routing

```python
class MessageRouter:
    """Route messages between agents"""
    
    def __init__(self):
        self.agents = {}
        self.message_log = []
    
    def register_agent(self, agent_id: str, agent):
        """Register agent for routing"""
        self.agents[agent_id] = agent
    
    async def route_message(self, message: AgentMessage):
        """Route message to recipient"""
        
        # Log message
        self.message_log.append(message.to_dict())
        
        # Find recipient
        recipient = self.agents.get(message.recipient_id)
        if not recipient:
            raise ValueError(f"Unknown recipient: {message.recipient_id}")
        
        # Check TTL
        age = datetime.now() - message.timestamp
        if age.total_seconds() > message.ttl:
            raise TimeoutError(f"Message expired: {message.message_id}")
        
        # Deliver message
        await recipient.handle_message(message)
```

---

## Coordination & Orchestration

### Task Orchestration

```python
class TaskOrchestrator:
    """Orchestrate complex multi-agent tasks"""
    
    def __init__(self):
        self.agents = {}
        self.workflows = {}
    
    async def execute_workflow(
        self,
        workflow_id: str,
        steps: List[Dict]
    ) -> Dict:
        """Execute workflow with multiple steps"""
        
        results = {}
        context = {}
        
        for i, step in enumerate(steps):
            step_id = step.get("id", f"step_{i}")
            agent_id = step.get("agent_id")
            task = step.get("task")
            
            # Add context to task
            task["context"] = context
            
            # Execute task
            agent = self.agents[agent_id]
            result = await agent.execute(task)
            
            # Store result
            results[step_id] = result
            
            # Update context for next step
            if step.get("context_merge"):
                context.update(result)
        
        return results

# Example workflow
workflow = [
    {
        "id": "fetch_data",
        "agent_id": "data_agent",
        "task": {"action": "fetch", "source": "database"},
        "context_merge": True
    },
    {
        "id": "process_data",
        "agent_id": "processor_agent",
        "task": {"action": "process"},
        "context_merge": True
    },
    {
        "id": "store_results",
        "agent_id": "storage_agent",
        "task": {"action": "store"}
    }
]
```

### Dependency Management

```python
import networkx as nx

class DependencyGraph:
    """Manage task dependencies"""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.tasks = {}
    
    def add_task(self, task_id: str, task: Dict, depends_on: List[str] = None):
        """Add task with dependencies"""
        self.tasks[task_id] = task
        self.graph.add_node(task_id)
        
        if depends_on:
            for dep in depends_on:
                self.graph.add_edge(dep, task_id)
    
    def get_ready_tasks(self, completed: set) -> List[str]:
        """Get tasks that can be executed now"""
        ready = []
        for task_id in self.graph.nodes():
            if task_id not in completed:
                # Check if all dependencies are completed
                dependencies = list(self.graph.predecessors(task_id))
                if all(dep in completed for dep in dependencies):
                    ready.append(task_id)
        return ready
    
    def has_cycles(self) -> bool:
        """Check for circular dependencies"""
        return not nx.is_directed_acyclic_graph(self.graph)
    
    def topological_sort(self) -> List[str]:
        """Get execution order"""
        if self.has_cycles():
            raise ValueError("Circular dependencies detected")
        return list(nx.topological_sort(self.graph))
```

---

## Distributed Agents

### Agent Communication Over Network

```python
import aiohttp
import json

class RemoteAgentClient:
    """Communicate with remote agents over HTTP"""
    
    def __init__(self, agent_id: str, base_url: str):
        self.agent_id = agent_id
        self.base_url = base_url
    
    async def send_message(
        self,
        target_agent_id: str,
        message: AgentMessage
    ) -> Dict:
        """Send message to remote agent"""
        
        url = f"{self.base_url}/agents/{target_agent_id}/messages"
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                json=message.to_dict(),
                timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Message delivery failed: {resp.status}")
                return await resp.json()
    
    async def broadcast(
        self,
        agent_ids: List[str],
        message: AgentMessage
    ) -> Dict[str, Dict]:
        """Broadcast message to multiple agents"""
        
        tasks = [
            self.send_message(agent_id, message)
            for agent_id in agent_ids
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return {
            agent_id: result
            for agent_id, result in zip(agent_ids, results)
        }
```

### Service Discovery

```python
class ServiceRegistry:
    """Discover and locate agent services"""
    
    def __init__(self):
        self.services = {}  # service_name -> list of providers
    
    def register_service(
        self,
        service_name: str,
        agent_id: str,
        endpoint: str,
        capabilities: Dict = None
    ):
        """Register agent as service provider"""
        
        if service_name not in self.services:
            self.services[service_name] = []
        
        self.services[service_name].append({
            "agent_id": agent_id,
            "endpoint": endpoint,
            "capabilities": capabilities or {},
            "registered_at": datetime.now()
        })
    
    def find_service(
        self,
        service_name: str,
        required_capabilities: Dict = None
    ) -> Dict:
        """Find service provider"""
        
        providers = self.services.get(service_name, [])
        
        if not providers:
            raise ValueError(f"No providers for: {service_name}")
        
        # Filter by capabilities
        if required_capabilities:
            providers = [
                p for p in providers
                if self._matches_capabilities(
                    p["capabilities"],
                    required_capabilities
                )
            ]
        
        if not providers:
            raise ValueError(f"No matching providers for: {service_name}")
        
        # Return best provider (could use load balancing)
        return providers[0]
    
    @staticmethod
    def _matches_capabilities(
        provider_caps: Dict,
        required_caps: Dict
    ) -> bool:
        """Check if provider has required capabilities"""
        for cap, required_value in required_caps.items():
            if provider_caps.get(cap) != required_value:
                return False
        return True
```

---

## Consensus & Conflict Resolution

### Voting Mechanism

```python
from enum import Enum

class VoteResult(Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    ABSTAINED = "abstained"

class VotingAgent:
    """Agent that participates in voting"""
    
    async def vote(
        self,
        proposal_id: str,
        proposal: Dict
    ) -> VoteResult:
        """Vote on proposal"""
        
        score = self._evaluate_proposal(proposal)
        
        if score > 0.7:
            return VoteResult.APPROVED
        elif score < 0.3:
            return VoteResult.REJECTED
        else:
            return VoteResult.ABSTAINED
    
    def _evaluate_proposal(self, proposal: Dict) -> float:
        """Evaluate proposal (0-1 scale)"""
        # Custom evaluation logic per agent
        pass

class VotingCoordinator:
    """Coordinate voting among agents"""
    
    async def call_vote(
        self,
        proposal_id: str,
        proposal: Dict,
        voting_agents: List[VotingAgent],
        threshold: float = 0.5
    ) -> bool:
        """Call for votes on proposal"""
        
        votes = await asyncio.gather(
            *[agent.vote(proposal_id, proposal) for agent in voting_agents],
            return_exceptions=True
        )
        
        approved = sum(
            1 for v in votes if v == VoteResult.APPROVED
        )
        approval_rate = approved / len(voting_agents)
        
        return approval_rate >= threshold
```

### Conflict Resolution

```python
class ConflictResolver:
    """Resolve conflicts between agents"""
    
    async def resolve_resource_conflict(
        self,
        resource_id: str,
        requesting_agents: List[str],
        request_priorities: Dict[str, int]
    ) -> Dict:
        """Resolve conflict over resource"""
        
        # Get priorities
        priorities = [
            (agent_id, request_priorities.get(agent_id, 0))
            for agent_id in requesting_agents
        ]
        
        # Sort by priority
        priorities.sort(key=lambda x: x[1], reverse=True)
        
        # Allocate to highest priority
        winner = priorities[0][0]
        losers = [p[0] for p in priorities[1:]]
        
        return {
            "resource_id": resource_id,
            "winner": winner,
            "losers": losers,
            "allocated_at": datetime.now().isoformat()
        }
    
    async def mediate_disagreement(
        self,
        agent_1: str,
        agent_2: str,
        issue: Dict
    ) -> Dict:
        """Mediate disagreement between two agents"""
        
        # Get both perspectives
        view_1 = await self._get_agent_perspective(agent_1, issue)
        view_2 = await self._get_agent_perspective(agent_2, issue)
        
        # Find common ground
        common_ground = self._find_common_ground(view_1, view_2)
        
        if common_ground:
            return {
                "resolution": "agreement",
                "common_ground": common_ground
            }
        
        # Escalate or use tiebreaker
        return {
            "resolution": "escalated",
            "reason": "No common ground found"
        }
```

---

## Best Practices

1. **Clear Protocols**: Define communication standards
2. **Error Handling**: Handle agent failures gracefully
3. **Timeouts**: Always set communication timeouts
4. **Logging**: Log all inter-agent communication
5. **Testing**: Test communication patterns thoroughly
6. **Monitoring**: Monitor agent health and performance
7. **Graceful Degradation**: Handle partial failures
8. **Security**: Authenticate and authorize messages

---

## Key Takeaways

1. Multi-agent systems enable distributed problem-solving
2. Multiple communication patterns for different use cases
3. Coordination mechanisms essential for complex tasks
4. Proper conflict resolution prevents deadlocks
5. Distributed agents enable scalability

---

## Next Steps

- 📖 Read: All previous MCP documents
- 💻 Practice: Build multi-agent system in mini project
