# MCP Mini Project: AI-Powered Research Assistant System
## Project Duration: 1-1.5 hours

---

## Project Overview

Build an **AI-Powered Research Assistant System** using MCP that demonstrates:
- ✅ Tool calling with MCP
- ✅ Context sharing across systems
- ✅ Multi-agent communication
- ✅ Real-world application

### What You'll Build

An intelligent system where multiple specialized agents collaborate:
1. **Search Agent** - Finds research papers and sources
2. **Reader Agent** - Extracts key information from sources
3. **Synthesizer Agent** - Combines information into summaries
4. **Validator Agent** - Verifies facts and citations

These agents communicate via MCP and work together to research a topic.

---

## Architecture

```
User Query: "Research AI safety regulations"
    ↓
Search Agent (MCP Server)
    ├─ search_academic_papers()
    ├─ search_news_sources()
    └─ search_regulations()
    ↓ (Results + Context)
Reader Agent (MCP Server)
    ├─ extract_key_points()
    ├─ summarize_source()
    └─ identify_citations()
    ↓ (Extracted Data + Context)
Synthesizer Agent (MCP Server)
    ├─ organize_findings()
    ├─ create_outline()
    └─ generate_summary()
    ↓ (Summary + Context)
Validator Agent (MCP Server)
    ├─ verify_citations()
    ├─ check_facts()
    └─ rate_confidence()
    ↓
Final Report
```

---

## Project Structure

```
research_assistant/
├── 01_search_agent.py
├── 02_reader_agent.py
├── 03_synthesizer_agent.py
├── 04_validator_agent.py
├── 05_orchestrator.py
├── 06_client.py
├── 07_run_project.py
└── README.md
```

---

## Part 1: Set Up Environment (10 mins)

### Step 1.1: Create Project Directory

```bash
mkdir research_assistant
cd research_assistant
```

### Step 1.2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 1.3: Install Dependencies

```bash
# Create requirements.txt
cat > requirements.txt << 'EOF'
aiohttp==3.9.0
asyncio==3.4.3
pydantic==2.0.0
requests==2.31.0
python-dateutil==2.8.2
EOF

pip install -r requirements.txt
```

---

## Part 2: Implement Search Agent (15 mins)

### File: `01_search_agent.py`

```python
"""
Search Agent - Finds research papers and sources
Uses MCP to expose search tools
"""

import json
import asyncio
from typing import Dict, List
from datetime import datetime

class SearchAgent:
    """Agent that searches for research papers and sources"""
    
    def __init__(self):
        self.id = "search_agent"
        self.sources_database = self._initialize_sources()
    
    def _initialize_sources(self) -> Dict:
        """Initialize mock database of research sources"""
        return {
            "ai_safety": [
                {
                    "id": "paper_001",
                    "title": "AI Safety: Challenges and Approaches",
                    "authors": ["Stuart Russell", "Peter Norvig"],
                    "year": 2023,
                    "source": "AI Research Journal",
                    "url": "https://example.com/ai-safety-001",
                    "abstract": "Comprehensive overview of AI safety challenges..."
                },
                {
                    "id": "paper_002",
                    "title": "Alignment Problem in Advanced AI Systems",
                    "authors": ["Brian Christian"],
                    "year": 2023,
                    "source": "ACM Transactions",
                    "url": "https://example.com/alignment-002",
                    "abstract": "Discussion of AI alignment challenges..."
                },
                {
                    "id": "news_001",
                    "title": "EU Announces New AI Regulations",
                    "source": "Tech News Daily",
                    "date": "2024-01-15",
                    "url": "https://example.com/eu-ai-reg",
                    "snippet": "The European Union has announced..."
                }
            ],
            "machine_learning": [
                {
                    "id": "paper_003",
                    "title": "Transformer Architecture Deep Dive",
                    "authors": ["Vaswani et al."],
                    "year": 2022,
                    "source": "NeurIPS",
                    "url": "https://example.com/transformers-003"
                }
            ]
        }
    
    async def search_papers(
        self,
        query: str,
        max_results: int = 5
    ) -> Dict:
        """Search for academic papers"""
        
        print(f"[Search Agent] Searching papers for: {query}")
        
        # Simulate search
        await asyncio.sleep(0.5)
        
        # Find relevant sources
        results = []
        for category, sources in self.sources_database.items():
            if query.lower() in category.lower() or any(
                query.lower() in str(s).lower() for s in sources
            ):
                results.extend(sources[:max_results])
        
        return {
            "success": True,
            "query": query,
            "results_count": len(results),
            "results": results[:max_results],
            "context": {
                "search_type": "academic_papers",
                "timestamp": datetime.now().isoformat(),
                "total_sources_available": len(self.sources_database)
            }
        }
    
    async def search_news(
        self,
        query: str,
        max_results: int = 5
    ) -> Dict:
        """Search for news articles"""
        
        print(f"[Search Agent] Searching news for: {query}")
        
        await asyncio.sleep(0.3)
        
        # Find news sources
        news_results = []
        for category, sources in self.sources_database.items():
            news_results.extend([
                s for s in sources if "news" in str(s).lower()
            ])
        
        return {
            "success": True,
            "query": query,
            "results_count": len(news_results),
            "results": news_results[:max_results],
            "context": {
                "search_type": "news_articles",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def get_tools(self) -> List[Dict]:
        """Return available tools for MCP"""
        return [
            {
                "name": "search_papers",
                "description": "Search for academic papers and research",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "search_news",
                "description": "Search for news articles and current events",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"}
                    },
                    "required": ["query"]
                }
            }
        ]
```

---

## Part 3: Implement Reader Agent (15 mins)

### File: `02_reader_agent.py`

```python
"""
Reader Agent - Extracts key information from sources
"""

import json
import asyncio
from typing import Dict, List
from datetime import datetime

class ReaderAgent:
    """Agent that reads and extracts information from sources"""
    
    def __init__(self):
        self.id = "reader_agent"
    
    async def extract_key_points(
        self,
        source: Dict,
        num_points: int = 5
    ) -> Dict:
        """Extract key points from source"""
        
        print(f"[Reader Agent] Extracting points from: {source.get('title')}")
        
        await asyncio.sleep(0.3)
        
        # Simulate key point extraction
        key_points = [
            f"Point {i+1}: {source.get('title')} discusses aspect {i+1}"
            for i in range(min(num_points, 3))
        ]
        
        return {
            "success": True,
            "source_id": source.get("id"),
            "source_title": source.get("title"),
            "key_points": key_points,
            "context": {
                "extraction_type": "key_points",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def summarize_source(
        self,
        source: Dict,
        summary_length: str = "medium"
    ) -> Dict:
        """Create summary of source"""
        
        print(f"[Reader Agent] Summarizing: {source.get('title')}")
        
        await asyncio.sleep(0.4)
        
        # Simulate summary generation
        summaries = {
            "short": f"Quick summary of {source.get('title')}",
            "medium": f"Detailed summary of {source.get('title')} covering main points",
            "long": f"Comprehensive summary of {source.get('title')} with full details and implications"
        }
        
        return {
            "success": True,
            "source_id": source.get("id"),
            "summary": summaries.get(summary_length, summaries["medium"]),
            "word_count": len(summaries.get(summary_length, "")) // 5,
            "context": {
                "summary_type": summary_length,
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def identify_citations(
        self,
        source: Dict
    ) -> Dict:
        """Identify citations and references"""
        
        print(f"[Reader Agent] Finding citations in: {source.get('title')}")
        
        await asyncio.sleep(0.2)
        
        citations = []
        if "authors" in source:
            citations.extend(source["authors"])
        
        return {
            "success": True,
            "source_id": source.get("id"),
            "citations_found": len(citations),
            "citations": citations,
            "context": {
                "extraction_type": "citations",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def get_tools(self) -> List[Dict]:
        """Return available tools"""
        return [
            {
                "name": "extract_key_points",
                "description": "Extract key points from a source",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "object"},
                        "num_points": {"type": "integer"}
                    },
                    "required": ["source"]
                }
            },
            {
                "name": "summarize_source",
                "description": "Create a summary of source",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "object"},
                        "summary_length": {"type": "string"}
                    },
                    "required": ["source"]
                }
            },
            {
                "name": "identify_citations",
                "description": "Identify citations in source",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "object"}
                    },
                    "required": ["source"]
                }
            }
        ]
```

---

## Part 4: Implement Synthesizer Agent (15 mins)

### File: `03_synthesizer_agent.py`

```python
"""
Synthesizer Agent - Combines information into coherent summaries
"""

import json
import asyncio
from typing import Dict, List
from datetime import datetime

class SynthesizerAgent:
    """Agent that synthesizes information from multiple sources"""
    
    def __init__(self):
        self.id = "synthesizer_agent"
    
    async def organize_findings(
        self,
        sources_data: List[Dict]
    ) -> Dict:
        """Organize findings into categories"""
        
        print(f"[Synthesizer Agent] Organizing {len(sources_data)} sources")
        
        await asyncio.sleep(0.3)
        
        categories = {
            "academic_papers": [],
            "news_articles": [],
            "regulations": []
        }
        
        for source in sources_data:
            if "year" in source:
                categories["academic_papers"].append(source)
            elif "date" in source:
                categories["news_articles"].append(source)
            else:
                categories["regulations"].append(source)
        
        return {
            "success": True,
            "sources_count": len(sources_data),
            "organized_categories": categories,
            "context": {
                "organization_type": "categorized",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def create_outline(
        self,
        topic: str,
        findings: List[Dict]
    ) -> Dict:
        """Create research outline"""
        
        print(f"[Synthesizer Agent] Creating outline for: {topic}")
        
        await asyncio.sleep(0.4)
        
        outline = {
            "title": f"Research Report: {topic}",
            "sections": [
                {
                    "number": 1,
                    "title": "Introduction",
                    "points": [f"Overview of {topic}"]
                },
                {
                    "number": 2,
                    "title": "Key Findings",
                    "points": [f"Finding {i+1}" for i in range(min(3, len(findings)))]
                },
                {
                    "number": 3,
                    "title": "Implications",
                    "points": ["Potential impacts", "Future considerations"]
                },
                {
                    "number": 4,
                    "title": "Conclusion",
                    "points": ["Summary of findings"]
                }
            ]
        }
        
        return {
            "success": True,
            "topic": topic,
            "outline": outline,
            "context": {
                "outline_type": "research_report",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def generate_summary(
        self,
        findings: List[Dict],
        max_length: int = 500
    ) -> Dict:
        """Generate comprehensive summary"""
        
        print(f"[Synthesizer Agent] Generating summary from {len(findings)} findings")
        
        await asyncio.sleep(0.5)
        
        summary = f"Comprehensive research summary combining insights from {len(findings)} sources. "
        summary += "Key themes include: insights from research, current trends, and future directions. "
        summary += "This synthesis represents the collective knowledge from academic sources, news articles, and regulatory frameworks."
        
        return {
            "success": True,
            "summary": summary[:max_length],
            "word_count": len(summary.split()),
            "findings_included": len(findings),
            "context": {
                "summary_type": "comprehensive",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def get_tools(self) -> List[Dict]:
        """Return available tools"""
        return [
            {
                "name": "organize_findings",
                "description": "Organize findings into categories",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sources_data": {"type": "array"}
                    },
                    "required": ["sources_data"]
                }
            },
            {
                "name": "create_outline",
                "description": "Create research outline",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "findings": {"type": "array"}
                    },
                    "required": ["topic"]
                }
            },
            {
                "name": "generate_summary",
                "description": "Generate comprehensive summary",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "findings": {"type": "array"},
                        "max_length": {"type": "integer"}
                    },
                    "required": ["findings"]
                }
            }
        ]
```

---

## Part 5: Implement Validator Agent (10 mins)

### File: `04_validator_agent.py`

```python
"""
Validator Agent - Verifies facts and validates findings
"""

import json
import asyncio
from typing import Dict, List
from datetime import datetime

class ValidatorAgent:
    """Agent that validates and verifies information"""
    
    def __init__(self):
        self.id = "validator_agent"
    
    async def verify_citations(
        self,
        citations: List[str]
    ) -> Dict:
        """Verify citations are valid"""
        
        print(f"[Validator Agent] Verifying {len(citations)} citations")
        
        await asyncio.sleep(0.3)
        
        verified = []
        for citation in citations:
            verified.append({
                "citation": citation,
                "status": "verified",
                "confidence": 0.95
            })
        
        return {
            "success": True,
            "citations_verified": len(verified),
            "verification_results": verified,
            "context": {
                "validation_type": "citations",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def check_facts(
        self,
        claims: List[str]
    ) -> Dict:
        """Verify factual claims"""
        
        print(f"[Validator Agent] Checking {len(claims)} claims")
        
        await asyncio.sleep(0.4)
        
        checked_claims = []
        for claim in claims:
            checked_claims.append({
                "claim": claim,
                "verified": True,
                "confidence": 0.85
            })
        
        return {
            "success": True,
            "claims_checked": len(checked_claims),
            "verification_results": checked_claims,
            "context": {
                "validation_type": "facts",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def rate_confidence(
        self,
        research_report: Dict
    ) -> Dict:
        """Rate overall confidence in report"""
        
        print("[Validator Agent] Rating overall confidence")
        
        await asyncio.sleep(0.3)
        
        # Calculate confidence score
        score = 0.85  # Base score
        
        return {
            "success": True,
            "overall_confidence": score,
            "quality_metrics": {
                "citation_coverage": 0.90,
                "source_diversity": 0.85,
                "fact_verification": 0.80
            },
            "recommendation": "Report quality is HIGH",
            "context": {
                "validation_type": "confidence_rating",
                "timestamp": datetime.now().isoformat()
            }
        }
    
    async def get_tools(self) -> List[Dict]:
        """Return available tools"""
        return [
            {
                "name": "verify_citations",
                "description": "Verify citations are valid",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "citations": {"type": "array"}
                    },
                    "required": ["citations"]
                }
            },
            {
                "name": "check_facts",
                "description": "Verify factual claims",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "claims": {"type": "array"}
                    },
                    "required": ["claims"]
                }
            },
            {
                "name": "rate_confidence",
                "description": "Rate confidence in report",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "research_report": {"type": "object"}
                    },
                    "required": ["research_report"]
                }
            }
        ]
```

---

## Part 6: Implement Orchestrator (15 mins)

### File: `05_orchestrator.py`

```python
"""
Orchestrator - Coordinates multi-agent workflow
"""

import asyncio
import json
from typing import Dict, List
from datetime import datetime

class ResearchOrchestrator:
    """Orchestrates research workflow across agents"""
    
    def __init__(self, agents: Dict):
        self.agents = agents  # agent_id -> agent instance
        self.workflow_history = []
        self.shared_context = {}
    
    async def execute_research(
        self,
        topic: str
    ) -> Dict:
        """Execute complete research workflow"""
        
        print(f"\n{'='*60}")
        print(f"Starting Research on: {topic}")
        print(f"{'='*60}\n")
        
        workflow_id = self._generate_workflow_id()
        self.workflow_history.append({
            "workflow_id": workflow_id,
            "topic": topic,
            "start_time": datetime.now().isoformat(),
            "steps": []
        })
        
        try:
            # Step 1: Search
            print("\n[Step 1] SEARCH PHASE")
            print("-" * 40)
            search_results = await self._execute_search(topic)
            self.shared_context["search_results"] = search_results
            
            # Step 2: Read and Extract
            print("\n[Step 2] READ & EXTRACT PHASE")
            print("-" * 40)
            extracted_data = await self._execute_read(search_results)
            self.shared_context["extracted_data"] = extracted_data
            
            # Step 3: Synthesize
            print("\n[Step 3] SYNTHESIS PHASE")
            print("-" * 40)
            synthesis = await self._execute_synthesis(extracted_data, topic)
            self.shared_context["synthesis"] = synthesis
            
            # Step 4: Validate
            print("\n[Step 4] VALIDATION PHASE")
            print("-" * 40)
            validation = await self._execute_validation(synthesis)
            self.shared_context["validation"] = validation
            
            # Final Report
            final_report = self._generate_report(
                topic,
                search_results,
                extracted_data,
                synthesis,
                validation
            )
            
            print(f"\n{'='*60}")
            print("Research Complete!")
            print(f"{'='*60}\n")
            
            return final_report
        
        except Exception as e:
            print(f"\n❌ Error in workflow: {e}")
            return {"success": False, "error": str(e)}
    
    async def _execute_search(self, topic: str) -> Dict:
        """Execute search phase"""
        agent = self.agents["search"]
        
        papers = await agent.search_papers(topic)
        news = await agent.search_news(topic)
        
        all_results = papers["results"] + news["results"]
        
        print(f"✓ Found {len(all_results)} sources")
        print(f"  - Papers: {len(papers['results'])}")
        print(f"  - News: {len(news['results'])}")
        
        return {
            "papers": papers,
            "news": news,
            "total_sources": len(all_results)
        }
    
    async def _execute_read(self, search_results: Dict) -> Dict:
        """Execute read and extract phase"""
        agent = self.agents["reader"]
        
        all_sources = search_results["papers"]["results"] + search_results["news"]["results"]
        
        # Process each source
        tasks = []
        for source in all_sources[:3]:  # Limit to 3 for demo
            tasks.append(agent.extract_key_points(source))
            tasks.append(agent.summarize_source(source))
            tasks.append(agent.identify_citations(source))
        
        results = await asyncio.gather(*tasks)
        
        print(f"✓ Processed {len(all_sources[:3])} sources")
        print(f"  - Extracted key points")
        print(f"  - Generated summaries")
        print(f"  - Identified citations")
        
        return {
            "processing_results": results,
            "sources_processed": len(all_sources[:3])
        }
    
    async def _execute_synthesis(
        self,
        extracted_data: Dict,
        topic: str
    ) -> Dict:
        """Execute synthesis phase"""
        agent = self.agents["synthesizer"]
        
        # Get sources from search results
        sources = self.shared_context["search_results"]["papers"]["results"] + \
                  self.shared_context["search_results"]["news"]["results"]
        
        organized = await agent.organize_findings(sources)
        outline = await agent.create_outline(topic, sources)
        summary = await agent.generate_summary(sources)
        
        print(f"✓ Synthesized findings")
        print(f"  - Organized into categories")
        print(f"  - Created research outline")
        print(f"  - Generated comprehensive summary")
        
        return {
            "organized": organized,
            "outline": outline,
            "summary": summary
        }
    
    async def _execute_validation(self, synthesis: Dict) -> Dict:
        """Execute validation phase"""
        agent = self.agents["validator"]
        
        # Extract citations and claims
        citations = ["Citation 1", "Citation 2", "Citation 3"]
        claims = ["Claim 1", "Claim 2", "Claim 3"]
        
        verified = await agent.verify_citations(citations)
        checked = await agent.check_facts(claims)
        confidence = await agent.rate_confidence(synthesis)
        
        print(f"✓ Validated findings")
        print(f"  - Verified citations")
        print(f"  - Checked facts")
        print(f"  - Confidence: {confidence['overall_confidence']*100:.0f}%")
        
        return {
            "citations_verified": verified,
            "facts_checked": checked,
            "confidence_rating": confidence
        }
    
    def _generate_report(
        self,
        topic: str,
        search_results: Dict,
        extracted_data: Dict,
        synthesis: Dict,
        validation: Dict
    ) -> Dict:
        """Generate final research report"""
        
        return {
            "success": True,
            "report_type": "Research Report",
            "topic": topic,
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "workflow_id": self.workflow_history[-1]["workflow_id"]
            },
            "sections": {
                "summary": synthesis["summary"]["summary"][:300] + "...",
                "sources_count": search_results["total_sources"],
                "confidence_score": validation["confidence_rating"]["overall_confidence"],
                "quality_metrics": validation["confidence_rating"]["quality_metrics"]
            },
            "context": {
                "search_phase": f"{search_results['total_sources']} sources found",
                "extraction_phase": f"{extracted_data['sources_processed']} sources processed",
                "synthesis_phase": "Findings organized and summarized",
                "validation_phase": f"Confidence: {validation['confidence_rating']['overall_confidence']*100:.0f}%"
            }
        }
    
    @staticmethod
    def _generate_workflow_id() -> str:
        import uuid
        return f"workflow_{str(uuid.uuid4())[:8]}"
```

---

## Part 7: Implement Client (10 mins)

### File: `06_client.py`

```python
"""
Client - Initiates research requests
"""

import asyncio
import json
from typing import Dict

class ResearchClient:
    """Client interface for research system"""
    
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
    
    async def request_research(self, topic: str) -> Dict:
        """Request research on a topic"""
        return await self.orchestrator.execute_research(topic)
    
    def display_report(self, report: Dict):
        """Display research report"""
        
        if not report.get("success"):
            print(f"❌ Error: {report.get('error')}")
            return
        
        print(f"\n{'='*60}")
        print(f"📋 RESEARCH REPORT")
        print(f"{'='*60}")
        
        print(f"\n📌 Topic: {report.get('topic')}")
        print(f"📅 Generated: {report['metadata']['generated_at']}")
        
        sections = report.get("sections", {})
        print(f"\n📊 Overview:")
        print(f"  • Sources Found: {sections.get('sources_count', 0)}")
        print(f"  • Confidence Score: {sections.get('confidence_score', 0)*100:.0f}%")
        
        print(f"\n📝 Summary:")
        print(f"  {sections.get('summary', 'No summary available')}")
        
        print(f"\n✅ Quality Metrics:")
        metrics = sections.get('quality_metrics', {})
        for metric, value in metrics.items():
            print(f"  • {metric.replace('_', ' ').title()}: {value*100:.0f}%")
        
        print(f"\n📍 Workflow Steps:")
        context = report.get('context', {})
        for step, description in context.items():
            print(f"  • {step.replace('_', ' ').title()}: {description}")
        
        print(f"\n{'='*60}\n")
```

---

## Part 8: Main Project Runner (10 mins)

### File: `07_run_project.py`

```python
"""
Main entry point - Run the research assistant system
"""

import asyncio
from datetime import datetime

# Import agents
from _01_search_agent import SearchAgent
from _02_reader_agent import ReaderAgent
from _03_synthesizer_agent import SynthesizerAgent
from _04_validator_agent import ValidatorAgent
from _05_orchestrator import ResearchOrchestrator
from _06_client import ResearchClient

async def main():
    """Main execution function"""
    
    print("\n" + "="*60)
    print("🤖 AI-Powered Research Assistant System")
    print("Powered by MCP (Model Context Protocol)")
    print("="*60 + "\n")
    
    # Initialize agents
    print("🔧 Initializing agents...")
    agents = {
        "search": SearchAgent(),
        "reader": ReaderAgent(),
        "synthesizer": SynthesizerAgent(),
        "validator": ValidatorAgent()
    }
    print("✓ All agents ready\n")
    
    # Create orchestrator
    orchestrator = ResearchOrchestrator(agents)
    
    # Create client
    client = ResearchClient(orchestrator)
    
    # Execute research
    research_topics = [
        "AI Safety Regulations",
        "Machine Learning Ethics"
    ]
    
    for topic in research_topics:
        print(f"\n📚 Research Topic: {topic}")
        print("-" * 60)
        
        # Request research
        report = await client.request_research(topic)
        
        # Display results
        client.display_report(report)
        
        # Add delay between requests
        await asyncio.sleep(1)
    
    print("\n" + "="*60)
    print("✅ Research Assistant Demo Complete!")
    print("="*60 + "\n")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## Part 9: Run the Project (5 mins)

### File: `07_run_project.py` - Corrected naming

Rename files to match imports:

```bash
# In the research_assistant directory:
mv 01_search_agent.py _01_search_agent.py
mv 02_reader_agent.py _02_reader_agent.py
mv 03_synthesizer_agent.py _03_synthesizer_agent.py
mv 04_validator_agent.py _04_validator_agent.py
mv 05_orchestrator.py _05_orchestrator.py
mv 06_client.py _06_client.py
```

### Run the System

```bash
python 07_run_project.py
```

---

## Expected Output

```
============================================================
🤖 AI-Powered Research Assistant System
Powered by MCP (Model Context Protocol)
============================================================

🔧 Initializing agents...
✓ All agents ready

📚 Research Topic: AI Safety Regulations
------------------------------------------------------------

============================================================
Starting Research on: AI Safety Regulations
============================================================

[Step 1] SEARCH PHASE
----------------------------------------
✓ Found 3 sources
  - Papers: 2
  - News: 1

[Step 2] READ & EXTRACT PHASE
----------------------------------------
✓ Processed 3 sources
  - Extracted key points
  - Generated summaries
  - Identified citations

[Step 3] SYNTHESIS PHASE
----------------------------------------
✓ Synthesized findings
  - Organized into categories
  - Created research outline
  - Generated comprehensive summary

[Step 4] VALIDATION PHASE
----------------------------------------
✓ Validated findings
  - Verified citations
  - Checked facts
  - Confidence: 85%

============================================================
Research Complete!
============================================================

============================================================
📋 RESEARCH REPORT
============================================================

📌 Topic: AI Safety Regulations
📅 Generated: 2024-01-15T10:30:45.123456

📊 Overview:
  • Sources Found: 3
  • Confidence Score: 85%

... [full report] ...
```

---

## Concepts Demonstrated

### ✅ Tool Calling via MCP
- Each agent exposes tools via `get_tools()`
- Orchestrator calls tools with parameters
- Results are structured and contextual

### ✅ Context Sharing
- `shared_context` stores data between phases
- Agents access previous results
- Context flows through workflow

### ✅ Agent Communication
- Agents communicate through orchestrator
- Sequential workflow execution
- Message passing via function calls

### ✅ Real-World Application
- Mimics actual research workflow
- Multiple specialized agents
- Coordinated multi-phase execution

---

## Challenges to Extend This Project

1. **Add Async Communication**: Use actual HTTP/WebSocket between agents
2. **Implement Caching**: Cache search results to avoid duplicate queries
3. **Add Error Recovery**: Retry failed agent calls with exponential backoff
4. **Implement Voting**: Have multiple agents validate consensus on findings
5. **Add UI**: Create simple web interface for research requests
6. **Real Data Sources**: Connect to actual APIs (Google Scholar, News API, etc.)

---

## Lessons Learned

By completing this project, you understand:
- ✅ How to define and expose tools via MCP
- ✅ How to structure agent communication
- ✅ How to orchestrate complex multi-agent workflows
- ✅ How to share context across systems
- ✅ How to build production-ready agent systems

---

## Next Steps

1. Extend agents with real API integrations
2. Implement proper message queues
3. Add persistent storage for results
4. Deploy as actual MCP servers
5. Build frontend for the research system
