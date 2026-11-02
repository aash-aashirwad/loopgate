cat << 'EOF' > src/graph/nodes.py
import os
from typing import Dict, Any
from tavily import TavilyClient
from src.graph.state import GraphState

async def research_node(state: GraphState) -> Dict[str, Any]:
    """
    Asynchronous node that connects to Tavily to scrape web data 
    and pull raw context for the target topic.
    """
    topic = state.get("topic")
    if not topic:
        return {"messages": ["System Error: No research topic provided."]}
    
    # Initialize the client (API key pulled automatically from your environment)
    tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    
    try:
        # Run a search query focusing on technical context and recent data
        search_result = tavily_client.search(
            query=f"latest news metrics trends updates on {topic}",
            search_depth="advanced",
            max_results=5
        )
        
        raw_results = search_result.get("results", [])
        
        # Return updates to the state ledger
        return {
            "raw_data": raw_results,
            "approval_status": "pending",
            "messages": [f"Research node successfully crawled {len(raw_results)} sources for topic: '{topic}'."]
        }
        
    except Exception as e:
        return {
            "messages": [f"Failure in research node execution: {str(e)}"]
        }
EOF

' > src/graph/nodes.py
echo 'import os
from typing import Dict, Any
from tavily import TavilyClient
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from src.graph.state import GraphState

async def research_node(state: GraphState) -> Dict[str, Any]:
    """
    Asynchronous node that connects to Tavily to scrape web data.
    """
    topic = state.get("topic")
    if not topic:
        return {"messages": ["System Error: No research topic provided."]}
    
    tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    
    try:
        search_result = tavily_client.search(
            query=f"latest news metrics trends updates on {topic}",
            search_depth="advanced",
            max_results=5
        )
        raw_results = search_result.get("results", [])
        return {
            "raw_data": raw_results,
            "approval_status": "pending",
            "messages": [f"Research node successfully crawled {len(raw_results)} sources for topic: '\''{topic}'\''."]
        }
    except Exception as e:
        return {"messages": [f"Failure in research node execution: {str(e)}"]}

async def digest_compiler_node(state: GraphState) -> Dict[str, Any]:
    """
    Takes raw scraped telemetry data and uses an LLM to synthesize 
    a clean, structured weekly research digest template.
    """
    raw_data = state.get("raw_data", [])
    topic = state.get("topic", "General Research")
    
    if not raw_data:
        return {"compiled_digest": "No data available to compile.", "messages": ["Digest Node: Input data empty."]}
    
    # 1. Format the raw search entries for the LLM context window
    context_str = ""
    for idx, item in enumerate(raw_data):
        context_str += f"\n[{idx+1}] Source: {item.get('title')}\nURL: {item.get('url')}\nContent: {item.get('content')}\n---"
        
    # 2. Build the engineering prompt
    prompt = f"""You are an advanced intelligence synthesis engine for the project 'loopgate'.
Your task is to compile a highly precise weekly research digest on the topic: '{topic}'.

Using the provided raw telemetry sources below, extract key quantitative metrics, isolate major technical updates, and format the output into clean, professional Markdown suitable for an executive email briefing.

CRITICAL INSTRUCTIONS:
- Base all claims strictly on the source text.
- Do not make up or hallucinate any numbers or indicators.
- Structure it with headers: ### Technical Telemetry, ### Core Narrative, ### Extracted Key Metrics.

Raw Data Telemetry:
{context_str}
"""

    try:
        # Initialize standard ChatOpenAI (pulls OPENAI_API_KEY automatically from environment)
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
        
        # Invoke the model asynchronously
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        
        return {
            "compiled_digest": response.content,
            "messages": ["Digest compiler node successfully synthesized raw telemetry into Markdown format."]
        }
    except Exception as e:
        return {"messages": [f"Failure in digest compiler node execution: {str(e)}"]}
' > src/graph/nodes.py
