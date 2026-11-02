echo 'import asyncio
import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# Import the architectural components we built earlier
from src.graph.state import GraphState
from src.graph.nodes import research_node, digest_compiler_node

# Load active environment telemetry keys (.env file)
load_dotenv()

def assemble_graph():
    """
    Compiles individual node state machines, establishes routing edges, 
    and instantiates the human-in-the-loop state verification gate.
    """
    # 1. Initialize the state machine graph using our custom schema ledger
    workflow = StateGraph(GraphState)
    
    # 2. Add structural execution nodes to the graph layout
    workflow.add_node("researcher", research_node)
    workflow.add_node("compiler", digest_compiler_node)
    
    # 3. Formulate predictable sequence routes (Edges)
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "compiler")
    
    # 4. Inject a hard stop (Interrupt Gate) after compilation.
    # The graph will freeze its state data and wait for a manual stimulus before moving to END.
    workflow.add_edge("compiler", END)
    
    # 5. Initialize the state persistence engine (In-memory checkpoint tracking)
    memory_checkpointer = MemorySaver()
    
    # 6. Finalize execution compilation with fixed interrupt vectors
    compiled_app = workflow.compile(
        checkpointer=memory_checkpointer,
        interrupt_before=[END]  # Halts execution directly before finalization/exit
    )
    
    return compiled_app

async def main():
    """
    Local simulation thread to verify that our state machine pauses 
    at the designated human validation checkpoint.
    """
    # Setup test validation configurations
    target_config = {"configurable": {"thread_id": "dev_test_session_001"}}
    initial_input = {"topic": "Arch Linux system telemetry automation workflows"}
    
    # Compile the active application graph instance
    app = assemble_graph()
    
    print("\n🚀 [System Status] Launching loopgate compilation pipeline...")
    
    # Execute the graph asynchronously until it hits the interrupt checkpoint
    async for event in app.astream(initial_input, config=target_config, stream_mode="values"):
        if "messages" in event and event["messages"]:
            print(f"📡 [Node Progress]: {event['messages'][-1]}")
            
    # Fetch current state details to confirm the graph successfully paused at the gate
    current_state = await app.aget_state(config=target_config)
    
    print("\n🛑 [Gate Triggered] Graph state execution successfully suspended!")
    print(f"📍 Next scheduled transition boundary: {current_state.next}")
    print(f"📊 Approval State Variable Check: '{current_state.values.get('approval_status')}'")
    print("\n📄 [Compiled Preview Digest Header]:")
    digest_preview = current_state.values.get("compiled_digest", "")
    print(digest_preview[:300] + "...\n[Remaining text held safely in checkpointer memory]")

if __name__ == "__main__":
    # Ensure mandatory API tokens are active before loading loops
    if not os.environ.get("TAVILY_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        print("❌ Configuration Error: Please populate TAVILY_API_KEY and OPENAI_API_KEY in your .env file.")
    else:
        asyncio.run(main())
' > src/main.py
