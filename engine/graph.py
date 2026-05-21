from langgraph.graph import StateGraph, END
from .state import AgentState
from .agents import researcher_node, critic_node

def should_continue(state: AgentState):
    if state.get("confidence_score", 0) >= 0.8 or state.get("iterations", 0) >= 3:
        return END
    return "researcher"

workflow = StateGraph(AgentState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "critic")
workflow.add_conditional_edges("critic", should_continue)

research_graph = workflow.compile()