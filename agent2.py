from typing import TypedDict, List
from langgraph.graph import StateGraph


class AgentState(TypedDict):
    name: str
    age: int
    final: str


def first_node(state: AgentState) -> AgentState:
    state["final"] = f" Hi ,{state['name']}."
    return state


def second_node(state: AgentState) -> AgentState:
    state["final"] += f" You are {state['age']} years old."
    return state


workflow = StateGraph(AgentState)
workflow.add_node("first_node", first_node)
workflow.add_node("second_node", second_node)

workflow.set_entry_point("first_node")
workflow.add_edge("first_node", "second_node")
workflow.set_finish_point("second_node")
app = workflow.compile()


res = app.invoke({"name": "Alice", "age": 30})

print(res["final"])


# workflow visualization
"""
    Start
      |
    first_node
      |
    second_node
      |
    End
"""
