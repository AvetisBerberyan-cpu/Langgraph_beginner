from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, START, END
from utils import draw_graph

from random import randint


class LoopAgentState(TypedDict):
    name: str
    number: List[int]
    counter: int


def greeting_node(state: LoopAgentState) -> LoopAgentState:
    state["name"] = f"Hello, {state['name']}!"
    state["counter"] = 0
    return state


def loop_node(state: LoopAgentState) -> LoopAgentState:
    state["number"].append(randint(1, 10))
    state["counter"] += 1
    return state


def conditional_edge(state: LoopAgentState) -> LoopAgentState:
    if state["counter"] < 5:
        return "loop"
    else:
        return "exit"


workflow = StateGraph(LoopAgentState)
workflow.add_node("greeting_node", greeting_node)
workflow.add_node("loop_node", loop_node)

workflow.add_edge(START, "greeting_node")

workflow.add_edge("greeting_node", "loop_node")

workflow.add_conditional_edges(
    "loop_node",
    conditional_edge,
    {"loop": "loop_node", "exit": END},
)

app = workflow.compile()

response = app.invoke({"name": "Alice", "number": [], "counter": 0})

print(response)

draw_graph(app)
