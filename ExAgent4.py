from pathlib import Path
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from utils import draw_graph


class AgentState(TypedDict):
    number1: int
    number2: int
    operation1: str

    number3: int
    number4: int
    operation2: str

    result1: int
    result2: int


def add(state: AgentState, which="result1") -> AgentState:
    if which == "result1":
        state["result1"] = state["number1"] + state["number2"]
    else:
        state["result2"] = state["number3"] + state["number4"]
    return state


def multiply(state: AgentState, which="result1") -> AgentState:
    if which == "result1":
        state["result1"] = state["number1"] * state["number2"]
    else:
        state["result2"] = state["number3"] * state["number4"]
    return state


def conditional_edge(state: AgentState, operation=1) -> str:
    if operation == 1:
        if state["operation1"] == "add":
            return "add1"
        elif state["operation1"] == "multiply":
            return "multiply1"
        else:
            raise ValueError("Invalid operation")
    if operation == 2:
        if state["operation2"] == "add":
            return "add2"
        elif state["operation2"] == "multiply":
            return "multiply2"
        else:
            raise ValueError("Invalid operation")
    else:
        raise ValueError("Invalid operation number")


workflow = StateGraph(AgentState)

workflow.add_node("router1", lambda state: state)

workflow.add_node("add1", lambda state: add(state, which="result1"))

workflow.add_node("multiply1", lambda state: multiply(state, which="result1"))


workflow.add_node("router2", lambda state: state)

workflow.add_node("add2", lambda state: add(state, which="result2"))

workflow.add_node("multiply2", lambda state: multiply(state, which="result2"))

workflow.add_edge(START, "router1")
workflow.add_conditional_edges(
    "router1",
    lambda state: conditional_edge(state, operation=1),
    {"add1": "add1", "multiply1": "multiply1"},
)

workflow.add_edge("add1", "router2")
workflow.add_edge("multiply1", "router2")

workflow.add_conditional_edges(
    "router2",
    lambda state: conditional_edge(state, operation=2),
    {"add2": "add2", "multiply2": "multiply2"},
)

workflow.add_edge("add2", END)
workflow.add_edge("multiply2", END)


app = workflow.compile()


res = app.invoke(
    {
        "number1": 5,
        "number2": 3,
        "operation1": "add",
        "number3": 10,
        "number4": 2,
        "operation2": "multiply",
    }
)

print(res["result1"])  # Output: 8
print(res["result2"])  # Output: 20

draw_graph(app)
