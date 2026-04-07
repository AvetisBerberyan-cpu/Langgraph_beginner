from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    num1: int
    operation: str
    num2: int
    result: int


workflow = StateGraph(AgentState)


def add(state: AgentState) -> AgentState:
    state["result"] = state["num1"] + state["num2"]
    return state


def multiply(state: AgentState) -> AgentState:
    state["result"] = state["num1"] * state["num2"]
    return state


def conditional_edge(state: AgentState) -> str:
    if state["operation"] == "add":
        return "add"
    elif state["operation"] == "multiply":
        return "multiply"
    else:
        raise ValueError("Invalid operation")


workflow.add_node("add", add)
workflow.add_node("multiply", multiply)

workflow.add_conditional_edges(
    START, conditional_edge, {"add": "add", "multiply": "multiply"}
)

workflow.add_edge("add", END)
workflow.add_edge("multiply", END)

app = workflow.compile()

res = app.invoke({"num1": 5, "operation": "add", "num2": 3})

print(res["result"])
