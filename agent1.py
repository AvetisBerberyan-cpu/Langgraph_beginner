from typing import TypedDict, List
from langgraph.graph import StateGraph


class AgentState(TypedDict):

    values: List[int]
    name: str
    result: str


def process_values(state: AgentState) -> AgentState:
    total = sum(state["values"])
    res = f"The {state['name']} total is {total}"
    state["result"] = res
    return state


workflow = StateGraph(AgentState)
workflow.add_node("process_values", process_values)

workflow.set_entry_point("process_values")
workflow.set_finish_point("process_values")

app = workflow.compile()


if __name__ == "__main__":
    stt = app.invoke({"values": [1, 2, 3], "name": "Test Agent"})

    print(stt["result"])
