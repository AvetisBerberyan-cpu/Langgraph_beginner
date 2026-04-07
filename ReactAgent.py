from typing import Annotated, Sequence, TypedDict

from langchain_core.tools import tool
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from utils import draw_graph, print_stream


load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def add(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the result."""
    return a * b


tools = [add, multiply]

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5).bind_tools(tools)


def model_call(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(
        content="You are a helpful assistant that can perform addition and multiplication using the provided tool."
    )
    response = model.invoke([system_prompt] + state["messages"])

    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"


workflow = StateGraph(AgentState)
workflow.add_node("model_call", model_call)

workflow.add_node("tool_node", ToolNode(tools=tools))


workflow.add_edge(START, "model_call")
workflow.add_conditional_edges(
    "model_call",
    should_continue,
    {"continue": "tool_node", "end": END},
)
workflow.add_edge("tool_node", "model_call")


app = workflow.compile()

inputs = {
    "messages": [
        HumanMessage(content="add 40+12 that multiply by 6 .Also tell me a joke please")
    ]
}

print_stream(app.stream(inputs, stream_mode="values"))
draw_graph(app)
