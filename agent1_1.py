from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, START, END
from utils import draw_graph

from langchain_groq import ChatGroq

from langchain_core.messages import BaseMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()


class AgentState(TypedDict):
    messages: List[BaseMessage]


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)


def process_messages(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])
    state["messages"].append(response)
    print(f"LLM response: {response.content}")
    return state


workflow = StateGraph(AgentState)


workflow.add_node("process_messages", process_messages)


workflow.set_entry_point("process_messages")
workflow.set_finish_point("process_messages")

app = workflow.compile()

app.invoke({"messages": [HumanMessage(content="What is the capital of France?")]})

draw_graph(app)
