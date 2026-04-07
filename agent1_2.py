from typing import TypedDict, List, Optional, Union
from langgraph.graph import StateGraph, START, END
from utils import draw_graph
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from dotenv import load_dotenv


load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)


class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]


def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.content))
    print(f"\nLLM response: {response.content}")
    return state


workflow = StateGraph(AgentState)
workflow.add_node("process", process)
workflow.set_entry_point("process")
workflow.set_finish_point("process")
app = workflow.compile()

if __name__ == "__main__":
    # loop
    history = []
    while True:
        user_input = input("\nEnter your message (or 'exit' to quit): ")
        history.append(HumanMessage(content=user_input))
        if user_input.lower() == "exit":
            break
        response = app.invoke({"messages": history})
        history.append(AIMessage(content=response["messages"][-1].content))
