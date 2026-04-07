from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
PERSIST_DIRECTORY = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ai_engineering_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_FILES_ONLY = True
TOP_K = 3
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
GROQ_MODEL = "llama-3.3-70b-versatile"
SKIP_DIR_NAMES = {".git", ".langgraph", "__pycache__", "chroma_db", "vectorstore"}


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def load_text_documents(input_dir: Path, glob_pattern: str) -> list[Document]:
    documents: list[Document] = []

    for path in sorted(input_dir.rglob(glob_pattern)):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue

        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                },
            )
        )

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    return chunks


@lru_cache(maxsize=1)
def build_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": LOCAL_FILES_ONLY},
    )


@lru_cache(maxsize=1)
def build_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIRECTORY),
        embedding_function=build_embeddings(),
    )


@lru_cache(maxsize=1)
def build_retriever():
    return build_vector_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )


def ensure_vector_store(
    input_dir: Path,
    glob_pattern: str,
    rebuild: bool,
) -> None:
    vector_store = build_vector_store()
    existing = vector_store.get()
    has_documents = bool(existing.get("ids"))

    if has_documents and not rebuild:
        return

    documents = load_text_documents(input_dir, glob_pattern)
    if not documents:
        raise ValueError(
            f"No documents found in '{input_dir}' matching pattern '{glob_pattern}'."
        )

    chunks = split_documents(documents)

    if has_documents:
        vector_store.delete(ids=existing["ids"])

    vector_store.add_documents(chunks)

    print(f"Loaded documents: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")
    print(f"Collection name: {COLLECTION_NAME}")
    print(f"Chroma directory: {PERSIST_DIRECTORY}")



@tool
def retriever_tool(query: str) -> str:
    """Search the AI engineering knowledge base and return relevant passages."""
    docs = build_retriever().invoke(query)

    if not docs:
        return "I found no relevant information in the AI engineering documents."

    results = []
    for index, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        results.append(f"Source {index + 1}: {source}\n{doc.page_content}")

    return "\n\n".join(results)


tools = [retriever_tool]
tools_dict = {tool_item.name: tool_item for tool_item in tools}
llm = ChatGroq(model=GROQ_MODEL, temperature=0).bind_tools(tools)

system_prompt = """
You are an AI engineering assistant.
Answer user questions using the retriever tool and the provided AI engineering documents.
Use the tool whenever you need factual grounding.
When you answer, keep it clear and include source references from the retrieved context.
"""


def should_continue(state: AgentState) -> bool:
    last_message = state["messages"][-1]
    return hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0


def call_llm(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
    try:
        response = llm.invoke(messages)
    except Exception as exc:
        raise RuntimeError(
            "Groq request failed. Check your internet connection and GROQ_API_KEY."
        ) from exc
    return {"messages": [response]}


def take_action(state: AgentState) -> AgentState:
    tool_calls = state["messages"][-1].tool_calls
    results = []

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        query = tool_call["args"].get("query", "")

        if tool_name not in tools_dict:
            result = "Incorrect tool name. Please retry with an available tool."
        else:
            result = tools_dict[tool_name].invoke(query)

        results.append(
            ToolMessage(
                tool_call_id=tool_call["id"],
                name=tool_name,
                content=str(result),
            )
        )

    return {"messages": results}


graph = StateGraph(AgentState)
graph.add_node("llm_node", call_llm)
graph.add_node("retrieval_node", take_action)

graph.set_entry_point("llm_node")
graph.add_conditional_edges(
    "llm_node",
    should_continue,
    {
        True: "retrieval_node",
        False: END,
    },
)

graph.add_edge("retrieval_node", "llm_node")

rag_agent = graph.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-file LangGraph RAG agent using Groq, Hugging Face embeddings, and Chroma."
    )
    parser.add_argument(
        "--input-dir",
        default=str(DOCUMENTS_DIR),
        help="Directory containing the source documents.",
    )
    parser.add_argument(
        "--glob",
        default="*.txt",
        help="Glob pattern for documents to ingest.",
    )
    parser.add_argument(
        "--persist-directory",
        default=str(PERSIST_DIRECTORY),
        help="Directory containing the persisted Chroma database.",
    )
    parser.add_argument(
        "--collection-name",
        default=COLLECTION_NAME,
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--embedding-model",
        default=EMBEDDING_MODEL,
        help="Hugging Face embedding model name.",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load Hugging Face models from the local cache only.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="How many chunks to retrieve per question.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="Maximum characters per chunk during indexing.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=CHUNK_OVERLAP,
        help="Overlap size between chunks during indexing.",
    )
    parser.add_argument(
        "--groq-model",
        default=GROQ_MODEL,
        help="Groq chat model name.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the Chroma collection from the source documents before querying.",
    )
    return parser.parse_args()


def run_agent(input_dir: Path, glob_pattern: str, rebuild: bool) -> None:
    ensure_vector_store(input_dir=input_dir, glob_pattern=glob_pattern, rebuild=rebuild)

    print("\n=== RAG AGENT ===")
    while True:
        user_input = input("\nWhat is your question: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = rag_agent.invoke({"messages": [HumanMessage(content=user_input)]})
        print("\n=== ANSWER ===")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    args = parse_args()
    DOCUMENTS_DIR = Path(args.input_dir)
    PERSIST_DIRECTORY = Path(args.persist_directory)
    COLLECTION_NAME = args.collection_name
    EMBEDDING_MODEL = args.embedding_model
    LOCAL_FILES_ONLY = args.local_files_only
    TOP_K = args.top_k
    CHUNK_SIZE = args.chunk_size
    CHUNK_OVERLAP = args.chunk_overlap
    GROQ_MODEL = args.groq_model
    llm = ChatGroq(model=GROQ_MODEL, temperature=0).bind_tools(tools)
    run_agent(
        input_dir=DOCUMENTS_DIR,
        glob_pattern=args.glob,
        rebuild=args.rebuild,
    )
