"""Corrective RAG as a LangGraph state machine.

    rewrite -> retrieve -> grade --(relevant docs)--> generate -> END
                  ^                \
                  |                 `--(none relevant, retries left)--> rewrite
                  `---------------------------------------------------'
    If retries run out with nothing relevant, generate answers "I don't know".
"""
from typing import Literal
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import END, START, StateGraph

from app.config import get_llm, get_vectorstore

MAX_RETRIES = 2
TOP_K = 4


class InputState(TypedDict):
    question: str


class OutputState(TypedDict):
    question: str
    answer: str
    documents: list[Document]
    retries: int


class GraphState(TypedDict, total=False):
    question: str
    search_query: str
    documents: list[Document]
    answer: str
    retries: int


class Grade(BaseModel):
    relevant: bool = Field(description="True if the passage helps answer the question")


REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite user questions into concise search queries for a vector database. "
            "Return only the query. If this is a retry ({retries} > 0), broaden or rephrase "
            "it using different keywords than the previous query: {previous_query!r}.",
        ),
        ("human", "{question}"),
    ]
)

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether a retrieved passage contains information that helps answer "
            "the question. Be strict: topical overlap alone is not enough.",
        ),
        ("human", "Question: {question}\n\nPassage:\n{passage}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using ONLY the context. Cite sources inline as [filename]. "
            "If the context is empty or insufficient, say you don't know based on the "
            "available documents. Keep the answer short and precise.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def rewrite(state: GraphState) -> GraphState:
    retries = state.get("retries", 0)
    chain = REWRITE_PROMPT | get_llm()
    msg = chain.invoke(
        {
            "question": state["question"],
            "retries": retries,
            "previous_query": state.get("search_query", ""),
        }
    )
    return {"search_query": str(msg.content).strip(), "retries": retries}


def retrieve(state: GraphState) -> GraphState:
    docs = get_vectorstore().similarity_search(state["search_query"], k=TOP_K)
    return {"documents": docs}


def grade(state: GraphState) -> GraphState:
    grader = GRADE_PROMPT | get_llm().with_structured_output(Grade)
    kept = []
    for doc in state["documents"]:
        verdict = grader.invoke({"question": state["question"], "passage": doc.page_content})
        if verdict.relevant:
            kept.append(doc)
    return {"documents": kept, "retries": state.get("retries", 0) + (0 if kept else 1)}


def route_after_grade(state: GraphState) -> Literal["rewrite", "generate"]:
    if not state["documents"] and state.get("retries", 0) <= MAX_RETRIES:
        return "rewrite"
    return "generate"


def generate(state: GraphState) -> GraphState:
    context = "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in state["documents"]
    )
    msg = (ANSWER_PROMPT | get_llm()).invoke({"question": state["question"], "context": context})
    return {"answer": str(msg.content).strip()}


def build_graph():
    g = StateGraph(GraphState, input_schema=InputState, output_schema=OutputState)
    g.add_node("rewrite", rewrite)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("generate", generate)

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade)
    g.add_edge("generate", END)
    return g.compile()


graph = build_graph()


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is corrective RAG?"
    out = graph.invoke({"question": q})
    print(out["answer"])
    print("\nSources:", sorted({d.metadata.get("source") for d in out["documents"]}))
