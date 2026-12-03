"""Create a LangSmith dataset and score the RAG graph with LLM-as-judge evaluators.

Usage: python -m eval.run_eval
Requires LANGSMITH_API_KEY, GOOGLE_API_KEY and an ingested database.
"""
import json
from pathlib import Path

from langsmith import Client
from pydantic import BaseModel, Field

from app.config import get_llm, get_vectorstore
from app.graph import graph

DATASET_NAME = "gemini-rag-agent-qa"
client = Client()


class Score(BaseModel):
    score: int = Field(description="1 if the criterion is met, otherwise 0")
    reason: str = Field(description="One short sentence")


def judge(prompt: str) -> Score:
    return get_llm().with_structured_output(Score).invoke(prompt)


def ensure_dataset() -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        return
    rows = json.loads((Path(__file__).parent / "dataset.json").read_text())
    ds = client.create_dataset(DATASET_NAME, description="Q&A pairs for the RAG demo")
    client.create_examples(
        dataset_id=ds.id,
        inputs=[{"question": r["question"]} for r in rows],
        outputs=[{"reference": r["reference"]} for r in rows],
    )


def target(inputs: dict) -> dict:
    out = graph.invoke({"question": inputs["question"]})
    return {
        "answer": out["answer"],
        "contexts": [d.page_content for d in out["documents"]],
        "retries": out["retries"],
    }


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    s = judge(
        "Does the answer agree with the reference answer in substance? "
        "If the reference says the documents do not cover it, the answer must decline.\n\n"
        f"Question: {inputs['question']}\nReference: {reference_outputs['reference']}\n"
        f"Answer: {outputs['answer']}"
    )
    return {"key": "correctness", "score": s.score, "comment": s.reason}


def faithfulness(inputs: dict, outputs: dict) -> dict:
    contexts = "\n---\n".join(outputs["contexts"]) or "(no context)"
    s = judge(
        "Is every factual claim in the answer supported by the context? "
        "An answer that declines due to missing context counts as faithful.\n\n"
        f"Context:\n{contexts}\n\nAnswer: {outputs['answer']}"
    )
    return {"key": "faithfulness", "score": s.score, "comment": s.reason}


def relevance(inputs: dict, outputs: dict) -> dict:
    s = judge(
        "Does the answer directly address the question (or appropriately decline)?\n\n"
        f"Question: {inputs['question']}\nAnswer: {outputs['answer']}"
    )
    return {"key": "answer_relevance", "score": s.score, "comment": s.reason}


if __name__ == "__main__":
    ensure_dataset()
    # Initialize PGVector once before LangSmith starts worker threads. Without
    # this, simultaneous first calls can race while SQLAlchemy registers tables.
    get_vectorstore()
    client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[correctness, faithfulness, relevance],
        experiment_prefix="corrective-rag",
        max_concurrency=1,
    )
    print(
        "Evaluation run submitted. Open LangSmith > Datasets & Experiments and "
        "check each example for target/evaluator errors before trusting the scores."
    )
